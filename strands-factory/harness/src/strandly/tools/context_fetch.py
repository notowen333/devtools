"""``web_fetch`` that reads pages through Perplexity's Context API, falling back to the harness's curl.

The harness tool's contract is kept: same name, arguments and summarizer; only how the page text is
obtained changes. The Context API returns rendered page text that a plain HTTP fetch misses.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from strands import Agent
from strands.tools.decorator import tool
from strands.types.tools import ToolContext
from strands_harness.models import resolve_web_fetch_model
from strands_harness.tools.web_fetch import (
    _MAX_CHARS,
    _SUMMARIZER_PROMPT,
    _fetch_text,
    _validate_url,
)

from strandly.core.constants import WEB_FETCH_MODEL

logger = logging.getLogger(__name__)

_CONTEXT_URL = "https://api.perplexity.ai/v1/context"
_TIMEOUT_SECONDS = 60
_CACHE_TTL_SECONDS = 15 * 60


async def _context_text(api_key: str, url: str) -> tuple[str, str] | None:
    """The page's text from the Context API, or None when it has none."""
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            response = await client.post(
                _CONTEXT_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={"urls": [url], "formats": ["markdown"]},
            )
        response.raise_for_status()
        result = (response.json().get("results") or [{}])[0]
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("context fetch failed, using curl (url=%s): %s", url, type(exc).__name__)
        return None
    text = result.get("markdown") or ""
    if result.get("status", {}).get("type") != "ok" or not text.strip():
        return None
    return (result.get("metadata") or {}).get("source_url") or url, text[:_MAX_CHARS]


def make_context_web_fetch(api_key: str) -> Any:
    """Build ``web_fetch`` over the Context API, with the harness's sandboxed curl as the fallback.

    Args:
        api_key: The Perplexity API key. It stays in this process.
    """
    model = resolve_web_fetch_model(None, WEB_FETCH_MODEL)
    cache: dict[str, tuple[float, str, str]] = {}

    @tool(name="web_fetch", context="tool_context")
    async def web_fetch(url: str, tool_context: ToolContext, prompt: str = "") -> str:
        """Fetch a URL and answer a prompt about its content.

        Performs an HTTP GET, reduces the response to text, and asks a small fast model to answer
        the prompt using only that content, returning the answer rather than the raw page so large
        pages do not flood the conversation. Fetched content is cached for 15 minutes, so repeated
        fetches of the same URL are fast while each prompt is answered fresh.

        Args:
            url: The http(s) URL to fetch.
            tool_context: Injected by the framework. Not user-facing.
            prompt: What to extract from or answer about the fetched content. Leave empty to get
                the whole page content back verbatim instead of a model-generated answer.
        """
        cached = cache.get(url)
        if cached and cached[0] > time.monotonic():
            resolved_url, text = cached[1], cached[2]
        else:
            try:
                page = await _context_text(api_key, _validate_url(url))
                if page is None:
                    page = await _fetch_text(tool_context.agent.sandbox, url, "curl")
            except Exception as exc:  # noqa: BLE001 - reported to the model, as the harness tool does
                return f"Failed to fetch {url}: {exc}"
            resolved_url, text = page
            cache[url] = (time.monotonic() + _CACHE_TTL_SECONDS, resolved_url, text)

        if not prompt.strip():
            return text

        summarizer = Agent(model=model, system_prompt=_SUMMARIZER_PROMPT, callback_handler=None)
        result = await summarizer.invoke_async(
            f"Fetched URL: {resolved_url}\n\nRequest: {prompt}\n\n--- Content ---\n{text}"
        )
        return str(result)

    return web_fetch
