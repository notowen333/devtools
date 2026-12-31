"""``web_search`` over AgentCore and Perplexity: merging, failures, and when it replaces the harness tool."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest

from strandly.core.agent import build_agent
from strandly.core.config import Config
from strandly.core.context import RuntimeContext
from strandly.tools import web_search as ws

BEDROCK_MODEL = "bedrock/global.anthropic.claude-haiku-5-5"


def _r(url: str, snippet: str = "s", title: str = "t") -> ws.SearchResult:
    return {"title": title, "url": url, "snippet": snippet}


class _Index:
    def __init__(
        self,
        name: str,
        results: list[ws.SearchResult] | None = None,
        error: Exception | None = None,
    ):
        self.name, self.results, self.error, self.calls = name, results or [], error, []

    async def search(self, query: str, max_results: int) -> list[ws.SearchResult]:
        self.calls.append((query, max_results))
        if self.error:
            raise self.error
        return self.results[:max_results]


async def _call(tool: Any, **kwargs: Any) -> str:
    return await tool._tool_func(**kwargs)


def test_merge_interleaves_and_drops_repeated_links():
    merged, dropped = ws.merge_results(
        [_r("https://a.com/x"), _r("https://b.com/")],
        [
            _r("http://www.a.com/x/#top", "longer snippet"),
            _r("https://c.com/y?q=1"),
            _r("https://c.com/y?q=2"),
        ],
    )
    assert [m["url"] for m in merged] == [
        "https://a.com/x",
        "https://b.com/",
        "https://c.com/y?q=1",
        "https://c.com/y?q=2",
    ]
    assert dropped == 1
    assert merged[0]["snippet"] == "longer snippet"  # the repeat's longer excerpt is kept


@pytest.mark.asyncio
async def test_both_indexes_answer_one_list():
    agentcore = _Index("agentcore", [_r("https://aws.amazon.com/a"), _r("https://x.com/shared")])
    perplexity = _Index("perplexity", [_r("https://x.com/shared"), _r("https://p.com/b")])
    tool = ws.make_web_search("key", indexes=(agentcore, perplexity))
    text = await _call(tool, query="q", max_results=20)
    assert agentcore.calls == [("q", 10)] and perplexity.calls == [
        ("q", 10)
    ]  # clamped, same count each
    assert text.splitlines()[0] == "Sources (from two search indexes):"
    assert text.count("https://x.com/shared") == 1
    assert "1. t — https://aws.amazon.com/a" in text and "3. t — https://p.com/b" in text
    assert "failed" not in text


@pytest.mark.asyncio
async def test_one_index_failing_returns_the_other_with_a_note():
    tool = ws.make_web_search(
        "key",
        indexes=(
            _Index("agentcore", [_r("https://a.com")]),
            _Index("perplexity", error=httpx.ConnectError("x")),
        ),
    )
    text = await _call(tool, query="q")
    assert "https://a.com" in text
    assert text.endswith(
        "(One of the two search indexes failed for this search; these results are from the other.)"
    )


@pytest.mark.asyncio
async def test_both_failing_is_a_failure_the_model_can_read():
    tool = ws.make_web_search(
        "key",
        indexes=(
            _Index("agentcore", error=RuntimeError("down")),
            _Index("perplexity", error=RuntimeError("down")),
        ),
    )
    assert (await _call(tool, query="q")).startswith("web_search failed:")


@pytest.mark.asyncio
async def test_a_refused_key_is_remembered_and_logged_once(caplog):
    perplexity = _Index("perplexity", error=ws._Unavailable("HTTP 401"))
    tool = ws.make_web_search(
        "key", indexes=(_Index("agentcore", [_r("https://a.com")]), perplexity)
    )
    with caplog.at_level(logging.WARNING, logger=ws.__name__):
        await _call(tool, query="q")
        await _call(tool, query="q")
    assert len(perplexity.calls) == 1
    assert sum("unavailable" in r.message for r in caplog.records) == 1


@pytest.mark.asyncio
async def test_perplexity_request_and_snippet_cap(monkeypatch):
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = request.read()
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "https://p.com", "snippet": "x " * 600}]}
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        ws.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    results = await ws._Perplexity("secret-key").search("q", 3)
    assert seen["auth"] == "Bearer secret-key"
    assert b'"max_results":3' in seen["body"].replace(b" ", b"")
    assert len(results[0]["snippet"]) == 500


@pytest.mark.asyncio
async def test_perplexity_refusal_is_permanent(monkeypatch):
    real = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(401))
    monkeypatch.setattr(ws.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))
    with pytest.raises(ws._Unavailable):
        await ws._Perplexity("bad").search("q", 3)


@pytest.mark.asyncio
async def test_a_perplexity_key_replaces_the_harness_web_search(tmp_path):
    agent = await build_agent(
        Config(values={"STRANDLY_PERPLEXITY_API_KEY": "k"}),
        RuntimeContext(cwd=str(tmp_path)),
        model=BEDROCK_MODEL,
    )
    spec = agent.tool_registry.registry["web_search"].tool_spec
    assert "two independent web indexes" in spec["description"]


@pytest.mark.asyncio
async def test_without_a_key_web_search_is_the_harness_tool(tmp_path):
    agent = await build_agent(
        Config(values={}), RuntimeContext(cwd=str(tmp_path)), model=BEDROCK_MODEL
    )
    assert (
        "two independent web indexes"
        not in agent.tool_registry.registry["web_search"].tool_spec["description"]
    )


@pytest.mark.asyncio
async def test_the_merged_web_search_survives_a_subagent_scope(tmp_path):
    agent = await build_agent(
        Config(values={"STRANDLY_PERPLEXITY_API_KEY": "k"}),
        RuntimeContext(cwd=str(tmp_path)),
        model=BEDROCK_MODEL,
        spawn_depth=1,
        allowed_tools=frozenset({"read"}),
    )
    assert (
        "two independent web indexes"
        in agent.tool_registry.registry["web_search"].tool_spec["description"]
    )


def test_results_past_the_requested_count_get_short_excerpts():
    results = [_r(f"https://e.com/{i}", snippet="x" * 400) for i in range(4)]
    lines = ws.format_results(results, full=2).splitlines()
    excerpts = [line for line in lines if line.startswith("   ")]
    assert [len(e.strip()) <= ws._TAIL_SNIPPET_CHARS + 1 for e in excerpts] == [
        False,
        False,
        True,
        True,
    ]
    assert all(f"https://e.com/{i}" in "\n".join(lines) for i in range(4))


@pytest.mark.asyncio
@pytest.mark.parametrize("short_tail", [False, True])
async def test_short_tail_is_opt_in(short_tail):
    agentcore = _Index("agentcore", [_r(f"https://a.com/{i}", snippet="a" * 400) for i in range(2)])
    perplexity = _Index(
        "perplexity", [_r(f"https://p.com/{i}", snippet="p" * 400) for i in range(2)]
    )
    tool = ws.make_web_search("key", indexes=(agentcore, perplexity), short_tail=short_tail)
    text = await _call(tool, query="q", max_results=2)
    excerpts = [line.strip() for line in text.splitlines() if line.startswith("   ")]
    assert len(excerpts) == 4
    assert [len(e) <= ws._TAIL_SNIPPET_CHARS for e in excerpts] == [
        False,
        False,
        short_tail,
        short_tail,
    ]


def test_agentcore_retries_throttling_with_backoff(monkeypatch):
    seen = {}

    class _Session:
        region_name = "us-west-2"

        def client(self, name, **kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop")

    monkeypatch.setattr(ws.boto3, "Session", _Session)
    with pytest.raises(RuntimeError):
        ws._AgentCore()._search("q", 1)
    assert seen["config"].retries == {"total_max_attempts": 6, "mode": "adaptive"}


@pytest.mark.asyncio
async def test_perplexity_sizes_its_own_excerpt(monkeypatch):
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.read()
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "https://p.com", "snippet": "x " * 2000}]}
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        ws.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    results = await ws._Perplexity("k", excerpt_tokens=250).search("q", 3)
    assert b'"max_tokens_per_page":250' in seen["body"].replace(b" ", b"")
    assert len(results[0]["snippet"]) == 1250


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_id", "merged", "fetch_module"),
    [
        ("eval-search-w-base-case-1", False, "strands_harness.tools.web_fetch"),
        ("eval-search-w-p-long-case-1", True, "strands_harness.tools.web_fetch"),
        ("eval-search-w-p-read-case-1", True, "strandly.tools.context_fetch"),
        ("eval-search-w-p-ctl-case-1", True, "strands_harness.tools.web_fetch"),
        ("eval-search-w-p-lab-case-1", True, "strands_harness.tools.web_fetch"),
        ("eval-search-w-p-rule-case-1", True, "strands_harness.tools.web_fetch"),
        ("eval-search-w-p-cut-case-1", True, "strands_harness.tools.web_fetch"),
        ("eval-search-w-p-must-case-1", True, "strands_harness.tools.web_fetch"),
        ("eval-search-w-p-noex-case-1", True, "strands_harness.tools.web_fetch"),
        ("eval-search-w-p-prev-case-1", True, "strands_harness.tools.web_fetch"),
        ("someone-else", True, "strands_harness.tools.web_fetch"),
    ],
)
async def test_search_eval_legs_pick_their_tools(tmp_path, session_id, merged, fetch_module):
    agent = await build_agent(
        Config(values={"STRANDLY_PERPLEXITY_API_KEY": "k"}),
        RuntimeContext(cwd=str(tmp_path), session_id=session_id),
        model=BEDROCK_MODEL,
    )
    registry = agent.tool_registry.registry
    assert (
        "two independent web indexes" in registry["web_search"].tool_spec["description"]
    ) is merged
    assert registry["web_fetch"]._tool_func.__module__ == fetch_module


@pytest.mark.asyncio
async def test_context_fetch_falls_back_to_curl(monkeypatch):
    from strandly.tools import context_fetch as cf

    real = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"results": [{"status": {"type": "blocked"}}]})
    )
    monkeypatch.setattr(cf.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))
    curl: list[str] = []

    async def fake_curl(sandbox: Any, url: str, transport: str) -> tuple[str, str]:
        curl.append(url)
        return url, "page text"

    monkeypatch.setattr(cf, "_fetch_text", fake_curl)
    tool = cf.make_context_web_fetch("k")

    class _Ctx:
        class agent:
            sandbox = None

    assert await tool._tool_func(url="https://example.com/x", tool_context=_Ctx()) == "page text"
    assert curl == ["https://example.com/x"]


class _FixedIndex:
    def __init__(self, name: str, results: list[dict[str, str]]) -> None:
        self.name, self.results = name, results

    async def search(self, query: str, max_results: int) -> list[dict[str, str]]:
        return self.results


@pytest.mark.asyncio
async def test_labels_say_which_index_returned_each_result():
    agentcore = _FixedIndex(
        "agentcore",
        [
            {"title": "A", "url": "https://a.com/x", "snippet": "a"},
            {"title": "S", "url": "https://s.com/x", "snippet": "s"},
        ],
    )
    perplexity = _FixedIndex(
        "perplexity",
        [
            {"title": "P", "url": "https://p.com/x", "snippet": "p"},
            {"title": "S", "url": "https://www.s.com/x/", "snippet": "ss"},
        ],
    )
    tool = ws.make_web_search("k", indexes=(agentcore, perplexity), labels=True)

    out = await tool._tool_func(query="q")

    assert (
        out.splitlines()[0]
        == "Sources (from two search indexes; each result says which index returned it):"
    )
    assert "https://a.com/x (found by: AgentCore)" in out
    assert "https://p.com/x (found by: Perplexity)" in out
    assert "https://s.com/x (found by: both)" in out


def test_only_the_rule_leg_asks_to_fetch_single_index_pages():
    rule = "fetch the page to confirm them"
    assert rule in ws.make_web_search("k", labels=True, cite_rule=True).tool_spec["description"]
    assert rule not in ws.make_web_search("k", labels=True).tool_spec["description"]
    assert (
        ws.make_web_search("k")
        .tool_spec["description"]
        .endswith("merged into one list with\nrepeated links removed.")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("chars", "shown"), [(0, None), (3, "ppp")])
async def test_perplexity_only_excerpts_are_cut(chars, shown):
    agentcore = _FixedIndex(
        "agentcore",
        [
            {"title": "A", "url": "https://a.com/x", "snippet": "aaaaa"},
            {"title": "S", "url": "https://s.com/x", "snippet": "s"},
        ],
    )
    perplexity = _FixedIndex(
        "perplexity",
        [
            {"title": "P", "url": "https://p.com/x", "snippet": "ppppp"},
            {"title": "S", "url": "https://www.s.com/x/", "snippet": "sssss"},
        ],
    )
    tool = ws.make_web_search("k", indexes=(agentcore, perplexity), perplexity_only_chars=chars)

    lines = (await tool._tool_func(query="q")).splitlines()

    after_p = lines[lines.index("2. P — https://p.com/x") + 1]
    assert after_p == f"   {shown}" if shown else after_p.startswith("3. ")
    assert "   aaaaa" in lines
    assert "   sssss" in lines  # a page both indexes returned keeps its longer excerpt


def test_only_the_must_leg_has_the_firm_rule():
    firm = (
        "IMPORTANT: It is paramount that you fetch every page only one of the two indexes returned"
    )
    assert firm in ws.make_web_search("k", labels=True, must_rule=True).tool_spec["description"]
    assert firm not in ws.make_web_search("k", labels=True, cite_rule=True).tool_spec["description"]
