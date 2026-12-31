"""Experiment only: the search eval's legs, chosen by session id so one deployment serves them all."""

from __future__ import annotations

# Prod's tools; the merged web_search with Perplexity-sized excerpts; the same plus web_fetch that
# reads pages through Perplexity's Context API; and the short-tail list.
_PREFIXES = {
    "eval-search-w-base-": "base",
    "eval-search-w-p-long-": "long",
    "eval-search-w-p-read-": "read",
    "eval-search-w-p-tail-": "tail",
    # The final run: the long leg again, with index labels, with labels and the citing rule, and
    # the first merged setup (harness-length excerpts, web_search results cut like any tool's).
    "eval-search-w-p-ctl-": "long",
    "eval-search-w-p-lab-": "lab",
    "eval-search-w-p-rule-": "rule",
    "eval-search-w-p-cut-": "cut",
    # The last run: labels with a firmer citing rule; and the long leg with the excerpts of
    # Perplexity-only results removed, or cut to a 200-character preview.
    "eval-search-w-p-must-": "must",
    "eval-search-w-p-noex-": "noex",
    "eval-search-w-p-prev-": "prev",
}

#: Tokens of Perplexity-extracted text per result in the ``long`` and ``read`` legs.
LONG_EXCERPT_TOKENS = 250


def eval_leg(session_id: str | None) -> str | None:
    """The leg a search-eval session runs, or None for every other session."""
    sid = session_id or ""
    return next((leg for prefix, leg in _PREFIXES.items() if sid.startswith(prefix)), None)
