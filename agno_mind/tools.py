"""MindTools: an Agno toolkit that gives agents MIND as their long-term memory."""

from __future__ import annotations

import json
from typing import Any, Optional

from agno.tools import Toolkit
from agno.utils.log import log_error

from agno_mind.client import MindApiError, MindClient, render_context

_SECTIONS = ("soul", "user", "rules", "priorities", "recent")
_MODES = ("mix", "hybrid", "global", "local", "naive")

INSTRUCTIONS = (
    "You have MIND, the user's long-term memory. Call mind_context once at the start "
    "of a task. Call mind_query before answering questions about the user's people, "
    "projects, decisions or history. Call mind_remember after finishing non-trivial "
    "work or learning a durable fact, writing a self-contained note with names and dates."
)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _error(action: str, e: Exception) -> str:
    log_error(f"MIND {action} failed: {e}")
    if isinstance(e, MindApiError):
        return f"Error: MIND {action} failed with status {e.status}: {e.body[:300]}"
    return f"Error: MIND {action} failed: {e}"


def _format_query(res: Any) -> str:
    res = res if isinstance(res, dict) else {"response": res}
    context = res.get("response") or ""
    if not context:
        return "MIND returned no context for this query. Try a more specific question."
    sources = res.get("sources") or []
    if sources:
        context += "\n\nSources:\n" + "\n".join(f"- {s}" for s in sources)
    return str(context)


def _format_context(res: Any) -> str:
    return render_context(res if isinstance(res, dict) else None) or "MIND returned no context."


def _format_entry(res: Any, title: Optional[str]) -> str:
    res = res if isinstance(res, dict) else {}
    return _dump(
        {
            "stored": True,
            "id": res.get("id") or res.get("entry_id"),
            "title": res.get("title") or title,
        }
    )


class MindTools(Toolkit):
    """MIND memory tools for Agno agents: ``mind_query``, ``mind_remember`` and ``mind_context``.

    Calls the MIND Developer REST API (https://m-i-n-d.ai/developer/v1) with an
    ``X-API-Key`` header. The key comes from ``api_key`` or the ``MIND_API_KEY``
    environment variable. Every tool has a native async variant, so ``agent.arun``
    does not block the event loop.

    Args:
        api_key: MIND API key (starts with ``mind_``). Defaults to ``MIND_API_KEY``.
        base_url: MIND base URL. Defaults to ``MIND_BASE_URL`` or https://m-i-n-d.ai.
        client: A ready ``MindClient``; overrides ``api_key`` and ``base_url``.
        enable_query: Expose ``mind_query``.
        enable_remember: Expose ``mind_remember``.
        enable_context: Expose ``mind_context``.
        all: Expose every tool regardless of the enable flags.
        default_tags: Tags added to every entry ``mind_remember`` stores.
        folder: MIND folder (id, name or "Parent/Child" path) for stored entries.
            Omit it and MIND files entries itself.
        max_context_tokens: Retrieval ceiling for ``mind_query`` (1000 to 30000).
        timeout: HTTP timeout in seconds.
        add_instructions: Add a short usage guide for the tools to the system prompt.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        *,
        client: Optional[MindClient] = None,
        enable_query: bool = True,
        enable_remember: bool = True,
        enable_context: bool = True,
        all: bool = False,
        default_tags: Optional[list[str]] = None,
        folder: Optional[str] = None,
        max_context_tokens: int = 8000,
        timeout: float = 60.0,
        add_instructions: bool = True,
        **kwargs: Any,
    ) -> None:
        self.client = client or MindClient(api_key=api_key, base_url=base_url, timeout=timeout)
        self.default_tags = list(default_tags) if default_tags is not None else ["agno"]
        self.folder = folder
        self.max_context_tokens = max_context_tokens

        tools: list[Any] = []
        async_tools: list[tuple[Any, str]] = []
        if enable_query or all:
            tools.append(self.mind_query)
            async_tools.append((self.amind_query, "mind_query"))
        if enable_remember or all:
            tools.append(self.mind_remember)
            async_tools.append((self.amind_remember, "mind_remember"))
        if enable_context or all:
            tools.append(self.mind_context)
            async_tools.append((self.amind_context, "mind_context"))

        kwargs.setdefault("instructions", INSTRUCTIONS)
        super().__init__(
            name="mind_tools",
            tools=tools,
            async_tools=async_tools,
            add_instructions=add_instructions,
            **kwargs,
        )

    # -- request bodies --------------------------------------------------------
    def _query_body(self, mode: Optional[str]) -> dict[str, Any]:
        return {
            "retrieve_only": True,
            "mode": mode if mode in _MODES else None,
            "max_context_tokens": self.max_context_tokens,
        }

    def _entry_body(self, title: Optional[str], tags: Optional[list[str]]) -> dict[str, Any]:
        merged = list(dict.fromkeys([*self.default_tags, *(tags or [])]))
        return {"title": title, "tags": merged, "folder": self.folder}

    @staticmethod
    def _context_body(
        sections: Optional[list[str]], for_task: Optional[str], max_tokens: Optional[int]
    ) -> dict[str, Any]:
        picked = [s for s in sections or [] if s in _SECTIONS] or None
        return {"sections": picked, "for_task": for_task, "max_tokens": max_tokens}

    # -- mind_query --------------------------------------------------------------
    def mind_query(self, query: str, mode: Optional[str] = None) -> str:
        """Search MIND, the user's long-term memory and knowledge graph (people, projects,
        decisions, past outcomes). Call this before answering questions about the user's world.
        An empty result means the query missed, not that the thing does not exist.

        Args:
            query (str): A specific, full-sentence question.
            mode (str, optional): Search mode: mix (most complete), hybrid, global (themes),
                local (one entity) or naive (exact passages). Omit for the server default.

        Returns:
            str: Retrieved context with its sources.
        """
        try:
            return _format_query(self.client.query(query, **self._query_body(mode)))
        except Exception as e:
            return _error("query", e)

    async def amind_query(self, query: str, mode: Optional[str] = None) -> str:
        """Search MIND, the user's long-term memory and knowledge graph (people, projects,
        decisions, past outcomes). Call this before answering questions about the user's world.
        An empty result means the query missed, not that the thing does not exist.

        Args:
            query (str): A specific, full-sentence question.
            mode (str, optional): Search mode: mix (most complete), hybrid, global (themes),
                local (one entity) or naive (exact passages). Omit for the server default.

        Returns:
            str: Retrieved context with its sources.
        """
        try:
            return _format_query(await self.client.aquery(query, **self._query_body(mode)))
        except Exception as e:
            return _error("query", e)

    # -- mind_remember -----------------------------------------------------------
    def mind_remember(
        self, content: str, title: Optional[str] = None, tags: Optional[list[str]] = None
    ) -> str:
        """Save something worth remembering to MIND: a fact, preference, decision or the
        outcome of a task. Stored as a private entry. Write a self-contained note with names
        and dates so it can be found later.

        Args:
            content (str): What to remember, as a complete, self-contained note.
            title (str, optional): Short plain-language title.
            tags (list[str], optional): Extra tags.

        Returns:
            str: JSON with the stored entry id and title.
        """
        try:
            res = self.client.create_entry(content, **self._entry_body(title, tags))
            return _format_entry(res, title)
        except Exception as e:
            return _error("remember", e)

    async def amind_remember(
        self, content: str, title: Optional[str] = None, tags: Optional[list[str]] = None
    ) -> str:
        """Save something worth remembering to MIND: a fact, preference, decision or the
        outcome of a task. Stored as a private entry. Write a self-contained note with names
        and dates so it can be found later.

        Args:
            content (str): What to remember, as a complete, self-contained note.
            title (str, optional): Short plain-language title.
            tags (list[str], optional): Extra tags.

        Returns:
            str: JSON with the stored entry id and title.
        """
        try:
            res = await self.client.acreate_entry(content, **self._entry_body(title, tags))
            return _format_entry(res, title)
        except Exception as e:
            return _error("remember", e)

    # -- mind_context ------------------------------------------------------------
    def mind_context(
        self,
        sections: Optional[list[str]] = None,
        for_task: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Load the user's persistent context from MIND: identity, operating rules, current
        priorities and recent activity. Call once at the start of a task. Each item carries a
        date; when two items conflict, the newer one wins.

        Args:
            sections (list[str], optional): Any of soul, user, rules, priorities, recent.
                Defaults to all five.
            for_task (str, optional): One or two sentences on the task, to steer retrieval.
            max_tokens (int, optional): Soft size ceiling (default 6000).

        Returns:
            str: The context, one dated item per line, grouped by section.
        """
        try:
            res = self.client.context(**self._context_body(sections, for_task, max_tokens))
            return _format_context(res)
        except Exception as e:
            return _error("context", e)

    async def amind_context(
        self,
        sections: Optional[list[str]] = None,
        for_task: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Load the user's persistent context from MIND: identity, operating rules, current
        priorities and recent activity. Call once at the start of a task. Each item carries a
        date; when two items conflict, the newer one wins.

        Args:
            sections (list[str], optional): Any of soul, user, rules, priorities, recent.
                Defaults to all five.
            for_task (str, optional): One or two sentences on the task, to steer retrieval.
            max_tokens (int, optional): Soft size ceiling (default 6000).

        Returns:
            str: The context, one dated item per line, grouped by section.
        """
        try:
            res = await self.client.acontext(**self._context_body(sections, for_task, max_tokens))
            return _format_context(res)
        except Exception as e:
            return _error("context", e)
