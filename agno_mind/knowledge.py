"""MindKnowledge: MIND as an Agno knowledge source (implements ``KnowledgeProtocol``).

Pass it as ``Agent(knowledge=MindKnowledge())``. With ``search_knowledge=True`` (the
default) the agent's built-in knowledge search tool queries MIND; with
``add_knowledge_to_context=True`` MIND context is added to each user message.
MIND is read-only here; give the agent ``MindTools`` to write memories.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from agno.knowledge.document import Document

from agno_mind.client import MindClient

DEFAULT_CONTEXT = (
    "You can search MIND, the user's long-term memory and knowledge graph, with the "
    "search_knowledge_base tool. Search it before answering questions about the user's "
    "people, projects, decisions or history. Ask specific, full-sentence questions."
)


class MindKnowledge:
    """Read-only Agno knowledge backed by MIND's knowledge graph.

    Each search is one retrieve-only ``POST /developer/v1/query`` call (no MIND
    credits). MIND returns one assembled context block, so a search yields a
    single ``Document`` whose ``meta_data`` carries the MIND sources.

    Args:
        api_key: MIND API key. Defaults to ``MIND_API_KEY``.
        base_url: MIND base URL. Defaults to ``MIND_BASE_URL`` or https://m-i-n-d.ai.
        client: A ready ``MindClient``; overrides ``api_key`` and ``base_url``.
        mode: MIND search mode (mix, hybrid, global, local, naive). None uses the server default.
        max_context_tokens: Retrieval ceiling per search (1000 to 30000).
        max_results: Kept for Agno compatibility; MIND returns one context block.
        instructions: Text added to the system prompt when ``search_knowledge`` is on.
        fail_open: Return no documents instead of raising when MIND is unreachable.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        *,
        client: Optional[MindClient] = None,
        mode: Optional[str] = None,
        max_context_tokens: int = 6000,
        max_results: int = 1,
        instructions: Optional[str] = DEFAULT_CONTEXT,
        fail_open: bool = True,
    ) -> None:
        self.client = client or MindClient(api_key=api_key, base_url=base_url)
        self.mode = mode
        self.max_context_tokens = max_context_tokens
        self.max_results = max_results
        self.instructions = instructions
        self.fail_open = fail_open

    def __repr__(self) -> str:
        return f"MindKnowledge(client={self.client!r}, mode={self.mode!r})"

    # -- KnowledgeProtocol -----------------------------------------------------
    def build_context(self, **kwargs: Any) -> str:
        return self.instructions or ""

    def get_tools(self, **kwargs: Any) -> list[Callable[..., Any]]:
        # Agno's own search_knowledge_base tool calls retrieve()/aretrieve().
        return []

    async def aget_tools(self, **kwargs: Any) -> list[Callable[..., Any]]:
        return []

    def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        try:
            res = self.client.query(query, **self._body())
        except Exception:
            if self.fail_open:
                return []
            raise
        return self._documents(res, query)

    async def aretrieve(self, query: str, **kwargs: Any) -> list[Document]:
        try:
            res = await self.client.aquery(query, **self._body())
        except Exception:
            if self.fail_open:
                return []
            raise
        return self._documents(res, query)

    # Plain alias so the object also works as Agent(knowledge_retriever=...).
    def __call__(
        self, query: str, num_documents: Optional[int] = None, **kwargs: Any
    ) -> Optional[list[dict[str, Any]]]:
        docs = self.retrieve(query)
        return [d.to_dict() for d in docs] or None

    # -- helpers ---------------------------------------------------------------
    def _body(self) -> dict[str, Any]:
        return {
            "retrieve_only": True,
            "mode": self.mode,
            "max_context_tokens": self.max_context_tokens,
        }

    @staticmethod
    def _documents(res: Any, query: str) -> list[Document]:
        res = res if isinstance(res, dict) else {"response": res}
        content = str(res.get("response") or "").strip()
        if not content or res.get("empty") is True:
            return []
        meta: dict[str, Any] = {"source": "MIND", "query": query}
        if res.get("sources"):
            meta["sources"] = list(res["sources"])
        return [Document(content=content, name="MIND", meta_data=meta)]
