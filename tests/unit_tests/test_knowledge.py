from __future__ import annotations

import pytest
from agno.agent import Agent
from agno.knowledge.document import Document
from agno.knowledge.protocol import KnowledgeProtocol

from agno_mind import MindApiError, MindClient, MindKnowledge
from tests.unit_tests.conftest import FakeMind


def test_satisfies_protocol(client: MindClient) -> None:
    assert isinstance(MindKnowledge(client=client), KnowledgeProtocol)


def test_retrieve_returns_one_document(client: MindClient, fake_mind: FakeMind) -> None:
    docs = MindKnowledge(client=client, mode="local", max_context_tokens=2000).retrieve(
        "Who is Dana?", max_results=5, filters=None
    )
    assert len(docs) == 1 and isinstance(docs[0], Document)
    assert docs[0].content == "ctx for Who is Dana?"
    assert docs[0].meta_data == {"source": "MIND", "query": "Who is Dana?", "sources": ["doc A"]}
    assert fake_mind.calls[-1][2] == {
        "query": "Who is Dana?",
        "retrieve_only": True,
        "mode": "local",
        "max_context_tokens": 2000,
    }


async def test_aretrieve(client: MindClient) -> None:
    docs = await MindKnowledge(client=client).aretrieve("q")
    assert docs[0].content == "ctx for q"


def test_empty_response_yields_no_documents(
    client: MindClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "query", lambda *a, **k: {"response": "", "empty": True})
    assert MindKnowledge(client=client).retrieve("q") == []


def test_fail_open_and_closed(client: MindClient, fake_mind: FakeMind) -> None:
    fake_mind.fail = True
    assert MindKnowledge(client=client).retrieve("q") == []
    with pytest.raises(MindApiError):
        MindKnowledge(client=client, fail_open=False).retrieve("q")


def test_build_context_and_tools(client: MindClient) -> None:
    k = MindKnowledge(client=client)
    assert "MIND" in k.build_context(enable_agentic_filters=False)
    assert k.get_tools() == []
    assert MindKnowledge(client=client, instructions=None).build_context() == ""


def test_callable_as_knowledge_retriever(client: MindClient) -> None:
    out = MindKnowledge(client=client)(query="q", num_documents=3)
    assert out == [
        {
            "name": "MIND",
            "content": "ctx for q",
            "meta_data": {"source": "MIND", "query": "q", "sources": ["doc A"]},
        }
    ]


def test_agent_search_uses_mind(client: MindClient, fake_mind: FakeMind) -> None:
    from agno.agent import _messages

    agent = Agent(knowledge=MindKnowledge(client=client), search_knowledge=True)
    docs = _messages.get_relevant_docs_from_knowledge(agent, query="Where does Dana live?")
    assert docs and docs[0]["content"] == "ctx for Where does Dana live?"
    assert fake_mind.calls[-1][1] == "/developer/v1/query"


async def test_agent_async_search_uses_mind(client: MindClient) -> None:
    from agno.agent import _messages

    agent = Agent(knowledge=MindKnowledge(client=client), search_knowledge=True)
    docs = await _messages.aget_relevant_docs_from_knowledge(agent, query="q2")
    assert docs and docs[0]["content"] == "ctx for q2"
