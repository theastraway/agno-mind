from __future__ import annotations

import json

import pytest
from agno.agent import Agent
from agno.tools import Toolkit

from agno_mind import MindClient, MindTools
from tests.unit_tests.conftest import FakeMind


def test_is_toolkit_with_three_tools(client: MindClient) -> None:
    tools = MindTools(client=client)
    assert isinstance(tools, Toolkit)
    assert tools.name == "mind_tools"
    assert set(tools.get_functions()) == {"mind_query", "mind_remember", "mind_context"}
    assert set(tools.get_async_functions()) == {"mind_query", "mind_remember", "mind_context"}


def test_enable_flags(client: MindClient) -> None:
    only_query = MindTools(client=client, enable_remember=False, enable_context=False)
    assert set(only_query.get_functions()) == {"mind_query"}
    everything = MindTools(
        client=client, enable_query=False, enable_remember=False, enable_context=False, all=True
    )
    assert len(everything.get_functions()) == 3


def test_function_schema_from_docstrings(client: MindClient) -> None:
    fn = MindTools(client=client).get_functions()["mind_remember"]
    fn.process_entrypoint()
    params = fn.parameters["properties"]
    assert set(params) == {"content", "title", "tags"}
    assert fn.parameters["required"] == ["content"]
    assert "self-contained" in (fn.description or "")


def test_instructions_added(client: MindClient) -> None:
    tools = MindTools(client=client)
    assert tools.add_instructions is True
    assert "mind_query" in (tools.instructions or "")


def test_query_sends_retrieve_only(client: MindClient, fake_mind: FakeMind) -> None:
    out = MindTools(client=client, max_context_tokens=4000).mind_query("Who is Dana?", mode="mix")
    assert out.startswith("ctx for Who is Dana?")
    assert "- doc A" in out
    method, path, body = fake_mind.calls[-1]
    assert (method, path) == ("POST", "/developer/v1/query")
    assert body == {
        "query": "Who is Dana?",
        "retrieve_only": True,
        "mode": "mix",
        "max_context_tokens": 4000,
    }


def test_query_drops_unknown_mode(client: MindClient, fake_mind: FakeMind) -> None:
    MindTools(client=client).mind_query("q", mode="bogus")
    assert "mode" not in fake_mind.calls[-1][2]


def test_remember_merges_tags_and_folder(client: MindClient, fake_mind: FakeMind) -> None:
    tools = MindTools(client=client, default_tags=["agno", "crm"], folder="Agents/Agno")
    out = json.loads(tools.mind_remember("Dana prefers mornings.", title="Dana", tags=["crm", "x"]))
    assert out == {"stored": True, "id": "e1", "title": "Dana"}
    assert fake_mind.entries["e1"] == {
        "content": "Dana prefers mornings.",
        "title": "Dana",
        "tags": ["agno", "crm", "x"],
        "folder": "Agents/Agno",
    }


def test_remember_default_tag(client: MindClient, fake_mind: FakeMind) -> None:
    MindTools(client=client).mind_remember("fact")
    assert fake_mind.entries["e1"] == {"content": "fact", "tags": ["agno"]}


def test_context_renders_sections(client: MindClient, fake_mind: FakeMind) -> None:
    out = MindTools(client=client).mind_context(sections=["user", "nope"], max_tokens=500)
    assert out == "## USER\n- Dana [2026-12-01]"
    assert fake_mind.calls[-1][2] == {"sections": ["user"], "max_tokens": 500}


def test_errors_are_returned_not_raised(client: MindClient, fake_mind: FakeMind) -> None:
    fake_mind.fail = True
    tools = MindTools(client=client)
    assert tools.mind_query("q").startswith("Error: MIND query failed with status 503")
    assert tools.mind_remember("x").startswith("Error: MIND remember failed")
    assert tools.mind_context().startswith("Error: MIND context failed")


async def test_async_variants(client: MindClient, fake_mind: FakeMind) -> None:
    tools = MindTools(client=client)
    assert (await tools.amind_query("Who?")).startswith("ctx for Who?")
    assert json.loads(await tools.amind_remember("note"))["id"] == "e1"
    assert "Dana" in await tools.amind_context()
    fake_mind.fail = True
    assert (await tools.amind_query("q")).startswith("Error:")


def test_reads_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_API_KEY", "mind_env")
    tools = MindTools()
    assert tools.client._headers["X-API-Key"] == "mind_env"
    assert "mind_env" not in repr(tools.client)


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIND_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MIND API key"):
        MindTools()


def test_agent_accepts_toolkit(client: MindClient) -> None:
    agent = Agent(tools=[MindTools(client=client)])
    assert any(isinstance(t, MindTools) for t in agent.tools)
