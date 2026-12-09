"""Live smoke test against the real MIND API.

Skipped unless MIND_TEST_API_KEY is set. Use a key for a throwaway test account,
never a personal or admin key. Every MIND entry it creates is deleted at the end.

    MIND_TEST_API_KEY=mind_... pytest tests/integration_tests -m live
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator

import pytest

from agno_mind import MindApiError, MindClient, MindKnowledge, MindTools

API_KEY = os.environ.get("MIND_TEST_API_KEY")
BASE_URL = os.environ.get("MIND_BASE_URL")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not API_KEY, reason="MIND_TEST_API_KEY not set"),
]


@pytest.fixture(scope="module")
def client() -> MindClient:
    return MindClient(api_key=API_KEY, base_url=BASE_URL)


@pytest.fixture(scope="module")
def created(client: MindClient) -> Iterator[list[str]]:
    ids: list[str] = []
    yield ids
    errors = []
    for entry_id in ids:
        try:
            client.delete_entry(entry_id)
        except MindApiError as e:
            if e.status != 404:
                errors.append(f"{entry_id}: {e}")
    assert not errors, f"cleanup failed: {errors}"


def test_tools_round_trip(client: MindClient, created: list[str]) -> None:
    tools = MindTools(client=client, default_tags=["agno", "smoke-test"])
    marker = f"agno-mind smoke {int(time.time())}"
    out = json.loads(tools.mind_remember(f"{marker}: the team prefers short briefs."))
    assert out["stored"] is True and out["id"], out
    created.append(out["id"])
    assert marker in client.get_entry(out["id"])["content"]

    answer = tools.mind_query("What does the team prefer for briefs?")
    assert isinstance(answer, str) and not answer.startswith("Error:"), answer
    context = tools.mind_context(sections=["recent"], max_tokens=500)
    assert isinstance(context, str) and not context.startswith("Error:"), context


async def test_async_tools_and_knowledge(client: MindClient, created: list[str]) -> None:
    tools = MindTools(client=client, default_tags=["agno", "smoke-test"])
    out = json.loads(await tools.amind_remember(f"agno-mind async smoke {int(time.time())}"))
    assert out["id"], out
    created.append(out["id"])

    knowledge = MindKnowledge(client=client, fail_open=False, max_context_tokens=2000)
    docs = await knowledge.aretrieve("What does the team prefer for briefs?")
    assert isinstance(docs, list)
    for doc in docs:
        assert doc.content and doc.meta_data["source"] == "MIND"
