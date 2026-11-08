"""Clone rollback ownership against real, embedded Qdrant collections."""

import pytest

from hy_memory.client import HyMemoryClient
from hy_memory.config import MemoryConfig
from hy_memory.models.memory import MemoryLayer, MemoryNode
from hy_memory.pipelines._retrieval import bm25_fastembed


@pytest.fixture
def client(tmp_path, monkeypatch):
    pytest.importorskip("qdrant_client")
    monkeypatch.setenv("MEMORY_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("MEMORY_ENABLE_GRAPH", "false")
    # Dense vectors are supplied below. BM25 is unrelated to alias ownership
    # and its optional model must never download during this integration test.
    monkeypatch.setattr(bm25_fastembed, "is_available", lambda: False)
    config = MemoryConfig.from_dict({
        "vector_store": {
            "provider": "qdrant",
            "host": "",
            "collection_name": "clone_alias_ownership",
            "persist_directory": str(tmp_path / "vectors"),
            "embedding_dims": 4,
        },
        "embedder": {"embedding_dims": 4},
        "cache": {"backend": "sqlite", "db_path": str(tmp_path / "cache.db")},
        "history": {"enable": False},
        "graph_store": {"db_path": str(tmp_path / "graph")},
    })
    instance = HyMemoryClient(config, mode="lite")
    assert instance._vector_store._is_local
    yield instance
    instance.close()


async def seed_async(client, node_id, user_id, agent_id, layer=MemoryLayer.L2_FACT):
    node = MemoryNode(
        node_id=node_id, user_id=user_id, agent_id=agent_id,
        content=f"Keep {node_id}", layer=layer,
    )
    node.embedding = [1.0, 0.0, 0.0, 0.0]
    await client._vector_store.upsert(node)
    assert await client._vector_store.replace_retrieval_clauses(
        node, ["First alias", "Second alias"],
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    ) == 2
    return node


def seed(client, *args, **kwargs):
    return client._loop_thread.run(seed_async(client, *args, **kwargs))


def nodes(client, user_id):
    return {
        node.node_id: node
        for node in client._loop_thread.run(client._vector_store.list_by_user(
            user_id, allow_raw_layer=True,
        ))
    }


def aliases(client, user_id):
    rows = client._loop_thread.run(
        client._vector_store.export_retrieval_clause_snapshot(src_user_id=user_id)
    )
    return sorted(rows, key=lambda row: (
        row["payload"]["parent_id"], row["payload"]["clause_index"],
    ))


@pytest.mark.parametrize("copy_api", ["snapshot", "legacy"])
def test_partial_alias_copy_failure_preserves_other_writes(client, monkeypatch, copy_api):
    seed(client, "source-one", "source", "agent-a")
    seed(client, "source-two", "source", "agent-a")
    seed(client, "existing", "destination", "agent-b")
    source_aliases = aliases(client, "source")
    existing_aliases = aliases(client, "destination")
    store = client._vector_store
    original_import = store.import_retrieval_clause_snapshot
    original_export = store.export_retrieval_clause_snapshot
    attempted_ids = set()
    independent_aliases = []

    async def fail_after_partial_import(snapshot, *, dst_user_id, id_map):
        attempted_ids.update(id_map.values())
        # This write occurs after the destination empty check and shares the
        # clone's agent, so even user+agent cleanup would delete it incorrectly.
        await seed_async(client, "independent", dst_user_id, "agent-a")
        independent_aliases.extend(
            row for row in await original_export(
                src_user_id=dst_user_id,
            ) if row["payload"]["parent_id"] == "independent"
        )
        assert len(snapshot) == 4
        assert await original_import(
            snapshot[:1], dst_user_id=dst_user_id, id_map=id_map,
        ) == 1
        partial = await original_export(src_user_id=dst_user_id)
        assert any(row["payload"]["parent_id"] in attempted_ids for row in partial)
        raise OSError("simulated failure after first alias write")

    if copy_api == "snapshot":
        monkeypatch.setattr(store, "import_retrieval_clause_snapshot", fail_after_partial_import)
    else:
        async def fail_legacy(*, src_user_id, dst_user_id, id_map, agent_id=None):
            snapshot = await original_export(src_user_id=src_user_id, agent_id=agent_id)
            return await fail_after_partial_import(snapshot, dst_user_id=dst_user_id, id_map=id_map)

        monkeypatch.setattr(store, "export_retrieval_clause_snapshot", None)
        monkeypatch.setattr(store, "clone_retrieval_clauses", fail_legacy)

    result = client.clone_user("source", "destination", agent_id="agent-a")
    monkeypatch.setattr(store, "export_retrieval_clause_snapshot", original_export)

    assert result["success"] is False
    assert "simulated failure after first alias write" in result["error_message"]
    assert len(attempted_ids) == 2
    assert set(nodes(client, "destination")) == {"existing", "independent"}
    expected = sorted(existing_aliases + independent_aliases, key=lambda row: (
        row["payload"]["parent_id"], row["payload"]["clause_index"],
    ))
    assert aliases(client, "destination") == expected
    assert set(nodes(client, "source")) == {"source-one", "source-two"}
    assert aliases(client, "source") == source_aliases


@pytest.mark.parametrize("layer,agent_id", [
    (MemoryLayer.L2_FACT, "agent-a"),
    (MemoryLayer.L0_BASIC_INFO, ""),
])
def test_successful_clone_copies_alias_vectors_and_preserves_source(client, layer, agent_id):
    source = seed(client, "source-node", "source", agent_id, layer)
    before = aliases(client, "source")
    # Unscoped cloning includes empty-agent L0 aliases as well as their parent.
    result = client.clone_user("source", "destination")

    assert result["success"] is True
    assert result["cloned_count"] == 1
    destination = nodes(client, "destination")
    assert len(destination) == 1
    copied = next(iter(destination.values()))
    assert copied.node_id != source.node_id
    assert copied.agent_id == agent_id
    assert copied.layer == layer
    assert copied.embedding == source.embedding
    expected = []
    for row in before:
        payload = dict(row["payload"], parent_id=copied.node_id, user_id="destination")
        expected.append({"payload": payload, "vector": row["vector"]})
    assert aliases(client, "destination") == expected
    assert aliases(client, "source") == before
    assert set(nodes(client, "source")) == {source.node_id}


def test_read_failure_preserves_existing_aliases(client, monkeypatch):
    seed(client, "source-node", "source", "agent-a")
    seed(client, "existing", "destination", "agent-b")
    before = aliases(client, "destination")
    source_before = aliases(client, "source")
    original_list = client._vector_store.list_by_user

    async def fail_source_read(user_id, **kwargs):
        if user_id == "source":
            raise OSError("simulated source read failure")
        return await original_list(user_id, **kwargs)

    monkeypatch.setattr(client._vector_store, "list_by_user", fail_source_read)
    result = client.clone_user("source", "destination", agent_id="agent-a")
    assert result["success"] is False
    assert set(nodes(client, "destination")) == {"existing"}
    assert aliases(client, "destination") == before
    assert aliases(client, "source") == source_before


def test_failed_l0_clone_removes_empty_agent_aliases(client, monkeypatch):
    seed(client, "source-profile", "source", "", MemoryLayer.L0_BASIC_INFO)
    source_before = aliases(client, "source")
    store = client._vector_store
    original_import = store.import_retrieval_clause_snapshot
    independent_aliases = []

    async def fail_after_profile_alias(snapshot, *, dst_user_id, id_map):
        assert len(snapshot) == 2
        assert all(row["payload"]["agent_id"] == "" for row in snapshot)
        await seed_async(
            client, "independent-profile", dst_user_id, "", MemoryLayer.L0_BASIC_INFO,
        )
        independent_aliases.extend(await store.export_retrieval_clause_snapshot(
            src_user_id=dst_user_id,
        ))
        assert await original_import(
            snapshot[:1], dst_user_id=dst_user_id, id_map=id_map,
        ) == 1
        raise OSError("simulated failure after empty-agent alias write")

    monkeypatch.setattr(store, "import_retrieval_clause_snapshot", fail_after_profile_alias)
    result = client.clone_user("source", "destination")

    assert result["success"] is False
    assert "simulated failure after empty-agent alias write" in result["error_message"]
    assert set(nodes(client, "destination")) == {"independent-profile"}
    assert aliases(client, "destination") == sorted(independent_aliases, key=lambda row: (
        row["payload"]["parent_id"], row["payload"]["clause_index"],
    ))
    assert set(nodes(client, "source")) == {"source-profile"}
    assert aliases(client, "source") == source_before
