"""A failed clone must only remove records created by that clone attempt."""

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from hy_memory.client import HyMemoryClient
from hy_memory.config import MemoryConfig
from hy_memory.models.memory import MemoryLayer, MemoryNode


@pytest.fixture(params=["chroma", "faiss"])
def client(request, tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("MEMORY_ENABLE_GRAPH", "false")
    config = MemoryConfig.from_dict({
        "vector_store": {
            "provider": request.param,
            "collection_name": "clone_ownership",
            "persist_directory": str(tmp_path / "vectors"),
            "embedding_dims": 4,
        },
        "embedder": {"embedding_dims": 4},
        "cache": {"backend": "sqlite", "db_path": str(tmp_path / "cache.db")},
        "history": {"enable": False},
        "graph_store": {"db_path": str(tmp_path / "graph")},
    })
    instance = HyMemoryClient(config, mode="lite")
    yield instance
    instance.close()


def seed(client, node_id, user_id, agent_id, layer=MemoryLayer.L2_FACT):
    node = MemoryNode(
        node_id=node_id,
        user_id=user_id,
        agent_id=agent_id,
        content=f"Preserve {node_id}",
        layer=layer,
    )
    node.embedding = [1.0, 0.0, 0.0, 0.0]
    client._loop_thread.run(client._vector_store.upsert(node))
    return node


def attach_graph(client):
    from hy_memory.data.graph_store_kuzu import KuzuGraphStore

    graph = KuzuGraphStore(client._config)
    client._loop_thread.run(graph.initialize())
    assert graph._available
    client._graph_store = graph
    return graph


def stored_ids(client, user_id):
    return {
        node.node_id
        for node in client._loop_thread.run(
            client._vector_store.list_by_user(user_id, allow_raw_layer=True)
        )
    }


@pytest.mark.parametrize("failing_read", ["source", "destination"])
def test_clone_read_failure_preserves_destination(client, monkeypatch, failing_read):
    seed(client, "source-node", "source", "agent-a")
    seed(client, "unrelated-node", "destination", "agent-b")
    original_list = client._vector_store.list_by_user

    async def fail_one_read(user_id, **kwargs):
        if user_id == failing_read:
            raise OSError("simulated temporary storage read failure")
        return await original_list(user_id, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(client._vector_store, "list_by_user", fail_one_read)
        result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is False
    assert stored_ids(client, "source") == {"source-node"}
    assert stored_ids(client, "destination") == {"unrelated-node"}


def test_partial_clone_failure_preserves_other_writes(client, monkeypatch):
    seed(client, "source-node", "source", "agent-a")
    seed(client, "unrelated-node", "destination", "agent-b")
    original_upsert = client._vector_store.upsert_batch

    async def fail_after_partial_write(nodes):
        # A separate same-scope write arrives after the destination empty check.
        concurrent = MemoryNode(
            node_id="concurrent-node", user_id="destination", agent_id="agent-a",
            content="Independent new memory", layer=MemoryLayer.L2_FACT,
        )
        concurrent.embedding = [0.0, 1.0, 0.0, 0.0]
        await client._vector_store.upsert(concurrent)
        await original_upsert(nodes[:1])
        raise OSError("simulated failure after a partial batch write")

    monkeypatch.setattr(client._vector_store, "upsert_batch", fail_after_partial_write)
    result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is False
    assert stored_ids(client, "source") == {"source-node"}
    assert stored_ids(client, "destination") == {"unrelated-node", "concurrent-node"}


def test_successful_scoped_clone_preserves_other_agent(client):
    seed(client, "source-node", "source", "agent-a")
    seed(client, "unrelated-node", "destination", "agent-b")

    result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is True
    assert result["cloned_count"] == 1
    assert len(stored_ids(client, "destination")) == 2
    assert "unrelated-node" in stored_ids(client, "destination")


def test_nonempty_scoped_destination_rejected_without_changes(client):
    seed(client, "source-node", "source", "agent-a")
    seed(client, "existing-node", "destination", "agent-a")

    result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is False
    assert "already has memories" in result["error_message"]
    assert stored_ids(client, "destination") == {"existing-node"}


def test_failed_clone_preserves_destination_after_reopen(client, monkeypatch):
    seed(client, "source-node", "source", "agent-a")
    seed(client, "unrelated-node", "destination", "agent-b")
    original_list = client._vector_store.list_by_user

    async def fail_source_read(user_id, **kwargs):
        if user_id == "source":
            raise OSError("simulated temporary source read failure")
        return await original_list(user_id, **kwargs)

    monkeypatch.setattr(client._vector_store, "list_by_user", fail_source_read)
    result = client.clone_user("source", "destination", agent_id="agent-a")
    assert result["success"] is False
    config = client._config
    client.close()
    reopened = HyMemoryClient(config, mode="lite")
    try:
        assert stored_ids(reopened, "destination") == {"unrelated-node"}
    finally:
        reopened.close()


def test_source_read_failure_preserves_existing_graph(client, monkeypatch):
    graph = attach_graph(client)
    existing = seed(client, "unrelated-node", "destination", "agent-b")
    client._loop_thread.run(graph.upsert_memory_node(existing))
    assert client._loop_thread.run(graph.get_node(existing.node_id)) is not None
    original_list = client._vector_store.list_by_user

    async def fail_source_read(user_id, **kwargs):
        if user_id == "source":
            raise OSError("simulated temporary source read failure")
        return await original_list(user_id, **kwargs)

    monkeypatch.setattr(client._vector_store, "list_by_user", fail_source_read)
    result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is False
    assert client._loop_thread.run(graph.get_node(existing.node_id)) is not None


@pytest.mark.parametrize("agent_id", [None, "agent-a"])
def test_read_failure_never_attempts_cleanup(client, monkeypatch, agent_id):
    seed(client, "existing-node", "destination", "agent-a")
    monkeypatch.setattr(client._vector_store, "list_by_user", AsyncMock(side_effect=OSError("read failed")))
    deletes = [AsyncMock() for _ in range(4)]
    for name, mock in zip(
        ["delete", "delete_by_metadata", "delete_retrieval_clauses", "delete_retrieval_clauses_by_metadata"],
        deletes,
    ):
        monkeypatch.setattr(client._vector_store, name, mock)
    graph_cleanup = AsyncMock()
    monkeypatch.setattr(client, "_purge_graph_data", graph_cleanup)

    result = client.clone_user("source", "destination", agent_id=agent_id)

    assert result["success"] is False
    assert result["error_message"] == "read failed"
    for deletion in deletes + [graph_cleanup]:
        deletion.assert_not_called()


def test_incomplete_batch_return_removes_all_attempted_nodes(client, monkeypatch):
    seed(client, "source-node", "source", "agent-a")
    seed(client, "source-profile", "source", "", MemoryLayer.L0_BASIC_INFO)
    seed(client, "unrelated-node", "destination", "agent-b")
    original_upsert = client._vector_store.upsert_batch

    async def return_incomplete_ids(nodes):
        await original_upsert(nodes)
        return [nodes[0].node_id]

    monkeypatch.setattr(client._vector_store, "upsert_batch", return_incomplete_ids)
    result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is False
    assert "not all destination nodes" in result["error_message"]
    assert stored_ids(client, "destination") == {"unrelated-node"}
    assert stored_ids(client, "source") == {"source-node", "source-profile"}


def test_failed_clone_does_not_erase_concurrent_successful_clone(client, monkeypatch):
    seed(client, "failing-source", "source-a", "agent-a")
    seed(client, "successful-source", "source-b", "agent-a")
    original_upsert = client._vector_store.upsert_batch

    async def exercise():
        first_write = asyncio.Event()
        second_write = asyncio.Event()
        successful_ids = []

        async def interleave(nodes):
            if nodes[0].content == "Preserve failing-source":
                first_write.set()
                await asyncio.wait_for(second_write.wait(), timeout=5)
                await original_upsert(nodes)
                raise OSError("first clone failed after second clone wrote")
            await asyncio.wait_for(first_write.wait(), timeout=5)
            result = await original_upsert(nodes)
            successful_ids.extend(result)
            second_write.set()
            return result

        monkeypatch.setattr(client._vector_store, "upsert_batch", interleave)
        results = await asyncio.gather(
            client.async_clone_user("source-a", "destination", agent_id="agent-a"),
            client.async_clone_user("source-b", "destination", agent_id="agent-a"),
        )
        return results, successful_ids

    results, successful_ids = client._loop_thread.run(exercise())
    assert results[0]["success"] is False
    assert results[1]["success"] is True
    assert stored_ids(client, "destination") == set(successful_ids)
    assert stored_ids(client, "source-a") == {"failing-source"}
    assert stored_ids(client, "source-b") == {"successful-source"}


def test_partial_graph_import_removes_owned_nodes_only(client, monkeypatch):
    graph = attach_graph(client)
    source = seed(client, "source-node", "source", "agent-a")
    existing = seed(client, "unrelated-node", "destination", "agent-b")
    run = client._loop_thread.run
    run(graph.upsert_memory_node(existing))
    run(graph.ensure_vdbref("external-evidence", "l2_fact"))
    run(graph.add_derived_from(existing.node_id, "external-evidence"))
    topic_id = run(graph.add_topic_tag(existing.node_id, "shared-topic", existing.get_isolation_key()))
    clone_ids = []

    async def partial_graph_import(snapshot, *, dst_user_id, id_map, embed_service):
        id_map["graph-only-source"] = str(uuid.uuid4())
        for new_id in id_map.values():
            cloned = MemoryNode.from_dict(source.to_dict())
            cloned.node_id = new_id
            cloned.user_id = dst_user_id
            await graph.upsert_memory_node(cloned)
            await graph.add_topic_tag(new_id, "shared-topic", existing.get_isolation_key())
            await graph.add_derived_from(new_id, "external-evidence")
            clone_ids.append(new_id)
        # Owned evidence shadows must be removed, external references retained.
        await graph.ensure_vdbref(id_map[source.node_id], "l2_fact")
        await graph.add_derived_from(id_map["graph-only-source"], id_map[source.node_id])
        raise OSError("partial native graph import")

    monkeypatch.setattr(graph, "export_clone_snapshot", AsyncMock(return_value={"nodes": []}), raising=False)
    monkeypatch.setattr(graph, "import_clone_snapshot", partial_graph_import, raising=False)
    monkeypatch.setattr(client, "_clone_graph", AsyncMock(side_effect=OSError("fallback graph import failed")))
    unsafe_execute = Mock(side_effect=AssertionError("runtime graph operations must use the executor"))
    monkeypatch.setattr(graph, "_execute", unsafe_execute)

    result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is False
    assert result["error_message"] == "fallback graph import failed"
    assert len(clone_ids) == 2
    assert stored_ids(client, "destination") == {existing.node_id}
    assert all(run(graph.get_node(node_id)) is None for node_id in clone_ids)
    assert run(graph.get_node(existing.node_id)) is not None
    assert run(graph.get_evidence_vdbrefs(existing.node_id)) == [
        {"node_id": "external-evidence", "layer": "l2_fact"},
    ]
    assert run(graph._run("MATCH (v:VdbRef) RETURN v.node_id;")) == [["external-evidence"]]
    topics = run(graph.get_all_topics(existing.get_isolation_key()))
    assert [topic["topic_id"] for topic in topics] == [topic_id]
    unsafe_execute.assert_not_called()


@pytest.mark.parametrize("result", ["raise", "false"])
def test_rollback_continues_after_cleanup_failure(client, monkeypatch, result):
    seed(client, "source-one", "source", "agent-a")
    seed(client, "source-two", "source", "agent-a")
    seed(client, "unrelated-node", "destination", "agent-b")
    original_upsert = client._vector_store.upsert_batch
    original_delete = client._vector_store.delete
    owned = []

    async def fail_after_write(nodes):
        owned.extend(node.node_id for node in nodes)
        await original_upsert(nodes)
        raise OSError("original clone error")

    async def fail_first_delete(node_id):
        if node_id == owned[0]:
            if result == "raise":
                raise OSError("cleanup error")
            return False
        return await original_delete(node_id)

    aliases = AsyncMock(side_effect=[OSError("alias cleanup error"), 0])
    monkeypatch.setattr(client._vector_store, "upsert_batch", fail_after_write)
    monkeypatch.setattr(client._vector_store, "delete", fail_first_delete)
    monkeypatch.setattr(client._vector_store, "delete_retrieval_clauses", aliases)

    result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is False
    assert result["error_message"] == "original clone error"
    assert stored_ids(client, "destination") == {"unrelated-node", owned[0]}
    assert [call.args[0] for call in aliases.await_args_list] == owned


def test_conversion_failure_does_not_clean_allocated_but_unwritten_ids(client, monkeypatch):
    seed(client, "source-node", "source", "agent-a")
    seed(client, "unrelated-node", "destination", "agent-b")
    delete = AsyncMock()
    monkeypatch.setattr(client._vector_store, "delete", delete)
    monkeypatch.setattr(MemoryNode, "to_dict", Mock(side_effect=ValueError("invalid source record")))

    result = client.clone_user("source", "destination", agent_id="agent-a")

    assert result["success"] is False
    assert result["error_message"] == "invalid source record"
    assert stored_ids(client, "destination") == {"unrelated-node"}
    delete.assert_not_called()


@pytest.mark.parametrize("failure", [False, OSError("cleanup failed")])
def test_rollback_isolates_graph_and_evidence_cleanup_failures(failure):
    client = HyMemoryClient.__new__(HyMemoryClient)
    vector_delete = AsyncMock(side_effect=[failure, True])
    clause_delete = AsyncMock(side_effect=[failure, -1])
    graph_delete = AsyncMock(side_effect=[failure, True])
    evidence_delete = AsyncMock(side_effect=[failure, True])
    client._vector_store = SimpleNamespace(
        delete=vector_delete, delete_retrieval_clauses=clause_delete,
    )
    client._graph_store = SimpleNamespace(delete_node=graph_delete)
    client._cleanup_graph_evidence = evidence_delete

    asyncio.run(client._rollback_clone(["vector-one", "vector-two"], ["graph-one", "graph-two"]))

    for cleanup in (vector_delete, clause_delete):
        assert [call.args[0] for call in cleanup.await_args_list] == ["vector-one", "vector-two"]
    for cleanup in (graph_delete, evidence_delete):
        assert [call.args[0] for call in cleanup.await_args_list] == ["graph-one", "graph-two"]
