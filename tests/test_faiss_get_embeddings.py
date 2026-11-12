# -*- coding: utf-8 -*-
"""FAISS 后端的 get_embeddings 必须能取回普通 upsert 写入的向量。

``_data`` 只保存 payload 与内部下标，向量本体在 FAISS index 里。去重和
episode 摘要依赖 get_embeddings，取不到向量会让这些能力静默失效。
"""

import asyncio

import pytest

pytest.importorskip("faiss")

from hy_memory.config import MemoryConfig  # noqa: E402
from hy_memory.data.vector_store_faiss import FaissVectorStore  # noqa: E402
from hy_memory.models.memory import MemoryLayer, MemoryNode  # noqa: E402


def _config(tmp_path):
    return MemoryConfig.from_dict({
        "vector_store": {
            "provider": "faiss",
            "collection_name": "get_embeddings_test",
            "persist_directory": str(tmp_path / "faiss"),
            "embedding_dims": 4,
        },
    })


def test_get_embeddings_reconstructs_upserted_and_updated_vectors(tmp_path):
    async def _run():
        store = FaissVectorStore(_config(tmp_path))
        await store.initialize()
        try:
            node = MemoryNode(
                user_id="u1",
                agent_id="a1",
                session_id="s1",
                source="default",
                layer=MemoryLayer.L1_RAW,
                content="hello",
                embedding=[1.0, 0.0, 0.0, 0.0],
            )
            await store.upsert(node)

            got = await store.get_embeddings([node.node_id])
            assert got[node.node_id] == pytest.approx([1.0, 0.0, 0.0, 0.0])

            assert await store.update_embedding(node.node_id, [0.0, 1.0, 0.0, 0.0])
            got = await store.get_embeddings([node.node_id])
            assert got[node.node_id] == pytest.approx([0.0, 1.0, 0.0, 0.0])

            assert await store.get_embeddings(["missing"]) == {}
        finally:
            await store.close()

    asyncio.run(_run())


@pytest.mark.parametrize("reopen", [False, True])
@pytest.mark.parametrize("legacy_cache", [False, True])
def test_embedding_replacement_after_payload_edit_uses_current_vector(
    tmp_path, reopen, legacy_cache,
):
    async def _run():
        config = _config(tmp_path)
        store = FaissVectorStore(config)
        await store.initialize()
        try:
            node = MemoryNode(
                user_id="u1", agent_id="a1", session_id="s1",
                layer=MemoryLayer.L2_FACT, content="original",
                embedding=[1.0, 0.0, 0.0, 0.0],
            )
            await store.upsert(node)
            assert await store.update_payload(node.node_id, {
                "content": "edited", "embedding": [0.0, 1.0, 0.0, 0.0],
            })
            if legacy_cache:
                # Older SDK versions persisted this redundant vector on edits.
                point_id = store._node_id_to_point_id(node.node_id)
                store._data[point_id]["embedding"] = [0.0, 1.0, 0.0, 0.0]
            replacement = [0.0, 0.0, 1.0, 0.0]
            assert await store.update_embedding(node.node_id, replacement)
            if reopen:
                await store.close()
                store = FaissVectorStore(config)
                await store.initialize()
            listed = await store.list_by_user(user_id="u1")
            assert listed[0].embedding == pytest.approx(replacement)
            got = await store.get_embeddings([node.node_id])
            assert got[node.node_id] == pytest.approx(replacement)
            from hy_memory.pipelines.reader_base import BaseReadPipeline

            similarities = await BaseReadPipeline._candidate_similarities(
                store, [node.node_id], replacement,
            )
            assert similarities[node.node_id] == pytest.approx(1.0)
        finally:
            await store.close()

    asyncio.run(_run())
