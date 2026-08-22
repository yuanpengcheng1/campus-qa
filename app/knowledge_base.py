"""
知识库模块:基于 ChromaDB 的向量数据库封装。

负责:
- 创建/加载向量集合(cosine 距离);
- 把文本块(chunk)连同向量、元信息写入集合;
- 查询与问题向量最相似的若干文本块;
- 提供统计信息。
"""
from __future__ import annotations

import logging
import time
from typing import Any

import chromadb

from .config import Config

logger = logging.getLogger(__name__)


class ChromaKnowledgeBase:
    def __init__(self, persist_dir=None, collection_name: str | None = None):
        self.persist_dir = str(persist_dir or Config.VECTOR_DB_DIR)
        self.collection_name = collection_name or Config.CHROMA_COLLECTION
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # 用余弦距离衡量语义相似度
        )

    # ---------- 写入 ----------
    def reset(self) -> None:
        """清空整个集合(重新构建知识库时使用)。"""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def record_embedder(self, name: str, dimension: int) -> None:
        """把向量化后端名称与维度写入集合元数据,供一致性校验。

        注意:hnsw:space 在集合创建时固定、不可再改,故此处只写嵌入器信息。
        """
        self._collection.modify(
            metadata={
                "embedder": name,
                "dimension": int(dimension),
            }
        )

    def embedder_info(self) -> dict:
        """读取集合元数据中记录的嵌入器信息。"""
        meta = self._collection.metadata or {}
        return {
            "embedder": meta.get("embedder"),
            "dimension": meta.get("dimension"),
        }

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
        batch_size: int = 128,
    ) -> int:
        """
        批量写入文本块。

        chunks:     [{"chunk_id","title","category","url","updated_at","content","chunk_index"}]
        embeddings: 与 chunks 一一对应的向量
        """
        total = len(chunks)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = chunks[start:end]
            self._collection.upsert(
                ids=[c["chunk_id"] for c in batch],
                embeddings=embeddings[start:end],
                documents=[c["content"] for c in batch],
                metadatas=[
                    {
                        "title": c["title"],
                        "category": c["category"],
                        "url": c["url"],
                        "updated_at": c.get("updated_at", ""),
                        "chunk_index": c.get("chunk_index", 0),
                    }
                    for c in batch
                ],
            )
        return total

    # ---------- 查询 ----------
    def query(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        返回与 query_embedding 最相似的文本块,按相似度降序。
        每项:{"chunk_id","text","title","category","url","updated_at","distance","score"}
        score = 1 - cosine_distance,越接近 1 越相关。
        """
        top_k = top_k or Config.RETRIEVE_TOP_K
        if self.count() == 0:
            return []
        res = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        items: list[dict[str, Any]] = []
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        ids = (res.get("ids") or [[]])[0]
        for doc, meta, dist, cid in zip(docs, metas, dists, ids):
            items.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "title": meta.get("title", ""),
                    "category": meta.get("category", ""),
                    "url": meta.get("url", ""),
                    "updated_at": meta.get("updated_at", ""),
                    "distance": float(dist),
                    "score": max(0.0, 1.0 - float(dist)),
                }
            )
        return items

    def get_by_ids(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """
        按 chunk_id 批量取文档(供混合检索补全稀疏路独有候选的信息)。
        返回 {chunk_id: {"text","title","category","url","updated_at"}}。
        """
        if not ids:
            return {}
        data = self._collection.get(
            ids=ids, include=["documents", "metadatas"]
        )
        result: dict[str, dict[str, Any]] = {}
        got_ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        for cid, doc, meta in zip(got_ids, docs, metas):
            result[cid] = {
                "text": doc,
                "title": meta.get("title", ""),
                "category": meta.get("category", ""),
                "url": meta.get("url", ""),
                "updated_at": meta.get("updated_at", ""),
            }
        return result

    # ---------- 统计 ----------
    def count(self) -> int:
        return self._collection.count()

    def categories(self) -> dict[str, int]:
        """返回各栏目的文档块数量。"""
        if self.count() == 0:
            return {}
        data = self._collection.get(include=["metadatas"])
        meta_list = data.get("metadatas") or []
        result: dict[str, int] = {}
        for m in meta_list:
            cat = m.get("category", "未分类")
            result[cat] = result.get(cat, 0) + 1
        return dict(sorted(result.items(), key=lambda kv: -kv[1]))


def timed(fn):
    """简易耗时装饰器,用于打印构建/查询耗时。"""

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        logger.info("%s 耗时 %.3fs", fn.__name__, time.perf_counter() - t0)
        return result

    return wrapper