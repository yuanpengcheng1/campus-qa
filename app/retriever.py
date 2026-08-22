"""
检索模块。

提供两种检索路径:
1. search() —— 原单路向量检索(保留,兼容旧调用);
2. search_hybrid() —— 混合检索:
   向量化问题 -> BM25 稀疏检索 + 向量稠密检索 双路并行
   -> RRF 融合 -> 本地 gte-reranker 重排 -> top-k
   -> 按相似度阈值区分「有相关资料 / 无相关资料」。
   同时返回 trace(检索过程明细,供前端可视化与论文素材)。
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import jieba

from .bm25 import Bm25Index
from .config import Config
from .fusion import reciprocal_rank_fusion
from .knowledge_base import ChromaKnowledgeBase
from .reranker import LocalReranker

logger = logging.getLogger(__name__)


def _extract_keywords(question: str, limit: int = 6) -> list[str]:
    """抽取问题中的有意义的实词关键词(去停用词、去单字)。"""
    stop = {
        "什么", "多少", "怎么", "如何", "为什么", "请问", "学校", "学院", "哪些",
        "有", "是", "吗", "了", "的", "在", "和", "与", "及", "等", "吗",
        "这个", "那个", "我校", "贵校", "时间", "时候", "年级",
        "广州新华", "广州", "新华", "大学",
    }
    words = [w for w in jieba.lcut(question) if w.strip() and w not in stop and len(w) >= 2]
    # 去除仅含数字的
    words = [w for w in words if not re.fullmatch(r"[\d.]+", w)]
    return list(dict.fromkeys(words))[:limit]


def _keyword_hit(keywords: list[str], title: str, text: str) -> int:
    """返回问题关键词在标题/正文中命中的个数。"""
    if not keywords:
        return 0
    haystack = f"{title}\n{text}"
    return sum(1 for k in keywords if k in haystack)


@dataclass
class RetrievedDoc:
    """一条检索结果。"""

    text: str
    title: str
    category: str
    url: str
    updated_at: str
    score: float
    query_keywords: list[str] = None  # noqa: N815
    # ---- 混合检索附加信息(单路检索时为默认值) ----
    score_sparse: float = 0.0
    score_dense: float = 0.0
    score_rrf: float = 0.0
    score_rerank: float | None = None
    rank_before: int | None = None
    rank_after: int | None = None

    @property
    def relevant(self) -> bool:
        """是否达到入库阈值(relevant)。

        语义检索下采用双保险:
        - 分数极高(>=0.72)直接判相关;
        - 否则要求分数达标 + 问题关键词在内容中有印证。
        """
        min_score = Config.RETRIEVE_MIN_SCORE
        if self.score >= max(min_score, 0.72):
            return True
        if self.score < min_score:
            return False
        # 需要关键词印证
        kws = self.query_keywords or []
        return _keyword_hit(kws, self.title, self.text) >= 1


def _empty_trace() -> dict:
    """单路检索/异常时的空 trace。"""
    return {"stages": [], "candidates": [], "rerank_mode": "disabled"}


class Retriever:
    def __init__(
        self,
        kb: ChromaKnowledgeBase,
        embedder,
        bm25: Bm25Index | None = None,
        reranker: LocalReranker | None = None,
    ):
        self.kb = kb
        self.embedder = embedder
        self.bm25 = bm25 if bm25 is not None else Bm25Index.load()
        self.reranker = reranker if reranker is not None else LocalReranker()

    # ---------- 统一入口 ----------
    def retrieve(self, question: str, top_k: int | None = None):
        """按配置选择单路或混合检索,统一返回 (docs, trace)。"""
        if Config.HYBRID_ENABLED:
            return self.search_hybrid(question, top_k=top_k)
        docs = self.search(question, top_k=top_k)
        return docs, _empty_trace()

    # ---------- 单路向量检索(保留) ----------
    def search(self, question: str, top_k: int | None = None) -> list[RetrievedDoc]:
        """检索与问题最相关的资料(原单路逻辑)。"""
        if not question.strip():
            return []
        kws = _extract_keywords(question)
        query_vector = self.embedder.embed_one(question)
        hits = self.kb.query(query_vector, top_k=top_k or Config.RETRIEVE_TOP_K)
        docs = [
            RetrievedDoc(
                text=h["text"],
                title=h["title"],
                category=h["category"],
                url=h["url"],
                updated_at=h["updated_at"],
                score=h["score"],
                query_keywords=kws,
                score_dense=h["score"],
            )
            for h in hits
        ]
        logger.info(
            "检索到 %s 条候选,其中相关 %s 条(关键词 %s)",
            len(docs), sum(d.relevant for d in docs), kws,
        )
        return docs

    # ---------- 混合检索 ----------
    def search_hybrid(
        self,
        question: str,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedDoc], dict]:
        """双路检索 + RRF 融合 + 本地重排。

        返回 (docs, trace):
        - docs:重排后的最终 top-k(混合检索失败时降级为 RRF 顺序直取);
        - trace:检索过程明细,含各阶段耗时与候选信息。
        """
        top_k = top_k or Config.RETRIEVE_TOP_K
        candidates_n = Config.RETRIEVE_CANDIDATES
        trace: dict = {"stages": [], "candidates": [], "rerank_mode": "disabled"}

        def _stage(name: str, t0: float, **extra) -> None:
            trace["stages"].append(
                {"name": name, "elapsed_ms": int((time.perf_counter() - t0) * 1000), **extra}
            )

        if not question.strip():
            return [], trace

        kws = _extract_keywords(question)

        # ① 向量化
        t0 = time.perf_counter()
        try:
            query_vector = self.embedder.embed_one(question)
        except Exception as e:  # noqa: BLE001
            logger.warning("向量化失败,退回空结果: %s", e)
            return [], trace
        _stage("vectorize", t0)

        # ② 双路并行检索
        t0 = time.perf_counter()
        dense_hits = self.kb.query(query_vector, top_k=candidates_n)
        _stage("vector", t0, hits=len(dense_hits))

        t0 = time.perf_counter()
        sparse_hits = self.bm25.search(question, top_n=candidates_n)
        _stage("bm25", t0, hits=len(sparse_hits))

        # ③ RRF 融合
        t0 = time.perf_counter()
        dense_ranked = [(h["chunk_id"], h["score"]) for h in dense_hits]
        sparse_ranked = [(doc_id, float(score)) for doc_id, score in sparse_hits]
        fused = reciprocal_rank_fusion(
            dense_ranked, sparse_ranked, k=Config.RRF_K, top_n=candidates_n
        )
        _stage("rrf_fusion", t0, candidates=len(fused))

        # 组装候选(稀疏路独有的文档从知识库补全信息)
        dense_map = {h["chunk_id"]: h for h in dense_hits}
        sparse_map = dict(sparse_ranked)
        missing = [doc_id for doc_id, _ in fused if doc_id not in dense_map]
        extra = self.kb.get_by_ids(missing) if missing else {}

        candidates: list[dict[str, Any]] = []
        for rank, (doc_id, rrf_score) in enumerate(fused, start=1):
            info = dense_map.get(doc_id) or extra.get(doc_id) or {}
            candidates.append(
                {
                    "doc_id": doc_id,
                    "text": info.get("text", ""),
                    "title": info.get("title", ""),
                    "category": info.get("category", ""),
                    "url": info.get("url", ""),
                    "updated_at": info.get("updated_at", ""),
                    "score_sparse": round(sparse_map.get(doc_id, 0.0), 4),
                    "score_dense": round(dense_map.get(doc_id, {}).get("score", 0.0), 4),
                    "score_rrf": round(rrf_score, 6),
                    "rank_before": rank,
                }
            )

        # ④ 本地重排
        rerank_mode = "disabled"
        if Config.RERANK_ENABLED and candidates:
            t0 = time.perf_counter()
            reranked, rerank_mode = self.reranker.rerank(question, candidates)
            _stage("rerank", t0, mode=rerank_mode)
        else:
            reranked = candidates
        trace["rerank_mode"] = rerank_mode

        for rank_after, c in enumerate(reranked, start=1):
            c["rank_after"] = rank_after

        # ⑤ 取 top-k 构造结果
        docs: list[RetrievedDoc] = []
        for c in reranked[:top_k]:
            final_score = (
                c.get("score_rerank")
                if c.get("score_rerank") is not None
                else c["score_dense"]
            )
            docs.append(
                RetrievedDoc(
                    text=c["text"],
                    title=c["title"],
                    category=c["category"],
                    url=c["url"],
                    updated_at=c["updated_at"],
                    score=final_score,
                    query_keywords=kws,
                    score_sparse=c["score_sparse"],
                    score_dense=c["score_dense"],
                    score_rrf=c["score_rrf"],
                    score_rerank=c.get("score_rerank"),
                    rank_before=c["rank_before"],
                    rank_after=c["rank_after"],
                )
            )

        trace["candidates"] = [
            {
                "doc_id": c["doc_id"],
                "title": (c["title"] or c["text"])[:40],
                "score_sparse": c["score_sparse"],
                "score_dense": c["score_dense"],
                "score_rrf": c["score_rrf"],
                "rank_before": c["rank_before"],
                "rank_after": c["rank_after"],
            }
            for c in reranked
        ]
        logger.info(
            "混合检索:双路候选 %s/%s -> RRF %s 条 -> 重排 %s(%s) -> 相关 %s 条",
            len(dense_hits), len(sparse_hits), len(fused), len(reranked),
            rerank_mode, sum(d.relevant for d in docs),
        )
        return docs, trace
