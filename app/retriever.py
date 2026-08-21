"""
语义检索模块。

流程:问题 -> 向量化 -> 在知识库中检索 top_k 个最相关文本块
-> 按相似度阈值区分「有相关资料 / 无相关资料」。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import jieba

from .config import Config
from .knowledge_base import ChromaKnowledgeBase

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


class Retriever:
    def __init__(self, kb: ChromaKnowledgeBase, embedder):
        self.kb = kb
        self.embedder = embedder

    def search(self, question: str, top_k: int | None = None) -> list[RetrievedDoc]:
        """检索与问题最相关的资料。"""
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
            )
            for h in hits
        ]
        logger.info(
            "检索到 %s 条候选,其中相关 %s 条(关键词 %s)",
            len(docs), sum(d.relevant for d in docs), kws,
        )
        return docs