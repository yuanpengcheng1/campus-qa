"""
BM25 稀疏检索器。

与向量检索(稠密)互补的「关键词」检索路:
- 精确匹配专有名词、编号、简称等语义向量容易"平均化"掉的信息;
- 用 jieba 分词(与向量化模块同一套),零新增依赖。

实现:标准 BM25 公式(k1=1.5, b=0.75),构建时从知识库全部 chunk 建立
倒排索引并 pickle 持久化,知识库重建时同步重建。

doc_id 与 Chroma 集合中的 chunk_id 一一对应,便于与向量检索结果做 RRF 融合。
"""
from __future__ import annotations

import logging
import math
import pickle
from pathlib import Path

import jieba

from .config import Config

logger = logging.getLogger(__name__)

K1 = 1.5
B = 0.75


def _tokenize(text: str) -> list[str]:
    """jieba 分词,过滤空白与单字符噪声。"""
    return [w for w in jieba.lcut(text or "") if w.strip() and len(w) >= 1]


class Bm25Index:
    """
    基于文档频率的 BM25 索引。

    build(chunks): 用知识库 chunks 构建索引
    search(query, top_n): 返回 [(doc_id, score)] 按分数降序
    save/load: 持久化与加载
    """

    def __init__(self) -> None:
        self._doc_count = 0
        self._avgdl = 0.0
        # 词 -> 包含该词的文档数
        self._doc_freq: dict[str, int] = {}
        # doc_id -> 文档长度(词数)
        self._doc_len: dict[str, int] = {}
        # doc_id -> {词: 词频}
        self._term_freq: dict[str, dict[str, int]] = {}

    # ---------- 属性 ----------
    @property
    def empty(self) -> bool:
        return self._doc_count == 0

    @property
    def doc_count(self) -> int:
        return self._doc_count

    def doc_ids(self) -> list[str]:
        return list(self._doc_len.keys())

    # ---------- 构建 ----------
    def build(self, chunks: list[dict]) -> None:
        """用知识库 chunks(每项至少含 chunk_id / content)构建索引。"""
        docs: list[tuple[str, list[str]]] = []
        for c in chunks:
            doc_id = c.get("chunk_id") or c.get("id")
            if not doc_id:
                continue
            tokens = _tokenize(c.get("content", ""))
            docs.append((str(doc_id), tokens))

        self._doc_count = len(docs)
        if self._doc_count == 0:
            self._avgdl = 0.0
            self._doc_freq = {}
            self._doc_len = {}
            self._term_freq = {}
            logger.warning("BM25 索引构建:没有可索引的文档")
            return

        self._doc_len = {}
        self._term_freq = {}
        df: dict[str, int] = {}
        total_len = 0
        for doc_id, tokens in docs:
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self._term_freq[doc_id] = tf
            self._doc_len[doc_id] = len(tokens)
            total_len += len(tokens)
            for t in tf:
                df[t] = df.get(t, 0) + 1

        self._doc_freq = df
        self._avgdl = total_len / self._doc_count if self._doc_count else 0.0
        logger.info(
            "BM25 索引构建完成:%s 篇文档,%s 个词项,平均长度 %.1f",
            self._doc_count, len(df), self._avgdl,
        )

    # ---------- 查询 ----------
    def search(self, query: str, top_n: int = 20) -> list[tuple[str, float]]:
        """返回与 query 最相关的 (doc_id, score),按分数降序。"""
        if self.empty:
            return []
        query_terms = _tokenize(query)
        if not query_terms:
            return []

        n = self._doc_count
        scores: dict[str, float] = {}
        for term in query_terms:
            df = self._doc_freq.get(term)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            # 遍历包含该词的文档,累加 BM25 贡献
            for doc_id, tf in self._term_freq.items():
                if term not in tf:
                    continue
                freq = tf[term]
                dl = self._doc_len[doc_id]
                denom = freq + K1 * (1 - B + B * dl / self._avgdl) if self._avgdl else freq
                score = idf * (freq * (K1 + 1)) / denom
                scores[doc_id] = scores.get(doc_id, 0.0) + score

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_n]

    # ---------- 持久化 ----------
    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or Config.BM25_INDEX_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)
        logger.info("BM25 索引已保存到 %s", path)
        return path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Bm25Index":
        path = Path(path or Config.BM25_INDEX_PATH)
        if not path.exists():
            return cls()
        try:
            with path.open("rb") as f:
                idx = pickle.load(f)
            if not isinstance(idx, cls):
                raise TypeError("索引文件类型不匹配")
            logger.info("已加载 BM25 索引(%s 篇文档)", idx.doc_count)
            return idx
        except Exception as e:  # noqa: BLE001
            logger.warning("BM25 索引加载失败(%s),按空索引处理", e)
            return cls()
