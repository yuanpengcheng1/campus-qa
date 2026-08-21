"""
向量化(Embedding)模块。

采用可插拔设计,支持两种后端:
1. TF-IDF(jieba 分词 + TfidfVectorizer)
   —— 默认后端。零额外依赖、离线可用、结果稳定,
      用「词频-逆文档频率」把文本变成向量,适合入门与演示。
2. sentence-transformers(可选)
   —— 真正的中文语义向量模型(BAAI/bge-small-zh-v1.5),
      能理解同义词与语义相近的提问,检索质量更高。
      使用前需: pip install -r requirements-embed.txt

通过环境变量 EMBED_BACKEND=tfidf|sentence-transformers|auto 选择。
"""
from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path

import numpy as np

from .config import Config

logger = logging.getLogger(__name__)

# 进程级向量化器单例缓存(避免每次调用重新加载大模型,导致内存爆炸)
_embedder_singleton: "BaseEmbedder | None" = None


def _tokenize(text: str) -> list[str]:
    """jieba 中文分词,供 TfidfVectorizer 使用(模块级以便 pickle)。"""
    import jieba
    return [w for w in jieba.lcut(text) if w.strip()]


class BaseEmbedder:
    """向量化后端统一接口。"""

    name: str = "base"
    dimension: int = 0

    def fit(self, texts: list[str]) -> None:
        """在语料上拟合(部分算法需要,如 TF-IDF)。"""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """把一批文本编码成向量列表。"""
        raise NotImplementedError

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class TfidfChineseEmbedder(BaseEmbedder):
    """jieba 分词 + TF-IDF 向量化。"""

    name = "tfidf"

    def __init__(self) -> None:
        self._vectorizer = None
        self._load_if_exists()

    def _make_vectorizer(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        import jieba

        return TfidfVectorizer(
            tokenizer=_tokenize,
            lowercase=False,
            ngram_range=(1, 1),
            max_features=20000,
            sublinear_tf=True,
        )

    @property
    def _pickle_path(self) -> Path:
        p = Config.VECTOR_DB_DIR / "tfidf_vectorizer.pkl"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _load_if_exists(self) -> None:
        if self._pickle_path.exists():
            with self._pickle_path.open("rb") as f:
                self._vectorizer = pickle.load(f)
            self.dimension = len(self._vectorizer.get_feature_names_out())
            logger.info("已加载 TF-IDF 向量化器(词表 %s 维)", self.dimension)

    def fit(self, texts: list[str]) -> None:
        if self._vectorizer is None:
            self._vectorizer = self._make_vectorizer()
        self._vectorizer.fit(texts)
        self.dimension = len(self._vectorizer.get_feature_names_out())
        with self._pickle_path.open("wb") as f:
            pickle.dump(self._vectorizer, f)
        logger.info("TF-IDF 向量化器拟合完成(词表 %s 维)", self.dimension)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._vectorizer is None:
            raise RuntimeError("向量化器尚未拟合,请先构建知识库(触发 fit)")
        matrix = self._vectorizer.transform(texts)
        return matrix.toarray().astype(np.float32).tolist()


class SemanticEmbedder(BaseEmbedder):
    """基于本地 BGE 语义模型的向量化(用 transformers 直接加载,避免版本兼容问题)。

    使用 bge-small-zh 的 [CLS] 向量 + 余弦归一化,并在检索侧 query 前加前缀,
    效果与 sentence-transformers 一致。
    """

    name = "bge-local"

    DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
    QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_name: str | None = None) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "未安装 transformers/torch,请先: pip install -r requirements-embed.txt"
            ) from e
        # 优先使用本地路径,其次用环境变量,最后用默认模型名
        model_path = model_name or os.getenv("LOCAL_MODEL_PATH") or self.DEFAULT_MODEL
        logger.info("正在加载语义模型 %s ...", model_path)
        self._tok = AutoTokenizer.from_pretrained(model_path)
        self._model = AutoModel.from_pretrained(model_path)
        self._model.eval()
        self._device = next(self._model.parameters()).device
        self.dimension = self._model.config.hidden_size
        logger.info("语义模型加载完成(%s 维, device=%s)", self.dimension, self._device)

    def _mean_pool(
        self, model_output, attention_mask
    ) -> tuple["np.ndarray"]:
        import torch
        token_embeddings = model_output[0]  # (bs, seq, dim)
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        vec = torch.sum(token_embeddings * input_mask_expanded, dim=1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return torch.nn.functional.normalize(vec, p=2, dim=1)

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        import torch
        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self._tok(
                batch, max_length=512, truncation=True, padding=True, return_tensors="pt"
            ).to(self._device)
            with torch.no_grad():
                model_out = self._model(**encoded)
            vecs = self._mean_pool(model_out, encoded["attention_mask"])
            all_vecs.extend(vecs.cpu().numpy().astype(np.float32).tolist())
        return all_vecs

    def embed_one(self, text: str) -> list[float]:
        # 检索侧 query 需要加前缀,效果更好
        return self.embed([f"{self.QUERY_PREFIX}{text}"])[0]


def get_embedder() -> BaseEmbedder:
    """根据配置返回向量化器(进程级单例,避免重复加载大模型)。"""
    global _embedder_singleton
    if _embedder_singleton is not None:
        return _embedder_singleton

    backend = (getattr(Config, "EMBED_BACKEND", "auto") or "auto").lower().strip()

    if backend in {"", "auto", "bge-local", "semantic"}:
        try:
            model_name = os.getenv("LOCAL_MODEL_PATH")
            _embedder_singleton = SemanticEmbedder(model_name=model_name)
            logger.info("使用语义向量化(bge-local)")
            return _embedder_singleton
        except (RuntimeError, ImportError):
            pass
        _embedder_singleton = TfidfChineseEmbedder()
        return _embedder_singleton

    if backend == "tfidf":
        _embedder_singleton = TfidfChineseEmbedder()
        return _embedder_singleton
    raise ValueError(f"未知 EMBED_BACKEND: {backend}")