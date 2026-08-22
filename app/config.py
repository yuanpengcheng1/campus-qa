"""
全局配置模块。

所有可调整的参数都集中在这里,统一从环境变量(.env)读取,
并给出合理的默认值,方便用户不配置也能运行。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录(本文件上一级)
BASE_DIR = Path(__file__).resolve().parent.parent

# 加载 .env(若存在)
load_dotenv(BASE_DIR / ".env")


def _get_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    # ---------- 路径 ----------
    RAW_DIR = BASE_DIR / "data" / "raw"
    PROCESSED_DIR = BASE_DIR / "data" / "processed"
    VECTOR_DB_DIR = BASE_DIR / "vector_db"
    STATIC_DIR = BASE_DIR / "static"
    # BM25 稀疏检索索引持久化路径(知识库重建时同步重建)
    BM25_INDEX_PATH = BASE_DIR / "data" / "bm25_index.pkl"

    # ---------- DeepSeek 大模型 ----------
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    # ---------- 文本分块 ----------
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # ---------- 检索 ----------
    RETRIEVE_TOP_K: int = int(os.getenv("RETRIEVE_TOP_K", "5"))
    # 低于该阈值的检索结果视为"无相关资料",触发拒答兜底
    RETRIEVE_MIN_SCORE: float = float(os.getenv("RETRIEVE_MIN_SCORE", "0.15"))

    # ---------- 混合检索(BM25 + 向量 + RRF 融合) ----------
    # 总开关:false 时走原单路向量检索
    HYBRID_ENABLED: bool = _get_bool("HYBRID_ENABLED", True)
    # RRF 融合常数(k 越小,排名靠前的文档权重越大)
    RRF_K: int = int(os.getenv("RRF_K", "60"))
    # RRF 融合后送入重排的候选数
    RETRIEVE_CANDIDATES: int = int(os.getenv("RETRIEVE_CANDIDATES", "20"))

    # ---------- 本地重排序(gte-reranker) ----------
    # 开关:false 时跳过重排,按 RRF 顺序直取
    RERANK_ENABLED: bool = _get_bool("RERANK_ENABLED", True)
    # 模型名(未配置本地路径时的回退,需可访问 HuggingFace)
    RERANK_MODEL: str = os.getenv(
        "RERANK_MODEL", "Alibaba-NLP/gte-reranker-modernbert-base"
    )
    # 本地模型目录(用户下载后指定,优先于模型名);空则尝试按模型名加载
    RERANK_LOCAL_PATH: str = os.getenv("RERANK_LOCAL_PATH", "")

    # ---------- Chroma 集合 ----------
    CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "campus_knowledge")

    # ---------- 演示模式 ----------
    # 置为 true 时,首次运行会自动用内置演示数据构建知识库,
    # 使系统无需真实网站与真实 API Key 也能跑通全流程。
    DEMO_MODE: bool = _get_bool("DEMO_MODE", True)

    # ---------- 抓取上限 ----------
    # 每个栏目最多抓取的详情页数、整站最多抓取的文档总数
    SCRAPE_MAX_PER_SECTION: int = int(os.getenv("SCRAPE_MAX_PER_SECTION", "300"))
    SCRAPE_MAX_TOTAL: int = int(os.getenv("SCRAPE_MAX_TOTAL", "3000"))
    # 抓取并发线程数(对目标站点请保持适度,默认6)
    SCRAPE_WORKERS: int = int(os.getenv("SCRAPE_WORKERS", "6"))


    # ---------- 向量化后端 ----------
    # tfidf      : jieba+TF-IDF(离线零依赖)
    # bge-local  : 本地 BGE 语义向量(需 pip install -r requirements-embed.txt);
    #              auto/semantic 为 bge-local 的别名
    EMBED_BACKEND: str = os.getenv("EMBED_BACKEND", "auto")

    # ---------- 多轮对话 ----------
    HISTORY_MAX_TURNS: int = int(os.getenv("HISTORY_MAX_TURNS", "8"))
    HISTORY_MAX_CHARS: int = int(os.getenv("HISTORY_MAX_CHARS", "2000"))

    # ---------- 大模型生成上限 ----------
    # 回答的最大 token 数;列举型长回答(如全部专业)容易触顶被截断,必要时调大
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

    # Embedding 参考维度(实际以模型为准)
    EMBEDDING_DIM: int = 384

    @classmethod
    def ensure_dirs(cls) -> None:
        """确保所需的目录都存在。"""
        for d in (cls.RAW_DIR, cls.PROCESSED_DIR, cls.VECTOR_DB_DIR, cls.STATIC_DIR):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def llm_ready(cls) -> bool:
        """判断是否配置了真实可用的 DeepSeek API Key。"""
        return bool(cls.DEEPSEEK_API_KEY) and "你的key" not in cls.DEEPSEEK_API_KEY
