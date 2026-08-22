# -*- coding: utf-8 -*-
"""
共享 fixtures。

所有测试强制用 TF-IDF（零模型加载，秒级构建，不会爆内存）。
"""
import pytest
from app.config import Config
from app.kb_builder import KnowledgeBaseBuilder
from app.knowledge_base import ChromaKnowledgeBase
from app.embedding import TfidfChineseEmbedder


@pytest.fixture(scope="session")
def _session_monkeypatch():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="session")
def kb_setup(tmp_path_factory, _session_monkeypatch):
    tmp = tmp_path_factory.mktemp("vector_db")
    _session_monkeypatch.setattr(Config, "VECTOR_DB_DIR", tmp)
    _session_monkeypatch.setattr(Config, "DEMO_MODE", True)
    _session_monkeypatch.setattr(Config, "EMBED_BACKEND", "tfidf")
    # 混合检索相关:BM25 索引隔离到临时目录,测试环境禁用本地重排(无模型)
    _session_monkeypatch.setattr(Config, "BM25_INDEX_PATH", tmp / "bm25_index.pkl")
    _session_monkeypatch.setattr(Config, "RERANK_ENABLED", False)
    kb = ChromaKnowledgeBase(persist_dir=str(tmp))
    emb = TfidfChineseEmbedder()
    report = KnowledgeBaseBuilder(kb, emb).build()
    assert report.mode == "demo"
    return kb, emb, report


@pytest.fixture()
def client(kb_setup):
    kb, emb, _ = kb_setup
    import app.routers.deps as deps
    deps._embedder = emb
    deps._kb = kb
    deps._rag = None
    deps._builder = None
    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        yield c
    deps._embedder = None
    deps._kb = None
    deps._rag = None
    deps._builder = None
