# -*- coding: utf-8 -*-
from app.knowledge_base import ChromaKnowledgeBase


def test_record_and_read_embedder(tmp_path):
    kb = ChromaKnowledgeBase(persist_dir=str(tmp_path))
    kb.record_embedder("tfidf", 128)
    info = kb.embedder_info()
    assert info["embedder"] == "tfidf"
    assert info["dimension"] == 128


def test_embedder_info_default_none(tmp_path):
    kb = ChromaKnowledgeBase(persist_dir=str(tmp_path))
    info = kb.embedder_info()
    assert info["embedder"] is None