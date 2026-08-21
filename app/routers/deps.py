# -*- coding: utf-8 -*-
"""
Dependency container:应用级单例(向量化器 / 知识库 / RAG 服务 / 构建器)。
"""
from __future__ import annotations

from ..embedding import get_embedder
from ..kb_builder import KnowledgeBaseBuilder
from ..knowledge_base import ChromaKnowledgeBase
from ..llm import DeepSeekLLM
from ..rag import RagService
from ..retriever import Retriever

_embedder = None
_kb: ChromaKnowledgeBase | None = None
_rag: RagService | None = None
_builder: KnowledgeBaseBuilder | None = None


def embedder_instance():
    global _embedder
    if _embedder is None:
        _embedder = get_embedder()
    return _embedder


def kb_instance() -> ChromaKnowledgeBase:
    global _kb
    if _kb is None:
        _kb = ChromaKnowledgeBase()
    return _kb


def rag_instance() -> RagService:
    global _rag
    if _rag is None:
        kb = kb_instance()
        _rag = RagService(
            kb=kb,
            retriever=Retriever(kb=kb, embedder=embedder_instance()),
            llm=DeepSeekLLM(),
        )
    return _rag


def builder_instance() -> KnowledgeBaseBuilder:
    global _builder
    if _builder is None:
        _builder = KnowledgeBaseBuilder(kb=kb_instance(), embedder=embedder_instance())
    return _builder