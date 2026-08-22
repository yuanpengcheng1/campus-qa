# -*- coding: utf-8 -*-
"""FastAPI 路由:智能问答、知识库管理、状态信息。"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from ..config import Config
from ..kb_builder import KnowledgeBaseBuilder, BuildReport
from ..knowledge_base import ChromaKnowledgeBase
from ..rag import RagService
from ..schemas import ChatRequest, ChatResponse, KBStats, RebuildResponse

import json
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["api"])


def get_kb() -> ChromaKnowledgeBase:
    from .deps import kb_instance

    return kb_instance()


def get_rag() -> RagService:
    from .deps import rag_instance

    return rag_instance()


def get_builder() -> KnowledgeBaseBuilder:
    from .deps import builder_instance

    return builder_instance()


@router.post("/chat", response_model=ChatResponse, summary="智能问答")
async def chat(req: ChatRequest, rag: RagService = Depends(get_rag)):
    """接收学生问题,返回 RAG 生成的回答与信息来源。"""
    result = await rag.answer(req.question, history=req.history)
    return ChatResponse(
        question=result.question,
        answer=result.answer,
        sources=[
            {
                "title": s["title"],
                "category": s["category"],
                "url": s["url"],
                "updated_at": s["updated_at"],
                "score": s["score"],
            }
            for s in result.sources
        ],
        has_relevant=result.has_relevant,
        mode=result.mode,
        elapsed_ms=result.elapsed_ms,
        trace=result.trace,
    )


@router.post("/kb/rebuild", response_model=RebuildResponse, summary="重建知识库")
async def rebuild_kb(builder: KnowledgeBaseBuilder = Depends(get_builder)):
    """重新采集官网/演示数据并重建知识库(耗时操作,防并发)。"""
    if _rebuild_lock.locked():
        raise HTTPException(status_code=409, detail="知识库正在构建中,请稍后再试")
    async with _rebuild_lock:
        report: BuildReport = await asyncio.to_thread(builder.build)
    return RebuildResponse(
        ok=report.mode != "error",
        mode=report.mode,
        docs=report.docs,
        chunks=report.chunks,
        categories=report.categories,
        elapsed_ms=report.elapsed_ms,
        message=report.message,
    )


@router.post("/chat/stream", summary="智能问答(流式 SSE)")
async def chat_stream(req: ChatRequest, rag: RagService = Depends(get_rag)):
    """接收学生问题,以 SSE 流式返回回答。"""
    async def event_gen():
        async for ev in rag.answer_stream(req.question, history=req.history):
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.get("/kb/stats", response_model=KBStats, summary="知识库统计")
async def kb_stats(
    kb: ChromaKnowledgeBase = Depends(get_kb),
    rag: RagService = Depends(get_rag),
):
    from .deps import embedder_instance as _emb_fn

    emb = _emb_fn()
    info = kb.embedder_info()
    # 嵌入器记录为空但库非空(老版本构建)也告警，因为不知道当时用的哪个
    recorded = info.get("embedder")
    mismatch = bool(recorded) and (
        recorded != emb.name or info.get("dimension") != emb.dimension
    )
    missing = recorded is None and kb.count() > 0  # 老库，无记录
    if mismatch:
        warning = (
            f"知识库由「{recorded}({info.get('dimension')} 维)」构建,"
            f"当前向量化器为「{emb.name}({emb.dimension} 维)」,请重建知识库。"
        )
    elif missing:
        warning = (
            f"当前知识库无嵌入器记录(疑似老版本构建),"
            f"当前向量化器为「{emb.name}({emb.dimension} 维)」,"
            "建议重建知识库以启用一致性校验。"
        )
    else:
        warning = ""
    return KBStats(
        ok=True,
        chunk_count=kb.count(),
        categories=kb.categories(),
        embedder=emb.name,
        dimension=emb.dimension,
        llm_ready=rag.llm.available,
        retrieve_top_k=Config.RETRIEVE_TOP_K,
        min_score=Config.RETRIEVE_MIN_SCORE,
        warning=warning,
        detail={"collection": kb.collection_name, "persist_dir": kb.persist_dir},
    )


_rebuild_lock = asyncio.Lock()


@router.get("/health", summary="健康检查")
async def health():
    from .deps import kb_instance, rag_instance, embedder_instance

    emb = embedder_instance()
    rag = rag_instance()
    kb = kb_instance()
    return {
        "status": "ok",
        "embedder": emb.name,
        "llm_ready": rag.llm.available,
        "chunk_count": kb.count(),
        "demo_mode": Config.DEMO_MODE,
    }