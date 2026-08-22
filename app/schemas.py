"""
接口的数据模型(Pydantic)。
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="学生提问")
    history: list[dict[str, str]] = Field(
        default_factory=list, description="最近对话历史(role/content)"
    )


class SourceItem(BaseModel):
    title: str = ""
    category: str = ""
    url: str = ""
    updated_at: str = ""
    score: float = 0.0


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem] = []
    has_relevant: bool
    mode: str  # rag | open | refuse | error
    elapsed_ms: int
    trace: dict[str, Any] = {}  # 检索过程明细(混合检索)


class RebuildResponse(BaseModel):
    ok: bool
    mode: str  # real | demo | error
    docs: int = 0
    chunks: int = 0
    categories: dict[str, int] = {}
    elapsed_ms: int = 0
    message: str = ""


class KBStats(BaseModel):
    ok: bool
    chunk_count: int = 0
    categories: dict[str, int] = {}
    embedder: str = ""
    dimension: int = 0
    llm_ready: bool = False
    retrieve_top_k: int = 5
    min_score: float = 0.15
    warning: str = ""  # 嵌入器与知识库不一致时的提示文案
    detail: dict[str, Any] = {}