"""
RAG(检索增强生成)主流程。

answer(question):
    1. 向量化问题;
    2. 知识库语义检索;
    3. 若检索结果低于阈值 -> 拒答兜底(不调用大模型,直接提示官方渠道);
    4. 否则将问题 + 相关资料交给 DeepSeek 生成回答;
    5. 附带来源信息返回。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .config import Config
from .knowledge_base import ChromaKnowledgeBase
from .llm import DeepSeekLLM
from .retriever import Retriever, RetrievedDoc

logger = logging.getLogger(__name__)

REFUSE_ANSWER_TEMPLATE = (
    "抱歉,我目前在学校资料库中没有找到与「{question}」直接相关的信息。"
    "可能是该信息尚未在学校官网公布。建议你:① 关注学校官网及教务系统的最新通知;"
    "② 咨询辅导员或学院教务办公室;③ 通过学校官方咨询渠道(如招生办、教务处热线)核实。"
)


@dataclass
class AnswerResult:
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    has_relevant: bool = False
    mode: str = "refuse"  # rag | refuse | error
    elapsed_ms: int = 0
    # 检索过程明细(混合检索):各阶段耗时 / 候选 / 重排模式
    trace: dict = field(default_factory=dict)


class RagService:
    def __init__(
        self,
        kb: ChromaKnowledgeBase,
        retriever: Retriever,
        llm: DeepSeekLLM,
    ):
        self.kb = kb
        self.retriever = retriever
        self.llm = llm

    def _build_sources(self, docs: list[RetrievedDoc]) -> list[dict]:
        return [
            {
                "title": d.title,
                "category": d.category,
                "url": d.url,
                "updated_at": d.updated_at,
                "score": round(d.score, 4),
            }
            for d in docs
        ]

    def _prepare(self, question: str) -> tuple[list[RetrievedDoc], list[RetrievedDoc], dict]:
        """检索 + 相关性判定,供流式/非流式共用。返回 (docs, relevant, trace)。"""
        docs, trace = self.retriever.retrieve(question)
        relevant = [d for d in docs if d.relevant]
        return docs, relevant, trace

    async def answer(self, question: str, history: list[dict] | None = None) -> AnswerResult:
        t0 = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return AnswerResult(
                question=question,
                answer="请输入要查询的问题。",
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

        try:
            docs, relevant, trace = self._prepare(question)

            if not relevant:
                # —— 知识库未命中:调用大模型用自身知识/常识自由回答 ——
                try:
                    answer = await self.llm.generate_open(question, history=history)
                    mode = "open"
                except Exception as oe:  # noqa: BLE001
                    logger.warning("大模型自由回答失败(%s),退回通用提示", oe)
                    answer = REFUSE_ANSWER_TEMPLATE.format(question=question[:50])
                    mode = "refuse"
                result = AnswerResult(
                    question=question,
                    answer=answer,
                    sources=self._build_sources(docs),
                    has_relevant=False,
                    mode=mode,
                    trace=trace,
                )
            else:
                answer = await self.llm.generate(
                    question=question,
                    contexts=[d.__dict__ for d in relevant],
                    history=history,
                )
                result = AnswerResult(
                    question=question,
                    answer=answer,
                    sources=self._build_sources(relevant),
                    has_relevant=True,
                    mode="rag",
                    trace=trace,
                )
        except Exception as e:  # noqa: BLE001
            logger.exception("问答流程异常")
            result = AnswerResult(
                question=question,
                answer=(
                    "系统暂时开小差了(调用大模型失败)。请稍后重试,"
                    f"或检查 DeepSeek API Key 配置。错误信息: {e}"
                ),
                sources=self._build_sources([]),
                has_relevant=False,
                mode="error",
            )

        result.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return result

    async def answer_stream(
        self, question: str, history: list[dict] | None = None
    ):
        """流式问答:逐段产出事件 dict(delta / done / error)。"""
        t0 = time.perf_counter()
        question = (question or "").strip()
        if not question:
            yield {
                "done": True,
                "mode": "refuse",
                "sources": [],
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "text": "请输入要查询的问题。",
            }
            return
        try:
            _, relevant, trace = self._prepare(question)
            contexts = [d.__dict__ for d in relevant]
            if not relevant:
                async for delta in self.llm.generate_stream(question, None, history=history):
                    if delta:
                        yield {"delta": delta}
                yield {
                    "done": True,
                    "mode": "open",
                    "sources": self._build_sources([]),
                    "trace": trace,
                }
            else:
                async for delta in self.llm.generate_stream(question, contexts, history=history):
                    if delta:
                        yield {"delta": delta}
                yield {
                    "done": True,
                    "mode": "rag",
                    "sources": self._build_sources(relevant),
                    "trace": trace,
                }
        except Exception as e:  # noqa: BLE001
            logger.exception("流式问答流程异常")
            yield {"error": f"系统开小差了:{e}"}