# -*- coding: utf-8 -*-
import asyncio

from app.llm import DeepSeekLLM
from app.rag import RagService
from app.retriever import Retriever


def _answer(rag, q, history=None):
    return asyncio.run(rag.answer(q, history=history))


def test_answer_no_key_never_crashes(kb_setup):
    kb, emb, _ = kb_setup
    rag = RagService(kb, Retriever(kb, emb), DeepSeekLLM(api_key=""))
    res = _answer(rag, "广州新华学院是什么时候放暑假的？")
    assert isinstance(res.answer, str)
    assert res.mode in {"rag", "open", "refuse"}


def test_answer_with_history_ok(kb_setup):
    kb, emb, _ = kb_setup
    rag = RagService(kb, Retriever(kb, emb), DeepSeekLLM(api_key=""))
    hist = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好呀"}]
    res = _answer(rag, "再说一遍", history=hist)
    assert isinstance(res.answer, str)


def test_answer_returns_trace(kb_setup):
    """混合检索路径应返回 trace(阶段耗时 + 候选 + 重排模式)。"""
    kb, emb, _ = kb_setup
    rag = RagService(kb, Retriever(kb, emb), DeepSeekLLM(api_key=""))
    res = _answer(rag, "广州新华学院是什么时候放暑假的？")
    assert isinstance(res.trace, dict)
    assert "stages" in res.trace
    names = [s["name"] for s in res.trace["stages"]]
    # 双路检索 + 融合必然出现;重排在测试环境被禁用
    assert "bm25" in names and "vector" in names and "rrf_fusion" in names
    assert res.trace["rerank_mode"] in {
        "local", "skipped_no_model", "skipped_error", "disabled",
    }
