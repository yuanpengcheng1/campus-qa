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
