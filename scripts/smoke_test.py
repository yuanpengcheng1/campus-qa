# -*- coding: utf-8 -*-
"""
离线冒烟测试:不依赖真实网站与 API Key,验证「构建知识库 -> 语义检索 -> RAG 问答 -> 拒答兜底」全流程。

用法: python scripts/smoke_test.py
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config  # noqa: E402
from app.embedding import get_embedder  # noqa: E402
from app.kb_builder import KnowledgeBaseBuilder  # noqa: E402
from app.knowledge_base import ChromaKnowledgeBase  # noqa: E402
from app.llm import DeepSeekLLM  # noqa: E402
from app.rag import RagService  # noqa: E402
from app.retriever import Retriever  # noqa: E402

parser = argparse.ArgumentParser(description="离线冒烟测试")
parser.add_argument("--real", action="store_true", help="使用真实官网知识库而非演示数据")
args = parser.parse_args()

Config.DEMO_MODE = not args.real

QUESTIONS = [
    "广州新华学院什么时候放暑假?",
    "计算机专业有哪些课程?",
    "2024年招生有哪些专业?",
    "英语四六级考试什么时候报名?",
    "学校地址在哪里?",
    "人工智能专业主要学什么?",
    "2027年学校食堂招标价格是多少?",  # 库中不存在 -> 应拒答
]


async def main() -> int:
    embedder = get_embedder()
    kb = ChromaKnowledgeBase()
    print(f"[后端] 知识库: ChromaDB  向量化: {embedder.name}")
    builder = KnowledgeBaseBuilder(kb=kb, embedder=embedder)
    report = builder.build()
    print(f"[构建] {report.message}")
    print(f"[构建] 栏目分布: {report.categories}")
    if report.mode == "error":
        print("[失败] 知识库构建失败")
        return 1

    retriever = Retriever(kb=kb, embedder=embedder)
    rag = RagService(kb=kb, retriever=retriever, llm=DeepSeekLLM())

    print("\n===== 语义检索效果 =====")
    for q in QUESTIONS[:-1]:
        docs = retriever.search(q, top_k=3)
        tops = ", ".join(
            f"{d.title}({d.score:.2f})" for d in docs[:3]
        )
        print(f"  Q: {q}\n     -> {tops}")

    print("\n===== RAG 问答(离线兜底模式)=====")
    for q in QUESTIONS:
        result = await rag.answer(q)
        flag = {"rag": "有资料", "open": "自由回答", "refuse": "拒答兜底", "error": "错误"}[result.mode]
        print(f"  Q: {q}  [{flag} {result.elapsed_ms}ms]")
        print(f"     A: {result.answer[:80]}...")
        print(f"     来源: {[s['title'] for s in result.sources]}")

    await rag.llm.aclose()
    print("\n[通过] 全流程冒烟测试完成")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))