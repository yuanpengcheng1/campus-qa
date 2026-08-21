# -*- coding: utf-8 -*-
"""
真实知识库检索质量测试 + 拒答兜底验证。
用法: python scripts/test_retrieval.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config
from app.embedding import get_embedder
from app.knowledge_base import ChromaKnowledgeBase
from app.retriever import Retriever

Config.DEMO_MODE = False

# 测试问题: 应该能检索到相关资料的问题
HIT_QUESTIONS = [
    ("广州新华学院2026年招生计划", "招生信息"),
    ("计算机科学与技术专业介绍", "院系专业"),
    ("学校地址在哪里", "学校概况"),
    ("2026年招生章程", "招生信息"),
    ("三下乡社会实践活动", "校园新闻"),
    ("通知公告有哪些", "通知公告"),
]

# 测试问题: 知识库中不存在的信息,应触发拒答
MISS_QUESTIONS = [
    "2027年学校食堂招标价格是多少",
    "学校食堂菜单是什么",
    "校长的手机号是多少",
]

embedder = get_embedder()
kb = ChromaKnowledgeBase()
print(f"知识库: {kb.count()} 个文本块  向量化: {embedder.name}")
retriever = Retriever(kb=kb, embedder=embedder)

print("\n===== 命中测试(应检索到相关资料) =====")
for q, expected_cat in HIT_QUESTIONS:
    docs = retriever.search(q, top_k=3)
    scores = [f"{d.title[:25]}({d.score:.3f})" for d in docs[:3]]
    top_score = docs[0].score if docs else 0
    relevant = sum(1 for d in docs if d.relevant)
    print(f"  Q: {q}")
    print(f"     top_score={top_score:.3f}  relevant={relevant}/3  scores={scores}")
    print()

print("===== 拒答测试(知识库无此信息,应低于阈值) =====")
for q in MISS_QUESTIONS:
    docs = retriever.search(q, top_k=3)
    scores = [f"{d.title[:25]}({d.score:.3f})" for d in docs[:3]]
    top_score = docs[0].score if docs else 0
    relevant = sum(1 for d in docs if d.relevant)
    print(f"  Q: {q}")
    print(f"     top_score={top_score:.3f}  relevant={relevant}/3  threshold={Config.RETRIEVE_MIN_SCORE}")
    print(f"     scores={scores}")
    print()

print(f"当前阈值: RETRIEVE_MIN_SCORE={Config.RETRIEVE_MIN_SCORE}  RETRIEVE_TOP_K={Config.RETRIEVE_TOP_K}")
