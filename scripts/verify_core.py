# -*- coding: utf-8 -*-
"""关键功能验证(不经 pytest fixture, 规避 chromadb 文件锁/内存问题)。
用法: python scripts/verify_core.py
"""
import sys, os, asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("EMBED_BACKEND", "bge-local")

PASS = 0
FAIL = 0


def chk(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}")


print("=== 1. 文本清洗/分块(纯逻辑) ===")
from app.cleaning import clean_text, split_text
chk("clean 去重", clean_text("a\na\na").count("a") == 1)
chk("split 分块", len(split_text("段。" * 40, chunk_size=50, chunk_overlap=0)) >= 2)

print("\n=== 2. 历史裁剪(纯逻辑) ===")
from app.llm import trim_history
h = [{"role": "user", "content": f"q{i}"} for i in range(12)]
out = trim_history(h, max_turns=8)
chk("trim 保留最近8条", len(out) == 8)
chk("trim 保留最近", out[-1]["content"] == "q11")

print("\n=== 3. 向量化器(单例, 不重复加载) ===")
from app.embedding import get_embedder
e1 = get_embedder()
e2 = get_embedder()
chk("嵌入器单例", e1 is e2)
chk("嵌入器名称 bge-local", e1.name == "bge-local")

print("\n=== 4. 知识库 + 语义检索 ===")
from app.knowledge_base import ChromaKnowledgeBase
from app.retriever import Retriever
kb = ChromaKnowledgeBase()
cnt = kb.count()
print(f"  文本块数: {cnt}")
chk("知识库非空", cnt > 0)
ret = Retriever(kb, e1)
docs = ret.search("2026年招生有哪些专业", top_k=3)
chk("检索返回结果", len(docs) >= 1)
chk("检索标题匹配", any("招生" in d.title or "计划" in d.title for d in docs))

print("\n=== 5. RAG 兜底(无 Key, 走本地不联网) ===")
from app.llm import DeepSeekLLM
llm_nokey = DeepSeekLLM(api_key="")
chk("无Key available=False", llm_nokey.available is False)
# 直接测本地兜底生成, 不经网络
import asyncio
fb = asyncio.run(llm_nokey.generate("测试问题", contexts=[{"title": "样例", "text": "内容"}]))
chk("无Key本地兜底返回字符串", isinstance(fb, str) and len(fb) > 0)

print(f"\n=== 结果: {PASS} 通过, {FAIL} 失败 ===")
sys.exit(1 if FAIL else 0)
