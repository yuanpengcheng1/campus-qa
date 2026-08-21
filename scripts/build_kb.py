# -*- coding: utf-8 -*-
"""
命令行构建知识库。

用法:
    python scripts/build_kb.py            # 按配置构建(默认演示数据)
    python scripts/build_kb.py --real     # 抓取真实官网
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config  # noqa: E402
from app.embedding import get_embedder  # noqa: E402
from app.kb_builder import KnowledgeBaseBuilder  # noqa: E402
from app.knowledge_base import ChromaKnowledgeBase  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> int:
    parser = argparse.ArgumentParser(description="构建校园问答知识库")
    parser.add_argument("--real", action="store_true", help="抓取真实官网而非演示数据")
    args = parser.parse_args()

    if args.real:
        Config.DEMO_MODE = False  # noqa: SLF001

    embedder = get_embedder()
    kb = ChromaKnowledgeBase()
    print(f"知识库后端: ChromaDB  向量化: {embedder.name}")
    report = KnowledgeBaseBuilder(kb=kb, embedder=embedder).build()

    print(f"\n结果: {report.message}")
    print(f"文档数: {report.docs}  文本块: {report.chunks}")
    print(f"栏目分布: {report.categories}")
    print(f"原始页面已保存: {report.saved_pages}")
    return 0 if report.mode != "error" else 1


if __name__ == "__main__":
    sys.exit(main())