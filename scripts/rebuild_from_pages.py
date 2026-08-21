# -*- coding: utf-8 -*-
"""
从已落盘的 pages json 重建知识库(避免重复抓取官网)。
用法: python scripts/rebuild_from_pages.py [pages.json 路径]
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config
from app.embedding import get_embedder
from app.knowledge_base import ChromaKnowledgeBase
from app.cleaning import prepare_document

PROCESSED = Config.PROCESSED_DIR


def main() -> int:
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
    else:
        # 取最新的 pages_*.json
        jsons = sorted(PROCESSED.glob("pages_*.json"))
        if not jsons:
            print("[错误] 没有可用的 pages_*.json 落盘文件")
            return 1
        src = jsons[-1]

    pages = json.loads(src.read_text(encoding="utf-8"))
    print(f"[读取] {src.name}: {len(pages)} 篇文档")

    chunks = []
    for page in pages:
        chunks.extend(prepare_document(page))

    embedder = get_embedder()
    kb = ChromaKnowledgeBase()

    contents = [c["content"] for c in chunks]
    embedder.fit(contents)
    embeddings = embedder.embed(contents)

    kb.reset()
    kb.add_chunks(chunks, embeddings)

    # 触发 HNSW 索引物化落盘(ChromaDB 0.5 索引写盘是异步的,
    # 需在进程退出前触发一次查询/compact,否则 .bin 索引文件不会生成)
    if kb.count() > 0:
        try:
            kb.query([0.0] * embedder.dimension, top_k=1)
            import time
            time.sleep(1.0)
        except Exception as e:  # noqa: BLE001
            print(f"[警告] 触发索引持久化失败: {e}")

    print(f"[完成] {len(pages)} 篇文档 -> {len(chunks)} 个文本块")
    print(f"[栏目分布] {kb.categories()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
