# -*- coding: utf-8 -*-
"""
从已有抓取缓存重建知识库(避免重复抓取官网)。

用法:
    python scripts/build_from_cache.py            # 全部缓存数据(去重)
    python scripts/build_from_cache.py --limit 500  # 只取前 N 篇(快速试跑)
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bm25 import Bm25Index  # noqa: E402
from app.cleaning import prepare_document  # noqa: E402
from app.config import Config  # noqa: E402
from app.embedding import get_embedder  # noqa: E402
from app.knowledge_base import ChromaKnowledgeBase  # noqa: E402
from app.scraper import SitePage  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_cache_pages(limit: int | None = None) -> list[SitePage]:
    """读取 data/processed/pages_*.json 的抓取缓存,按 url 去重。"""
    pages: list[SitePage] = []
    for f in sorted(glob.glob(str(Config.PROCESSED_DIR / "pages_*.json"))):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            logger.warning("跳过文件 %s(%s)", f, e)
            continue
        items = d if isinstance(d, list) else d.get("pages", [])
        for it in items:
            pages.append(
                SitePage(
                    title=it.get("title", ""),
                    category=it.get("category", ""),
                    content=it.get("content", ""),
                    url=it.get("url", ""),
                    updated_at=it.get("updated_at", ""),
                )
            )

    # 按 url(缺失时按标题)去重
    seen: set[str] = set()
    unique: list[SitePage] = []
    for p in pages:
        key = p.url or f"title:{p.title}"
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
        if limit and len(unique) >= limit:
            break

    no_url = sum(1 for p in unique if not p.url)
    logger.info(
        "缓存去重后共 %s 篇(其中无 url 的 %s 篇,占比 %.1f%%)",
        len(unique), no_url, 100.0 * no_url / len(unique) if unique else 0,
    )
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description="从抓取缓存重建知识库")
    parser.add_argument("--limit", type=int, default=None, help="最多构建前 N 篇(默认全部)")
    args = parser.parse_args()

    embedder = get_embedder()
    kb = ChromaKnowledgeBase()
    pages = load_cache_pages(limit=args.limit)
    if not pages:
        print("缓存为空,请先抓取官网(python scripts/build_kb.py --real)")
        return 1

    chunks: list[dict] = []
    for p in pages:
        chunks.extend(prepare_document(p.to_dict()))

    contents = [c["content"] for c in chunks]
    embedder.fit(contents)
    embeddings = embedder.embed(contents)

    kb.reset()
    kb.record_embedder(embedder.name, embedder.dimension)
    kb.add_chunks(chunks, embeddings)

    bm25 = Bm25Index()
    bm25.build(chunks)
    bm25.save()

    print(f"[完成] {len(pages)} 篇文档 -> {len(chunks)} 个文本块,BM25 索引已重建")
    print(f"[栏目] {kb.categories()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
