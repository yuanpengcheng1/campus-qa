"""
知识库构建管线。

build():
    采集(真实官网 / 演示数据) -> 清洗分块 -> 向量化 -> 写入 ChromaDB。

构建结果同时落盘一份到 data/processed/,便于复查与论文截图。
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .cleaning import prepare_document
from .config import BASE_DIR, Config
from .embedding import BaseEmbedder
from .knowledge_base import ChromaKnowledgeBase
from .scraper import DemoData, Scraper, SitePage

logger = logging.getLogger(__name__)

SITE_SECTIONS_PATH = BASE_DIR / "data" / "site_sections.json"


@dataclass
class BuildReport:
    mode: str = "demo"  # real | demo | error
    docs: int = 0
    chunks: int = 0
    categories: dict[str, int] = field(default_factory=dict)
    elapsed_ms: int = 0
    message: str = ""
    saved_pages: str = ""


class KnowledgeBaseBuilder:
    def __init__(self, kb: ChromaKnowledgeBase, embedder: BaseEmbedder):
        self.kb = kb
        self.embedder = embedder

    # ---------- 采集 ----------
    def _collect_pages(self) -> tuple[list[SitePage], str]:
        """优先采集真实官网;失败或为空时回退演示数据。"""
        if not Config.DEMO_MODE and SITE_SECTIONS_PATH.exists():
            try:
                cfg = json.loads(SITE_SECTIONS_PATH.read_text(encoding="utf-8"))
                scraper = Scraper(
                    base_url=cfg["base_url"],
                    max_per_section=Config.SCRAPE_MAX_PER_SECTION,
                    max_total=Config.SCRAPE_MAX_TOTAL,
                    workers=Config.SCRAPE_WORKERS,
                )
                pages = scraper.scrape_sections(cfg["sections"], progress=logger.info)
                if pages:
                    return pages, "real"
                logger.warning("真实网站未采到内容,回退演示数据")
            except Exception as e:  # noqa: BLE001
                logger.warning("真实网站采集失败(%s),回退演示数据", e)
        return DemoData.load(), "demo"

    def _save_pages(self, pages: list[SitePage]) -> str:
        Config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        path = (
            Config.PROCESSED_DIR
            / f"pages_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        path.write_text(
            json.dumps([p.to_dict() for p in pages], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return str(path)

    # ---------- 构建 ----------
    def build(self) -> BuildReport:
        t0 = time.perf_counter()
        report = BuildReport()

        pages, mode = self._collect_pages()
        if not pages:
            report.mode = "error"
            report.message = "采集到的文档为空,无法构建知识库。"
            report.elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return report

        # 清洗 + 分块
        chunks: list[dict] = []
        for page in pages:
            chunks.extend(prepare_document(page.to_dict()))

        # 向量化(先拟合,再编码)
        contents = [c["content"] for c in chunks]
        self.embedder.fit(contents)
        embeddings = self.embedder.embed(contents)

        # 入库(重建)
        self.kb.reset()
        self.kb.record_embedder(self.embedder.name, self.embedder.dimension)
        self.kb.add_chunks(chunks, embeddings)

        # 同步重建 BM25 稀疏索引(失败不影响主流程)
        try:
            from .bm25 import Bm25Index

            bm25 = Bm25Index()
            bm25.build(chunks)
            bm25.save()
        except Exception as e:  # noqa: BLE001
            logger.warning("BM25 索引重建失败(混合检索将退化为单路): %s", e)

        report.mode = mode
        report.docs = len(pages)
        report.chunks = len(chunks)
        report.categories = self.kb.categories()
        report.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        report.message = (
            f"知识库构建完成:{len(pages)} 篇文档 -> {len(chunks)} 个文本块"
            f"({mode} 模式)"
        )
        report.saved_pages = self._save_pages(pages)
        logger.info(report.message)
        return report