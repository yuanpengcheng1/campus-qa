"""
文本清洗与分块模块。

职责:
1. 对采集到的原始文本做二次清洗(去重、去除多余空白等);
2. 将长文本按一定的大小(likely around CHUNK_SIZE)和重叠分割成
   适合向量检索与喂给大模型的短片段(chunk)。
"""
from __future__ import annotations

import re

from .config import Config


def clean_text(text: str) -> str:
    """
    清洗正文:去空白、去多余换行、去重复段落。
    """
    if not text:
        return ""
    # 去除各种 Unicode 空白为普通空格
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    # 合并连续空白与换行
    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    text = "\n".join(lines)
    # 去重相邻重复的完整行(例如网页重复的版权行)
    deduped: list[str] = []
    for ln in lines:
        if not deduped or ln != deduped[-1]:
            deduped.append(ln)
    return "\n".join(deduped).strip()


def split_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    separator: str = "\n",
) -> list[str]:
    """
    将长文本切分成多个短片段。

    - 优先按段落(separator)切;不足 chunk_size 的段落会继续按句拼接,
      保证每个 chunk 不至于太小。
    - 采用滑动重叠,避免关键词恰好在边界被切断。
    """
    chunk_size = chunk_size or Config.CHUNK_SIZE
    chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP

    # 先按段落切块
    paragraphs = [p.strip() for p in text.split(separator) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        # 单段过长时,对该段内部做硬切分
        while len(para) > chunk_size:
            piece = para[:chunk_size]
            chunks.append(piece)
            # 步长至少前进 1 字符,避免 chunk_overlap >= chunk_size 时死循环
            step = max(1, chunk_size - chunk_overlap)
            para = para[step:]
            if len(para) < 50:
                break
        if not para:
            continue
        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            # 保留 overlap 长度的尾部作为下一片段开头
            overlap_tail = current[-chunk_overlap:] if chunk_overlap else ""
            current = f"{overlap_tail}\n{para}" if overlap_tail else para

    if current:
        chunks.append(current)

    # 忽略过短的无效片段
    return [c for c in chunks if len(c) >= 10]


def prepare_document(doc: dict) -> list[dict]:
    """
    把一条结构化文档拆成多个用于入库的 chunk 记录。
    每个 chunk 记录保留原文档的元信息,并自带来源可追溯。
    """
    title = doc.get("title", "")
    category = doc.get("category", "")
    url = doc.get("url", "")
    updated_at = doc.get("updated_at", "")
    content = clean_text(doc.get("content", ""))

    pieces = split_text(content)
    records = []
    for i, piece in enumerate(pieces):
        records.append(
            {
                "chunk_id": f"{url or title}::chunk{i}",
                "title": title,
                "category": category,
                "url": url,
                "updated_at": updated_at,
                "content": piece,
                "chunk_index": i,
            }
        )
    return records
