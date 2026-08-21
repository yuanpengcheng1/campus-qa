# -*- coding: utf-8 -*-
"""
探测广州新华学院官网结构:提取各站点导航链接与栏目页,写入 JSON 文件。
用法: python scripts/probe_site.py
"""
import json
import sys
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data" / "site_links_probe.json"

SITES = [
    "https://www.xhsysu.edu.cn/",
    "http://zsb.xhsysu.edu.cn/",
    "https://xhnews.xhsysu.edu.cn/",
    "http://jwcold.xhsysu.edu.cn/",
]


def decode_bytes(content: bytes) -> str:
    """按 UTF-8 解码,失败时退回 GBK。"""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("gbk", errors="replace")


def probe(url: str, timeout: float = 20.0) -> dict:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }
    try:
        r = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    except Exception as e:  # noqa: BLE001
        return {"url": url, "error": str(e)}
    html = decode_bytes(r.content)
    soup = BeautifulSoup(html, "lxml")
    links = []
    seen = set()
    for a in soup.find_all("a", href=True):
        text = a.get_text(strip=True)
        href = a["href"].strip()
        if not text or href.startswith(("javascript:", "mailto:", "#")):
            continue
        if len(text) > 30:
            text = text[:30] + "…"
        key = (text, href)
        if key in seen:
            continue
        seen.add(key)
        links.append({"text": text, "href": href})
    title = soup.title.get_text(strip=True) if soup.title else ""
    return {
        "url": str(r.url),
        "status": r.status_code,
        "encoding_tried": "utf8/gbk",
        "title": title,
        "links": links,
    }


def main() -> None:
    results = []
    for site in SITES:
        print(f"[probe] {site}")
        results.append(probe(site))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] written -> {OUT}")
    # 简单汇总: 打印每个站点顶层导航文本(去重、去超长)
    for res in results:
        if "error" in res:
            print(f"  !! {res['url']}: {res['error']}")
            continue
        print(f"  == {res['status']} {res['title'][:40]}")
        seen = set()
        for ln in res["links"]:
            if ln["text"] in seen:
                continue
            seen.add(ln["text"])
            if ln["text"].endswith("…"):
                continue
            print(f"     {ln['text']:<12} -> {ln['href']}")


if __name__ == "__main__":
    sys.exit(main())