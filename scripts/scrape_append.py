# -*- coding: utf-8 -*-
"""
抓取指定栏目(如教务处)并合并到现有知识库,不重新抓取全站。
用法: python scripts/scrape_append.py "<栏目名> <url1> <url2> ..."
"""
import json, re, sys, time
from pathlib import Path
import httpx
from bs4 import BeautifulSoup
from urllib.parse import urljoin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.cleaning import prepare_document
from app.config import Config
from app.embedding import get_embedder
from app.knowledge_base import ChromaKnowledgeBase

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept-Language": "zh-CN",
}
DETAIL_RE = re.compile(r"/info/\d+/")
SKIP = (".css", ".js", ".png", ".jpg", ".jpeg", ".gif")


def fetch(url, timeout=15):
    try:
        r = httpx.get(url, headers=HEADERS, timeout=timeout, follow_redirects=True)
        for enc in ("utf-8", "gbk"):
            try:
                return r, r.content.decode(enc)
            except UnicodeDecodeError:
                continue
        return r, r.content.decode("utf-8", errors="replace")
    except Exception as e:
        return None, f"ERR:{e}"


def detail_links(html, base):
    soup = BeautifulSoup(html, "lxml")
    out = set()
    for a in soup.find_all("a", href=True):
        h = a["href"].strip()
        if not DETAIL_RE.search(h):
            continue
        if any(h.lower().endswith(s) for s in SKIP):
            continue
        if h.startswith("http"):
            out.add(h)
            continue
        # 与 Scraper._normalize_url 一致: 优先按页面地址,路径过深时回退站点根
        from urllib.parse import urlparse
        parsed = urlparse(base)
        site_root = f"{parsed.scheme}://{parsed.netloc}"
        by_page = urljoin(base.rstrip("/") + "/", h)
        by_root = urljoin(site_root + "/", h)
        if len(urlparse(by_page).path) > len(urlparse(by_root).path) + 2:
            out.add(by_root)
        else:
            out.add(by_page)
    return list(out)


def clean(html):
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript", "iframe", "svg", "nav", "footer"]):
        t.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    parts = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "blockquote"]):
        t = el.get_text(" ", strip=True)
        if t:
            parts.append(t)
    text = "\n".join(parts)
    text = re.sub(r"[ \t\u3000\xa0]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def main() -> int:
    if len(sys.argv) < 3:
        print("用法: python scrape_append.py <栏目名> <url> [url...]")
        return 1
    category = sys.argv[1]
    urls = sys.argv[2:]

    print(f"抓取栏目「{category}」...")
    pages = []
    seen = set()
    for u in urls:
        r, html = fetch(u)
        if r is None or r.status_code != 200:
            print(f"  [跳过] {u}")
            continue
        base = str(r.url)
        links = detail_links(html, base)
        # 翻页
        m = re.match(r"(.*)\.(\w+)$", u)
        pno = 2
        while m:
            pu = f"{m.group(1)}/{pno}.{m.group(2)}"
            pr, ph = fetch(pu)
            if pr is None or pr.status_code != 200:
                break
            pl = detail_links(ph, str(pr.url))
            if not pl:
                break
            links.extend(pl)
            pno += 1
        links = list(dict.fromkeys(links))
        print(f"  {u} -> {len(links)} 条详情({pno-1}页)")
        for lk in links:
            if lk in seen:
                continue
            seen.add(lk)
            lr, lh = fetch(lk)
            if lr is None or lr.status_code != 200:
                continue
            title = ""
            ls = BeautifulSoup(lh, "lxml")
            h1 = ls.find("h1")
            title = h1.get_text(strip=True) if h1 else (ls.title.get_text(strip=True) if ls.title else lk)
            content = clean(lh)
            if len(content) < 30:
                continue
            pages.append({
                "title": title or lk,
                "category": category,
                "url": lk,
                "content": content,
                "updated_at": "",
            })

    print(f"共 {len(pages)} 篇教务处文档")

    # 分块 + 向量化 + 追加入库(不 reset,保留已有数据)
    chunks = []
    for pg in pages:
        chunks.extend(prepare_document(pg))
    print(f"分块 {len(chunks)} 个")

    embedder = get_embedder()
    kb = ChromaKnowledgeBase()
    print(f"当前知识库已有 {kb.count()} 块")
    contents = [c["content"] for c in chunks]
    # 需重新 fit?语义模型无需 fit;仅 Tfidf 需要,此处假设语义
    embeddings = embedder.embed(contents)
    kb.add_chunks(chunks, embeddings)  # upsert,新增教务块
    print(f"追加后知识库共 {kb.count()} 块")
    print(f"栏目分布: {kb.categories()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
