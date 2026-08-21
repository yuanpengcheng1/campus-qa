# -*- coding: utf-8 -*-
"""
精简探测: 验证候选栏目 URL 是否有详情链接、翻页情况。
用法: python scripts/probe_quick.py "<group> <url1> <url2> ..."
输出每一行的 detail 数与翻页深度。
"""
import json, re, sys, time
from pathlib import Path
from urllib.parse import urljoin
import httpx
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def fetch(url, timeout=12):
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


def dl_count(html, base):
    soup = BeautifulSoup(html, "lxml")
    links = set()
    for a in soup.find_all("a", href=True):
        h = a["href"].strip()
        if re.search(r"/info/\d+/", h):
            if h.startswith("http"):
                links.add(h)
            else:
                links.add(urljoin(base.rstrip("/") + "/", h))
    return len(links)


def probe(url):
    r, html = fetch(url)
    if r is None or r.status_code != 200:
        return (r.status_code if r else "ERR", 0, 0)
    base = str(r.url)
    n = dl_count(html, base)
    # 翻页: /N.htm
    m = re.match(r"(.*)\.(\w+)$", url)
    depth = 1
    if n and m:
        for p in range(2, 4):
            pg = f"{m.group(1)}/{p}.{m.group(2)}"
            pr, ph = fetch(pg)
            if pr is not None and pr.status_code == 200:
                pn = dl_count(ph, str(pr.url))
                if pn == 0:
                    break
                depth = p
                time.sleep(0.2)
            else:
                break
    return (r.status_code, n, depth)


if len(sys.argv) < 2:
    print("用法: python probe_quick.py <group> <url> [url...]")
    sys.exit(1)

group = sys.argv[1]
urls = sys.argv[2:]
out = []
for u in urls:
    st, n, depth = probe(u)
    print(f"[{st}] {n:>3}条 翻到{'-' if depth==1 else depth}页  {u[:70]}")
    out.append({"url": u, "group": group, "status": st, "detail": n, "pages": depth})
    time.sleep(0.2)

OUT = Path(__file__).resolve().parent.parent / "data" / "probe_quick.json"
prev = []
if OUT.exists():
    prev = json.loads(OUT.read_text(encoding="utf-8"))
prev.extend(out)
OUT.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"已追加到 {OUT}")