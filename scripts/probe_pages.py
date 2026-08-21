# -*- coding: utf-8 -*-
"""
探测列表页分页机制与待确认页面结构。
1. 列表页分页: 测试 /2.htm 与 index_2.htm 两种常见 CMS 格式
2. 学人学子/喜讯页是否 JS 渲染
3. 通知公告 tzgg.htm 的链接格式
"""
import json, re, sys, time
from pathlib import Path
import httpx
from bs4 import BeautifulSoup

OUT = Path(__file__).resolve().parent.parent / "data" / "probe_pages.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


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


def detail_count(url):
    r, html = fetch(url)
    if r is None or r.status_code != 200:
        return {"status": r.status_code if r else "ERR", "detail": 0, "title": ""}
    soup = BeautifulSoup(html, "lxml")
    detail = list(dict.fromkeys(a["href"] for a in soup.find_all("a", href=True) if re.search(r"/info/\d+/", a["href"])))
    title = soup.title.get_text(strip=True) if soup.title else ""
    return {"status": 200, "detail": len(detail), "title": title[:35]}


results = {}
page_tests = {
    "招生动态": [
        "https://zsb.xhsysu.edu.cn/zsxx/zsdt.htm",
        "https://zsb.xhsysu.edu.cn/zsxx/zsdt/2.htm",
        "https://zsb.xhsysu.edu.cn/zsxx/zsdt/index_2.htm",
        "https://zsb.xhsysu.edu.cn/zsxx/zsdt/3.htm",
    ],
    "招生计划": [
        "https://zsb.xhsysu.edu.cn/zsxx/zsjh.htm",
        "https://zsb.xhsysu.edu.cn/zsxx/zsjh/2.htm",
        "https://zsb.xhsysu.edu.cn/zsxx/zsjh/index_2.htm",
    ],
    "新华要闻": [
        "https://xhnews.xhsysu.edu.cn/index/xhyw.htm",
        "https://xhnews.xhsysu.edu.cn/index/xhyw/2.htm",
        "https://xhnews.xhsysu.edu.cn/index/xhyw/index_2.htm",
        "https://xhnews.xhsysu.edu.cn/index/xhyw/3.htm",
    ],
    "校园动态": [
        "https://xhnews.xhsysu.edu.cn/index/xydt.htm",
        "https://xhnews.xhsysu.edu.cn/index/xydt/2.htm",
        "https://xhnews.xhsysu.edu.cn/index/xydt/index_2.htm",
    ],
    "通知公告": [
        "https://xhnews.xhsysu.edu.cn/tzgg.htm",
        "https://xhnews.xhsysu.edu.cn/tzgg/2.htm",
        "https://xhnews.xhsysu.edu.cn/tzgg/index_2.htm",
        "https://xhnews.xhsysu.edu.cn/tzgg/3.htm",
    ],
    "科研机构": [
        "https://www.xhsysu.edu.cn/kxyj/kyjg.htm",
        "https://www.xhsysu.edu.cn/kxyj/kyjg/index_2.htm",
    ],
}

for name, urls in page_tests.items():
    results[name] = []
    for u in urls:
        res = detail_count(u)
        res["url"] = u
        results[name].append(res)
        time.sleep(0.3)
        label = "P2" if "2.htm" in u or "index_2" in u else ("P3" if "3.htm" in u else "P1")
        print(f"[{name:<6}|{label}] {res['status']} detail={res['detail']:<3} {res['title'][:30]}  {u}")

print("\n--- 学人学子/喜讯 结构 ---")
for name, u in [("学人学子", "https://www.xhsysu.edu.cn/xrxz.htm"), ("喜讯", "https://www.xhsysu.edu.cn/xx1.htm")]:
    r, html = fetch(u)
    if r is None:
        print(f"{name}: ERR")
        continue
    soup = BeautifulSoup(html, "lxml")
    links = [a["href"] for a in soup.find_all("a", href=True)][:8]
    print(f"{name}: status={r.status_code} 示例链接:")
    for l in links:
        print(f"    {l}")

print("\n--- 通知公告 tzgg.htm 链接格式 ---")
r, html = fetch("https://xhnews.xhsysu.edu.cn/tzgg.htm")
if r:
    soup = BeautifulSoup(html, "lxml")
    for a in soup.find_all("a", href=True)[:12]:
        t = a.get_text(strip=True)[:25]
        print(f"    {a['href']}  ->  {t}")

OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n结果已写入: {OUT}")