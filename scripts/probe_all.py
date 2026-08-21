# -*- coding: utf-8 -*-
"""
全面盘点所有可爬数据源: 扫描各站首页导航 -> 发现所有栏目列表页
-> 验证详情链接数 -> 探测翻页深度。
输出到 data/probe_all.json (utf-8)。
"""
import json, re, sys, time
from pathlib import Path
from urllib.parse import urljoin, urlparse
import httpx
from bs4 import BeautifulSoup

OUT = Path(__file__).resolve().parent.parent / "data" / "probe_all.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "Accept-Language": "zh-CN"}

# 各站首页(用于发现栏目导航)
SITES = {
    "主站": "https://www.xhsysu.edu.cn/",
    "新闻中心": "https://xhnews.xhsysu.edu.cn/",
    "招生办": "https://zsb.xhsysu.edu.cn/",
    "图书馆": "https://library.xhsysu.edu.cn/",
}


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


def resolve(base_url, href):
    if href.startswith("http"):
        return href
    return urljoin(base_url.rstrip("/") + "/", href)


def detail_links(html, base_url):
    """统计页面上的 /info/ 详情链接(去重)"""
    soup = BeautifulSoup(html, "lxml")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if re.search(r"/info/\d+/", href):
            links.add(resolve(base_url, href))
    return sorted(links)


def find_category_links(html, base_url):
    """从首页提取可能的栏目列表页链接(排除 /info/ 详情、外域、纯文件名)"""
    soup = BeautifulSoup(html, "lxml")
    cand = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        text = a.get_text(strip=True)
        if not href or not text or len(text) > 25:
            continue
        if href.startswith(("javascript:", "mailto:", "#")) or "/info/" in href:
            continue
        full = resolve(base_url, href)
        # 只保留同站链接
        if "xhsysu.edu.cn" not in full:
            continue
        ext = full.rsplit(".", 1)[-1] if "." in full else ""
        if ext not in ("htm", "aspx", ""):
            continue
        cand[full] = text
    return cand


results = {}
for site_name, home in SITES.items():
    print(f"\n===== {site_name}: {home} =====")
    r, html = fetch(home)
    if r is None or r.status_code != 200:
        print(f"  [跳过] {site_name} 不可达")
        continue
    cats = find_category_links(html, str(r.url))
    print(f"  发现 {len(cats)} 个候选栏目链接")
    site_results = []
    for url, text in sorted(cats.items(), key=lambda x: x[1]):
        rr, hh = fetch(url)
        if rr is None or rr.status_code != 200:
            continue
        dl = detail_links(hh, str(rr.url))
        info = {"url": url, "nav": text, "detail": len(dl), "detail_example": dl[0] if dl else ""}
        # 探测翻页深度(最多到第4页, 连续2页为空即停)
        pages = []
        depth = 1
        if dl:
            for p in range(2, 6):
                purl = url.rsplit("/", 1)
                if "." in purl[-1]:
                    pg = purl[0] + f"/{p}." + purl[-1].split(".", 1)[1] if len(purl) > 1 else ""
                else:
                    pg = url.rstrip("/") + f"/{p}.htm"
                # 简化: 对 xxx.htm 格式生成 xxx/N.htm
                m = re.match(r"(.*)\.(\w+)$", url)
                pg = f"{m.group(1)}/{p}.{m.group(2)}" if m else ""
                prr, phh = fetch(pg)
                if prr is not None and prr.status_code == 200:
                    pdl = detail_links(phh, str(prr.url))
                    pages.append({"page": p, "detail": len(pdl)})
                    if not pdl:
                        depth = p
                        break
                else:
                    depth = p
                    break
                time.sleep(0.25)
        info["pages_found"] = depth
        info["pages"] = pages
        site_results.append(info)
        mark = "OK" if info["detail"] > 0 else "EMPTY"
        print(f"  [{mark:<5}] {text:<12} detail={info['detail']:<4} 翻到第{info['pages_found']}页  {url}")
        time.sleep(0.25)
    results[site_name] = site_results

OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n结果已写入: {OUT}")
