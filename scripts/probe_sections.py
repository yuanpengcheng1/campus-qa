# -*- coding: utf-8 -*-
"""
探测 site_sections.json 中每个栏目 URL 的可达性与页面类型。
输出: 栏目名、URL、HTTP状态码、页面类型(列表页/单页)、详情链接数、正文长度。
"""
import json
import re
import sys
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SECTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "site_sections.json"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def resolve_url(base_url: str, path: str) -> str:
    """与 Scraper 一致的 URL 解析逻辑。"""
    if path.startswith("http"):
        return path
    from urllib.parse import urljoin
    return urljoin(base_url + "/", path)


def probe_url(url: str, timeout: float = 15.0) -> dict:
    try:
        r = httpx.get(url, headers=HEADERS, timeout=timeout, follow_redirects=True)
        # 尝试解码
        for enc in ("utf-8", "gbk"):
            try:
                html = r.content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            html = r.content.decode("utf-8", errors="replace")

        soup = BeautifulSoup(html, "lxml")
        # 统计详情链接
        detail_links = [a["href"] for a in soup.find_all("a", href=True) if re.search(r"/info/\d+/", a["href"])]
        # 正文长度
        for t in soup(["script", "style", "nav", "footer"]):
            t.decompose()
        body_len = len(soup.get_text(" ", strip=True))
        title = soup.title.get_text(strip=True) if soup.title else ""

        return {
            "status": r.status_code,
            "title": title[:50],
            "detail_links": len(detail_links),
            "body_len": body_len,
            "encoding": "ok",
        }
    except Exception as e:
        return {"status": "ERR", "title": "", "detail_links": 0, "body_len": 0, "encoding": str(e)[:60]}


def main() -> int:
    with SECTIONS_PATH.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    print(f"base_url: {cfg['base_url']}")
    print(f"{'栏目':<10} {'类型':<6} {'状态':<6} {'详情链接':<8} {'正文长度':<8} URL")
    print("-" * 100)

    for category, urls in cfg["sections"].items():
        for url in urls:
            full_url = resolve_url(cfg["base_url"], url)
            result = probe_url(full_url)
            # 判断类型
            page_type = "列表页" if result["detail_links"] > 0 else "单页"
            status = result["status"]
            mark = "OK" if isinstance(status, int) and 200 <= status < 400 else "FAIL"
            print(
                f"{mark} {category:<8} {page_type:<6} {str(status):<6} "
                f"{result['detail_links']:<8} {result['body_len']:<8} {url[:70]}"
            )
            time.sleep(0.3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
