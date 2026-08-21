# -*- coding: utf-8 -*-
"""探测列表页更深翻页(第4-8页)是否存在,确认每个系列能翻到第几页"""
import re, sys, time
from pathlib import Path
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
        return None, "ERR"


def has_detail(html):
    return len(re.findall(r"/info/\d+/", html))


SERIES = {
    "新闻要闻": "https://xhnews.xhsysu.edu.cn/index/xhyw.htm",
    "校园动态": "https://xhnews.xhsysu.edu.cn/index/xydt.htm",
    "通知公告": "https://xhnews.xhsysu.edu.cn/tzgg.htm",
    "新华特色-特色高校": "https://xhnews.xhsysu.edu.cn/xhts/tsxx.htm",
    "新华特色-特色专业": "https://xhnews.xhsysu.edu.cn/xhts/tszy.htm",
    "新华特色-特色课程": "https://xhnews.xhsysu.edu.cn/xhts/tskc.htm",
    "招生动态": "https://zsb.xhsysu.edu.cn/zsxx/zsdt.htm",
    "国际交流": "https://www.xhsysu.edu.cn/index/gjjl.htm",
    "新华讲坛-学者": "https://www.xhsysu.edu.cn/xhjt/xzjt.htm",
    "图书馆通知": "http://library.xhsysu.edu.cn/xwgg1/tzgg.htm",
    "图书馆讲座": "http://library.xhsysu.edu.cn/jzyhd1/jzyg.htm",
}

for name, url in SERIES.items():
    m = re.match(r"(.*)\.(\w+)$", url)
    depth = 1
    if not m:
        print(f"[{name:<16}] 无法解析 {url}")
        continue
    # 从第2页开始探测到第8页
    pages = []
    maxp = 1
    for p in range(2, 9):
        pg = f"{m.group(1)}/{p}.{m.group(2)}"
        r, html = fetch(pg)
        if r is not None and r.status_code == 200:
            n = has_detail(html)
            pages.append(n)
            if n > 0:
                maxp = p
            else:
                break
        else:
            break
    print(f"[{name:<16}] 翻到第{maxp}页  各页详情数(2-8页): {pages}")
    time.sleep(0.2)
