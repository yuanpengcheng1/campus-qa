# -*- coding: utf-8 -*-
"""
分析官网还有哪些可爬栏目,评估各数据源能提供多少数据。
将结果写入 data/probe_more.json(utf-8) 便于阅读。
"""
import json, re, sys, time
from pathlib import Path
from urllib.parse import urljoin
import httpx
from bs4 import BeautifulSoup

OUT = Path(__file__).resolve().parent.parent / "data" / "probe_more.json"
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


def analyze(url):
    r, html = fetch(url)
    if r is None:
        return {"url": url, "status": "ERR", "detail_links": 0, "body_len": 0}
    if r.status_code != 200:
        return {"url": url, "status": r.status_code, "detail_links": 0, "body_len": 0}
    soup = BeautifulSoup(html, "lxml")
    detail = [a["href"] for a in soup.find_all("a", href=True) if re.search(r"/info/\d+/", a["href"])]
    # 去重
    detail = list(dict.fromkeys(detail))
    for t in soup(["script", "style", "nav", "footer"]):
        t.decompose()
    body = len(soup.get_text(" ", strip=True))
    title = soup.title.get_text(strip=True) if soup.title else ""
    return {"url": url, "status": 200, "title": title[:40], "detail_links": len(detail), "body_len": body}


# 候选数据源: 按栏目描述组织
candidates = [
    ("主站-科学研究", ["https://www.xhsysu.edu.cn/kxyj.htm", "https://www.xhsysu.edu.cn/kxyj/kyjg.htm"]),
    ("主站-新华讲坛", ["https://www.xhsysu.edu.cn/xhjt.htm", "https://www.xhsysu.edu.cn/xhjt/xzjt.htm", "https://www.xhsysu.edu.cn/xhjt/jzjt.htm", "https://www.xhsysu.edu.cn/xhjt/qnjsjt.htm", "https://www.xhsysu.edu.cn/xhjt/xzjt1.htm", "https://www.xhsysu.edu.cn/xhjt/qyjjt.htm"]),
    ("主站-学人学子", ["https://www.xhsysu.edu.cn/xrxz.htm"]),
    ("主站-喜讯", ["https://www.xhsysu.edu.cn/xx1.htm"]),
    ("主站-国际交流", ["https://www.xhsysu.edu.cn/index/gjjl.htm"]),
    ("新闻中心-要闻", ["https://xhnews.xhsysu.edu.cn/index/xhyw.htm"]),
    ("新闻中心-动态", ["https://xhnews.xhsysu.edu.cn/index/xydt.htm"]),
    ("新闻中心-通知公告", ["https://xhnews.xhsysu.edu.cn/tzgg.htm"]),
    ("新闻中心-更多", ["https://xhnews.xhsysu.edu.cn/", "https://xhnews.xhsysu.edu.cn/index/jcjy.htm"]),
    ("教务系统(jw)", ["https://jw.xhsysu.edu.cn/"]),
    ("教务处(jwcold)", ["http://jwcold.xhsysu.edu.cn/"]),
    ("图书馆", ["http://library.xhsysu.edu.cn/", "http://library.xhsysu.edu.cn/xwgg1/tzgg.htm", "http://library.xhsysu.edu.cn/jzyhd1/jzyg.htm"]),
    ("信息公开", ["https://xxgk.xhsysu.edu.cn/"]),
    ("招聘", ["https://zdxhrsc.xhsysu.edu.cn/rczp.htm"]),
    ("校友会", ["http://xyhold.xhsysu.edu.cn/xwgg.htm", "http://xyhold.xhsysu.edu.cn/xyfc.htm"]),
    ("招生办-更多", ["https://zsb.xhsysu.edu.cn/", "https://zsb.xhsysu.edu.cn/zszx.htm", "https://zsb.xhsysu.edu.cn/zsxx/zsdz.htm", "https://zsb.xhsysu.edu.cn/lqcx.htm"]),
    ("精品课程/教务MOOC", ["https://www.xhsysu.edu.cn/jyjx/MOOC/ldxx.htm"]),
]

results = []
for group, urls in candidates:
    for u in urls:
        res = analyze(u)
        res["group"] = group
        results.append(res)
        time.sleep(0.3)
        mark = "OK" if (res["status"] == 200 and res["detail_links"] > 0) else ("SINGLE" if res["status"] == 200 else "DOWN")
        print(f"[{mark:<6}] {group:<20} {u[:50]:<52} detail={res['detail_links']:<4} body={res['body_len']}")

OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n结果已写入: {OUT}")
