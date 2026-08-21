"""
数据采集模块。

包含两类来源:
1. Scraper        —— 抓取真实网站(官方栏目列表页 + 详情页)并清洗成结构化记录;
2. DemoData       —— 内置的演示文档(离线即可构建知识库,便于开发与测试)。

无论哪种来源,最终都产出一致的文档记录格式:
{
    "title":      标题,
    "category":   栏目分类(招生类/专业类/教务类/通知类/概况等),
    "url":        来源链接,
    "content":    清洗后的正文文本,
    "updated_at": 发布时间(可选),
}
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from .config import BASE_DIR, Config

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# 详情页链接特征(学校 CMS 常见格式: /info/{栏目}/{文章}.htm)
DETAIL_LINK_RE = re.compile(r"/info/\d+/", re.IGNORECASE)
SKIP_SUFFIX = (".css", ".js", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".rar")


@dataclass
class SitePage:
    """一条清洗后的结构化文档记录。"""

    title: str
    category: str
    content: str
    url: str = ""
    updated_at: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "title": self.title,
            "category": self.category,
            "url": self.url,
            "content": self.content,
            "updated_at": self.updated_at,
        }
        d.update(self.extra)
        return d


class Scraper:
    """
    通用网站信息采集器。

    用法:
        scraper = Scraper(base_url="https://www.xhsysu.edu.cn")
        pages = scraper.scrape_sections({"学校概况": ["xxgk/xxjj.htm"]})
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 15.0,
        max_per_section: int = 40,
        max_total: int = 300,
        workers: int = 6,
        headers: dict | None = None,
        history_path: str | Path | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_per_section = max_per_section
        self.max_total = max_total
        self.workers = max(1, workers)
        self.headers = headers or DEFAULT_HEADERS
        # 已抓取 URL 历史记录(用于跨轮次去重,实现增量爬取)
        self.history_path = Path(history_path) if history_path else (
            BASE_DIR / "data" / "scrape_history.json"
        )
        self._history: set[str] = self._load_history()

    # ---------- 抓取 ----------
    def _load_history(self) -> set[str]:
        """加载历史已抓取的 URL 列表。"""
        try:
            if self.history_path.exists():
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
                return set(data if isinstance(data, list) else data.get("urls", []))
        except Exception as e:  # noqa: BLE001
            logger.warning("读取抓取历史失败(%s),视为空", e)
        return set()

    def _save_history(self) -> None:
        """把历史 URL 写回磁盘(增量爬取用)。"""
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            self.history_path.write_text(
                json.dumps(
                    {"urls": sorted(self._history), "count": len(self._history)},
                    ensure_ascii=False, indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("写入抓取历史失败(%s)", e)

    def is_scraped(self, url: str) -> bool:
        """该 URL 是否已在历史中抓取过。"""
        return url in self._history

    def fetch_html(self, url: str) -> str:
        """请求一个页面并返回 HTML 文本(自动处理相对路径与重定向)。"""
        full_url = urljoin(self.base_url + "/", url) if not url.startswith("http") else url
        resp = httpx.get(
            full_url,
            headers=self.headers,
            timeout=self.timeout,
            follow_redirects=True,
        )
        resp.raise_for_status()
        # 优先按响应头 charset 解码;缺失时依次尝试 utf-8 / gbk
        return self._decode(resp.content, resp.charset_encoding)

    @staticmethod
    def _decode(content: bytes, declared: str | None) -> str:
        if declared:
            try:
                return content.decode(declared)
            except (LookupError, UnicodeDecodeError):
                pass
        for enc in ("utf-8", "gbk"):
            try:
                return content.decode(enc)
            except UnicodeDecodeError:
                continue
        return content.decode("utf-8", errors="replace")

    @staticmethod
    def _clean_text(html: str) -> str:
        """把 HTML 正文清洗为可用的纯文本。"""
        soup = BeautifulSoup(html, "lxml")

        for tag in soup(["script", "style", "noscript", "iframe", "svg", "nav", "footer"]):
            tag.decompose()

        main = soup.find("main") or soup.find("article") or soup.body or soup

        parts: list[str] = []
        for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "blockquote"]):
            text = el.get_text(" ", strip=True)
            if text:
                parts.append(text)

        text = "\n".join(parts)
        text = re.sub(r"[ \t\u3000\xa0]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def extract_title(html: str) -> str:
        soup = BeautifulSoup(html, "lxml")
        title = soup.find("h1") or soup.title
        return title.get_text(strip=True) if title else ""

    # ---------- 链接处理 ----------
    def _normalize_url(self, page_url: str, href: str) -> str | None:
        """把页面上的 href 规整为绝对地址;外域/无关跳转返回 None。

        对于学校 CMS 常见的 ../ 相对路径,先按页面地址解析,
        若结果不在同域(或解析路径异常深),则回退到站点根目录解析。
        """
        if not href or href.startswith(("javascript:", "mailto:", "tel:", "#")):
            return None
        low = href.lower()
        if low.startswith("http"):
            if "xhsysu.edu.cn" not in low:
                return None  # 外域链接
            return href
        from urllib.parse import urlparse
        # 解析页面 URL 的域名与根目录
        parsed = urlparse(page_url)
        site_root = f"{parsed.scheme}://{parsed.netloc}"
        # 按页面地址解析(默认行为)
        by_page = urljoin(page_url.rstrip("/") + "/", href)
        # 按站点根解析(CMS ../ 情况)
        by_root = urljoin(site_root + "/", href)
        # 选择更浅的路径——CMS ../ 通常指向站点根
        if len(urlparse(by_page).path) > len(urlparse(by_root).path) + 2:
            return by_root
        return by_page

    def _extract_detail_links(self, html: str, page_url: str) -> list[str]:
        """从列表页提取详情页链接(去重、限同域)。"""
        soup = BeautifulSoup(html, "lxml")
        found: list[str] = []
        seen: set[str] = set()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not DETAIL_LINK_RE.search(href):
                continue
            if any(href.lower().endswith(s) for s in SKIP_SUFFIX):
                continue
            full = self._normalize_url(page_url, href)
            if full and full not in seen:
                seen.add(full)
                found.append(full)
        return found

    # ---------- 栏目抓取 ----------
    def scrape_sections(
        self,
        sections: dict[str, list[str]],
        progress: Callable[[str], None] | None = None,
    ) -> list[SitePage]:
        """
        sections: {栏目名: [页面路径/URL 列表], ...}

        每个页面按以下规则处理:
        - 若页面是列表页(含 /info/xxx/ 详情链接) -> 深度抓取其详情页;
        - 否则把该页面本身作为一篇文档入库(如学校简介页)。
        """
        log = progress or (lambda msg: logger.info(msg))
        pages: list[SitePage] = []
        total = 0
        seen_urls: set[str] = set()  # 去重:同一 URL 只入档一次

        for category, urls in sections.items():
            per_section = 0
            for path in urls:
                if total >= self.max_total:
                    return pages
                page_url = urljoin(self.base_url + "/", path)
                log(f"栏目「{category}」抓取: {page_url}")
                try:
                    html = self.fetch_html(page_url)
                except httpx.HTTPError as e:
                    log(f"  [跳过] 页面抓取失败: {e}")
                    continue

                # 第一页详情链接
                first_links = self._extract_detail_links(html, page_url)

                # 若第一页无详情,尝试翻第2页判断它是否其实是列表页(如通知公告首页为导航页)
                list_links: list[str] = []
                m0 = re.match(r"(.*)\.(\w+)$", page_url)
                if first_links:
                    list_links = list(first_links)
                elif m0:
                    try:
                        p2 = self.fetch_html(f"{m0.group(1)}/2.{m0.group(2)}")
                        list_links = self._extract_detail_links(
                            p2, f"{m0.group(1)}/2.{m0.group(2)}"
                        )
                        time.sleep(0.2)
                    except httpx.HTTPError:
                        list_links = []

                if not list_links:
                    # 真正的单页(如学校简介、招生章程)
                    title = self.extract_title(html)
                    content = self._clean_text(html)
                    if (
                        len(content) >= 30
                        and page_url not in seen_urls
                        and not self.is_scraped(page_url)
                    ):
                        pages.append(
                            SitePage(
                                title=title or path,
                                category=category,
                                content=content,
                                url=page_url,
                                updated_at=datetime.now().isoformat(timespec="seconds"),
                            )
                        )
                        total += 1
                        seen_urls.add(page_url)
                        self._history.add(page_url)  # 记录已抓取
                        log(f"    入档(单页): {title[:40] or path}")
                    continue

                # 列表页:自动分页收集后续所有详情链接(/N.htm 直到 404/空)
                page_no = 2
                while m0 and page_no <= 30:
                    next_url = f"{m0.group(1)}/{page_no}.{m0.group(2)}"
                    try:
                        n_html = self.fetch_html(next_url)
                    except httpx.HTTPError:
                        break
                    n_links = self._extract_detail_links(n_html, next_url)
                    if not n_links:
                        break
                    for nl in n_links:
                        if nl not in list_links and nl not in seen_urls:
                            list_links.append(nl)
                    page_no += 1
                    time.sleep(0.2)
                log(f"栏目「{category}」{page_url} 共收集 {len(list_links)} 条详情链接({page_no-1}页)")

                # 并发抓取详情(多线程)
                # 按剩余容量截断候选,保证不超 max_total / max_per_section
                # 过滤掉已在历史记录中抓取过的详情(增量去重)
                new_links = [lk for lk in list_links if not self.is_scraped(lk)]
                remaining = min(
                    self.max_total - total,
                    self.max_per_section - per_section,
                    len(new_links),
                )
                new_links = new_links[: max(0, remaining)]
                skipped_old = len(list_links) - len(new_links)
                if skipped_old:
                    log(f"    [去重] 跳过已抓取 {skipped_old} 条,新增 {len(new_links)} 条")
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=self.workers) as ex:
                    fetched = ex.map(
                        lambda lk: self._fetch_detail(lk, category, log), new_links
                    )
                    for pg in fetched:
                        if pg is None or pg.url in seen_urls:
                            continue
                        seen_urls.add(pg.url)
                        pages.append(pg)
                        total += 1
                        per_section += 1
                        self._history.add(pg.url)  # 记录已抓取
                        log(f"    入档: {pg.title[:40]}")
        self._save_history()
        return pages

    def _fetch_detail(
        self, link: str, category: str, log: Callable[[str], None] | None = None
    ) -> SitePage | None:
        """抓取单个详情页;失败或正文过短返回 None(供并发调用)。"""
        log = log or (lambda msg: logger.info(msg))
        try:
            detail_html = self.fetch_html(link)
        except httpx.HTTPError as e:
            log(f"    [跳过] {link}: {e}")
            return None
        title = self.extract_title(detail_html)
        content = self._clean_text(detail_html)
        if len(content) < 30:
            return None
        return SitePage(
            title=title or link,
            category=category,
            content=content,
            url=link,
            updated_at=datetime.now().isoformat(timespec="seconds"),
        )


class DemoData:
    """
    内置演示数据源。为了在开发/演示阶段不依赖真实网站,
    提供一批贴合“G 学院”场景的示例文档。
    """

    DATA_DIR: Path = BASE_DIR / "data" / "demo"

    # 内置演示文档(标题 / 栏目 / 正文)。也可在 data/demo/*.json 放置自定义演示数据。
    _DOCS: list[SitePage] = []

    @classmethod
    def load(cls) -> list[SitePage]:
        """读取演示数据:优先读 data/demo/*.json,否则使用内置默认文档。"""
        json_files = sorted(cls.DATA_DIR.glob("*.json")) if cls.DATA_DIR.exists() else []
        if json_files:
            return cls._load_from_json(json_files)
        return cls._load_builtin()

    @classmethod
    def _load_from_json(cls, files: Iterable[Path]) -> list[SitePage]:
        pages: list[SitePage] = []
        for f in files:
            with f.open("r", encoding="utf-8") as fh:
                for item in json.load(fh):
                    pages.append(SitePage(**item))
        return pages

    @classmethod
    def _load_builtin(cls) -> list[SitePage]:
        """内置一批演示文档,保证离线也能完整跑通 RAG 流程。"""
        return [
            SitePage(
                title="广州新华学院简介",
                category="学校概况",
                url="https://www.xhsysu.edu.cn/xxgk/xxjj.htm",
                content=(
                    "广州新华学院是一所以工为主、理工结合、多学科协调发展的应用型本科院校,"
                    "坐落于广州市。学校现有在校本科生约18000人,设有计算机与人工智能学院、"
                    "电子与信息工程学院、机电工程学院、经济管理学院、外国语学院、"
                    "艺术设计学院等12个二级学院,开设本科专业48个。学校坚持产教融合、"
                    "校企合作的办学模式,与本地多家高新技术企业建立了校外实训基地,"
                    "毕业生就业率连续多年保持在95%以上。校园占地面积约1200亩,"
                    "图书馆藏书160余万册,拥有现代化的教学楼、实验实训中心和标准体育场馆。"
                ),
                updated_at="2024-03-01",
            ),
            SitePage(
                title="计算机与人工智能学院-学院简介",
                category="学校概况",
                url="https://www.xhsysu.edu.cn/xxgk/jsj",
                content=(
                    "计算机与人工智能学院是广州新华学院规模最大的二级学院之一,"
                    "现有计算机科学与技术、软件工程、数据科学与大数据技术、人工智能、"
                    "网络工程5个本科专业,在校学生4000余人。学院现有专任教师150余人,"
                    "其中教授12人、副教授45人,拥有硕士学位以上教师占比超过90%。"
                    "学院建有智能信息处理实验室、大数据分析与挖掘实验室、"
                    "人工智能创新实验室等多个实验教学平台,并与多家互联网企业共建联合实验室,"
                    "注重学生实践创新能力的培养。"
                ),
                updated_at="2024-03-01",
            ),
            SitePage(
                title="招生专业目录-2024年本科招生专业",
                category="招生信息",
                url="https://zsb.xhsysu.edu.cn/zsxx/zsjh.htm",
                content=(
                    "广州新华学院2024年本科招生专业共48个。其中计算机与人工智能学院招生专业包括:"
                    "计算机科学与技术、软件工程、数据科学与大数据技术、人工智能、网络工程;"
                    "电子与信息工程学院招生专业包括:电子信息工程、通信工程、自动化、电气工程及其自动化;"
                    "经济管理学院招生专业包括:工商管理、会计学、市场营销、财务管理、国际经济与贸易;"
                    "外国语学院招生专业包括:英语、日语、翻译;"
                    "艺术设计学院招生专业包括:视觉传达设计、环境设计、产品设计、数字媒体艺术。"
                    "各专业学费标准不同,普通类专业学费每年约5800元,艺术类专业学费每年约10000元。"
                ),
                updated_at="2024-05-20",
            ),
            SitePage(
                title="2024年招生章程",
                category="招生信息",
                url="https://zsb.xhsysu.edu.cn/zsxx/zszc.htm",
                content=(
                    "广州新华学院2024年招生章程:一、学校全称为广州新华学院,办学层次为本科;"
                    "二、招生计划以省教育厅最终下达为准,各省分专业计划详见招生简章;"
                    "三、录取规则:实行平行志愿投档的省份,按“分数优先、遵循志愿”的原则录取;"
                    "对进档考生,按投档成绩从高到低排序,专业志愿间不设分数级差;"
                    "四、体检要求执行国家普通高校招生体检标准;"
                    "五、学生在规定年限内修完培养方案规定课程,成绩合格,"
                    "颁发广州新华学院全日制普通本科毕业证书,符合学位授予条件者授予学士学位;"
                    "六、家庭经济困难学生可申请国家助学贷款、国家助学金、勤工助学等资助。"
                ),
                updated_at="2024-05-20",
            ),
            SitePage(
                title="计算机科学与技术专业介绍",
                category="专业介绍",
                url="https://www.xhsysu.edu.cn/jwc/zyjs/jsjkx",
                content=(
                    "计算机科学与技术专业是广州新华学院的传统优势专业,学制四年,授予工学学士学位。"
                    "本专业培养掌握计算机科学基础理论、基本知识与基本技能,"
                    "能够从事计算机软硬件系统研究、设计、开发与应用的高素质应用型人才。"
                    "主要课程包括:程序设计基础(C语言)、数据结构、计算机组成原理、操作系统、"
                    "计算机网络、数据库原理、软件工程、算法设计与分析、编译原理等。"
                    "毕业生可在IT企业、科研院所、政府部门等从事软件开发、系统运维、"
                    "技术管理等工作,就业方向广阔。"
                ),
                updated_at="2024-06-01",
            ),
            SitePage(
                title="人工智能专业介绍",
                category="专业介绍",
                url="https://www.xhsysu.edu.cn/jwc/zyjs/rgzn",
                content=(
                    "人工智能专业是广州新华学院为适应国家新一代人工智能发展战略而开设的新兴专业,"
                    "学制四年,授予工学学士学位。本专业培养具备人工智能基础理论、"
                    "机器学习、深度学习、自然语言处理、计算机视觉等方面知识和能力,"
                    "能够在人工智能相关领域从事技术开发、应用研究和管理工作的高级应用型人才。"
                    "主要课程包括:机器学习、深度学习、自然语言处理、计算机视觉、"
                    "强化学习、智能语音技术、Python程序设计、数据分析等。"
                    "学院与多家AI企业共建实习基地,学生在校期间即可参与真实企业项目。"
                ),
                updated_at="2024-06-01",
            ),
            SitePage(
                title="2024年秋季学期校历及放假安排",
                category="放假安排",
                url="https://www.xhsysu.edu.cn/tzgg/xiaoli",
                content=(
                    "广州新华学院2024年秋季学期校历安排:2024年9月1日正式开学,"
                    "9月2日至9月6日为教学第一周。2025年1月13日至2月16日为寒假,共5周。"
                    "国庆节放假时间为10月1日至10月7日,共7天,10月8日正常上课。"
                    "中秋节放假时间为9月17日一天。元旦假期为2025年1月1日一天。"
                    "2024-2025学年第二学期于2025年2月17日开学。具体放假调休安排以学校正式通知为准。"
                ),
                updated_at="2024-08-15",
            ),
            SitePage(
                title="关于2024年端午节放假安排的通知",
                category="放假安排",
                url="https://www.xhsysu.edu.cn/tzgg/duanwu",
                content=(
                    "关于2024年端午节放假安排的通知:根据国家法定节假日安排,"
                    "结合学校实际情况,2024年端午节放假时间为6月8日至6月10日,共3天。"
                    "6月10日(周一)为端午节法定假日,6月11日(周二)正常上班上课。"
                    "放假期间,请各单位做好值班安排和安全保卫工作,"
                    "全体师生注意出行安全,注意防暑防汛。"
                ),
                updated_at="2024-05-30",
            ),
            SitePage(
                title="2024-2025学年第一学期期末考试安排",
                category="考试安排",
                url="https://jw.xhsysu.edu.cn/kaoshi",
                content=(
                    "广州新华学院2024-2025学年第一学期期末考试安排:考试时间定为"
                    "2025年1月6日至1月10日,每天安排2个考试时段,上午9:00-11:00,"
                    "下午14:30-16:30。公共基础课考试由教务处统一排考,"
                    "专业课考试由各学院自行组织安排。考生须携带学生证和身份证参加考试,"
                    "提前15分钟进入考场,迟到30分钟者不得入场。"
                    "考试违纪作弊将按《学生违纪处分规定》处理。"
                    "考试成绩将于2025年1月20日前公布,学生可通过教务管理系统查询。"
                ),
                updated_at="2024-12-01",
            ),
            SitePage(
                title="关于开展2024年下半年大学生英语四六级考试报名的通知",
                category="教务通知",
                url="https://jw.xhsysu.edu.cn/siji",
                content=(
                    "关于开展2024年下半年全国大学英语四、六级考试报名的通知:"
                    "报名时间为2024年9月10日至9月20日。报名对象为在校本科生和研究生。"
                    "报名方式:登录教务管理系统,进入考试报名模块,选择CET-4或CET-6进行报名,"
                    "并在线完成缴费,四级报名费为30元,六级报名费为35元。"
                    "考试时间为2024年12月14日,四级上午9:00开始,六级下午15:00开始。"
                    "请同学们在规定时间内完成报名,逾期不予补报。"
                ),
                updated_at="2024-09-05",
            ),
            SitePage(
                title="关于2024年秋季学期选课工作的通知",
                category="教务通知",
                url="https://jw.xhsysu.edu.cn/xuanke",
                content=(
                    "关于2024年秋季学期选课工作的通知:2024年秋季学期选课分为三个阶段,"
                    "第一阶段预选时间为2024年8月26日至8月30日,第二阶段正选时间为"
                    "2024年9月2日至9月6日,第三阶段补退选时间为开学后第一周。"
                    "选课操作通过教务管理系统进行,学生需使用学号和校园网账号登录。"
                    "选课前请认真阅读本专业培养方案,合理规划学分。"
                    "公共选修课每人每学期选课上限为4学分。"
                ),
                updated_at="2024-08-20",
            ),
            SitePage(
                title="学校联系方式",
                category="学校概况",
                url="https://www.xhsysu.edu.cn/xxgk/lianxi",
                content=(
                    "广州新华学院联系方式:学校地址为广州市大学城学府路1号,邮编510000;"
                    "招生办公室电话020-12345678,咨询邮箱zsb@gzxh.edu.cn;"
                    "教务处电话020-87654321,邮箱jwc@gzxh.edu.cn;"
                    "学校办公室电话020-11112222。学校官网网址为 www.xhsysu.edu.cn。"
                    "来访可乘地铁3号线至大学城站,或乘坐公交B10路、B12路到达学校北门。"
                ),
                updated_at="2024-02-01",
            ),
            SitePage(
                title="2024年暑假放假及假期安全提示",
                category="放假安排",
                url="https://www.xhsysu.edu.cn/tzgg/shujia",
                content=(
                    "广州新华学院2024年暑假安排:2024年7月8日至8月30日为暑假假期,"
                    "暑假期间学生食堂、图书馆开放时间为周一至周五9:00-17:00。"
                    "离校前请关闭宿舍电源、锁好门窗,贵重物品随身携带或存放至宿舍管理员处保管。"
                    "暑假期间注意交通安全、防溺水、防电信诈骗,实习兼职的同学注意甄别招聘信息。"
                    "下学期开学报到时间为8月31日至9月1日,9月2日正式上课。"
                ),
                updated_at="2024-06-25",
            ),
        ]