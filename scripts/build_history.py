# -*- coding: utf-8 -*-
"""把已落盘的 pages_*.json 中的 URL 写入 scrape_history.json，实现增量去重。"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import Config

PROCESSED = Config.PROCESSED_DIR
HIST = Config.PROCESSED_DIR.parent / "scrape_history.json"


def main() -> int:
    jsons = sorted(PROCESSED.glob("pages_*.json"))
    if not jsons:
        print("[错误] 无 pages_*.json 落盘文件")
        return 1
    urls = set()
    for f in jsons:
        try:
            pages = json.loads(f.read_text(encoding="utf-8"))
            for p in pages:
                url = p.get("url", "")
                if url:
                    urls.add(url)
        except Exception as e:
            print(f"[跳过] {f.name}: {e}")
    HIST.write_text(
        json.dumps({"urls": sorted(urls), "count": len(urls)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已写入 {len(urls)} 个已抓取 URL -> {HIST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
