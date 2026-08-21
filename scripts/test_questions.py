# -*- coding: utf-8 -*-
"""
线上问答测试:向运行中的服务发送一批校园问题,校验回答模式与拒答兜底。

前提: 服务已启动 (python main.py)
用法: python scripts/test_questions.py [--base http://127.0.0.1:8000]
"""
from __future__ import annotations

import argparse
import sys

import httpx

CASES = [
    ("广州新华学院2026年招生有哪些专业?", {"mode": "rag"}),
    ("新华讲坛是什么", {"mode": "rag"}),
    ("计算机科学与技术专业介绍", {"mode": "rag"}),
    ("三下乡社会实践活动", {"mode": "rag"}),
    ("广州新华学院2026年普通专升本招生计划公布", {"mode": "rag"}),
    ("2027年学校食堂招标价格是多少?", {"mode": "refuse"}),  # 应拒答
    ("校长的手机号是多少?", {"mode": "refuse"}),  # 应拒答
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    url = f"{args.base}/api/chat"
    passed = 0
    with httpx.Client(base_url=args.base, timeout=60) as client:
        for q, expect in CASES:
            try:
                r = client.post("/api/chat", json={"question": q})
                r.raise_for_status()
                data = r.json()
            except Exception as e:  # noqa: BLE001
                print(f"[FAIL] {q[:30]} -> 请求异常: {e}")
                continue

            ok = data.get("mode") == expect["mode"]
            passed += ok
            mark = "PASS" if ok else "FAIL"
            print(
                f"[{mark}] Q: {q[:40]}  mode={data.get('mode')} "
                f"({data.get('elapsed_ms')}ms) sources={len(data.get('sources', []))}"
            )
            if not ok:
                print(f"       期望 mode={expect['mode']},实际 {data.get('mode')}")
                print(f"       回答预览: {data.get('answer', '')[:100]}")

    print(f"\n结果: {passed}/{len(CASES)} 通过")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())