# -*- coding: utf-8 -*-
"""
Playwright 录屏测试：启动服务 → 无头浏览器提问两个问题 → 保存录屏。
"""
import subprocess
import time
import sys
import shutil
from playwright.sync_api import sync_playwright

PORT = 8000
URL = f"http://127.0.0.1:{PORT}"
VIDEO_PATH = "test_recording.webm"
TIMEOUT = 120000

def main():
    server = subprocess.Popen(
        [sys.executable, "-u", "main.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("等待服务启动...", flush=True)
    time.sleep(10)  # BGE 模型加载 + chromadb

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1280, "height": 800},
                record_video_dir=".",
                record_video_size={"width": 1280, "height": 800},
            )
            page = context.new_page()
            page.goto(URL, wait_until="networkidle", timeout=30000)
            print(f"页面已打开: {URL}", flush=True)
            time.sleep(2)

            questions = [
                "广州新华学院什么时候放暑假？",
                "计算机科学与技术专业有哪些课程？",
            ]

            for i, q in enumerate(questions, 1):
                print(f"\n--- 问题 {i}: {q} ---", flush=True)
                page.locator("#question").fill(q)
                time.sleep(0.5)
                page.locator("#send-btn").click()
                print(f"已发送问题 {i}", flush=True)

                try:
                    page.wait_for_selector(
                        ".msg.bot .meta",
                        timeout=TIMEOUT,
                        state="attached",
                    )
                    print(f"问题 {i} 回答完成", flush=True)
                except Exception:
                    print(f"问题 {i} 等待超时，继续下一个", flush=True)

                time.sleep(2)

            video_path = page.video.path()
            context.close()
            browser.close()

            if video_path:
                shutil.move(video_path, VIDEO_PATH)
                print(f"\n录屏已保存: {VIDEO_PATH}", flush=True)

    finally:
        server.terminate()
        server.wait(timeout=10)
        print("服务已停止", flush=True)

if __name__ == "__main__":
    main()
