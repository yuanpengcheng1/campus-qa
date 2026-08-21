# -*- coding: utf-8 -*-
"""
Playwright 录屏测试：已启动服务(8000) → 无头浏览器提问两个问题 → 录屏约 60 秒。
顺带验证复制按钮"已复制 → 1.5s 恢复"逻辑。
"""
import time

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8000"
VIDEO_PATH = "test_recording_1min.webm"
TIMEOUT = 120000
DURATION = 60  # 目标录屏秒数

QUESTIONS = [
    "广州新华学院什么时候放暑假？",
    "计算机科学与技术专业有哪些课程？",
]


def wait_answer_done(page, i):
    """等待 busy 开始(disabled=true)再解除(disabled=false)"""
    page.wait_for_function(
        "document.querySelector('#question').disabled === true",
        timeout=15000,
    )
    page.wait_for_function(
        "document.querySelector('#question').disabled === false",
        timeout=TIMEOUT,
    )
    print(f"问题 {i} 回答完成", flush=True)


def demo_copy_btn(page):
    """点击最新一条 bot 消息的复制按钮, 展示 已复制 -> 恢复"""
    bar = page.locator(".msg.bot .action-bar").last
    copy_btn = bar.locator(".act-btn").first
    copy_btn.click()
    time.sleep(2.5)  # 录下 已复制 状态与 1.5s 后的恢复


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        context.grant_permissions(["clipboard-write", "clipboard-read"], origin=URL)
        page = context.new_page()

        t0 = time.time()
        page.screencast.start(path=VIDEO_PATH)
        page.goto(URL, wait_until="networkidle", timeout=30000)
        print(f"页面已打开: {URL}", flush=True)
        time.sleep(2)

        for i, q in enumerate(QUESTIONS, 1):
            print(f"\n--- 问题 {i}: {q} (t={time.time()-t0:.1f}s) ---", flush=True)
            page.locator("#question").fill(q)
            time.sleep(0.5)
            page.locator("#send-btn").click()
            print(f"已发送问题 {i}", flush=True)
            try:
                wait_answer_done(page, i)
            except Exception as e:
                print(f"问题 {i} 等待超时/异常: {e}", flush=True)
            time.sleep(1)
            demo_copy_btn(page)

        el = time.time() - t0
        if el < DURATION:
            print(f"等待录屏满 {DURATION}s (已过 {el:.1f}s)...", flush=True)
            time.sleep(DURATION - el)

        page.screencast.stop()
        browser.close()
        print(f"\n录屏已保存: {VIDEO_PATH}, 总时长 {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
