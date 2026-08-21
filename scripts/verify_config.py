# -*- coding: utf-8 -*-
"""验证 .env 配置是否能被正确读取"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import Config

ok = True
key = Config.DEEPSEEK_API_KEY
if not key or "你的key" in key:
    print("[FAIL] DEEPSEEK_API_KEY 未配置或仍是模板值")
    ok = False
else:
    print(f"[OK] DEEPSEEK_API_KEY 前8位: {key[:8]}...")

print(f"[{'OK' if Config.DEMO_MODE == False else 'WARN'}] DEMO_MODE={Config.DEMO_MODE}")
print(f"[OK] EMBED_BACKEND={Config.EMBED_BACKEND}")
print(f"[OK] llm_ready={Config.llm_ready()}")

sys.exit(0 if ok else 1)
