# -*- coding: utf-8 -*-
from app.llm import trim_history


def test_trim_history_keeps_recent():
    def turn(i):
        return {"role": "user", "content": f"问题{i}"}

    h = [turn(i) for i in range(12)]
    out = trim_history(h, max_turns=8)
    assert len(out) == 8
    assert out[-1]["content"] == "问题11"


def test_trim_history_respects_chars():
    def t(c):
        return {"role": "user", "content": c}

    h = [t("x" * 1200), t("y" * 1200)]
    out = trim_history(h, max_turns=8, max_chars=2000)
    assert len(out) >= 1
    assert sum(len(x["content"]) for x in out) <= 2000 + 1200
