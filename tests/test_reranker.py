# -*- coding: utf-8 -*-
"""本地重排器(LocalReranker)测试:降级链与重排逻辑。"""
from app.config import Config
from app.reranker import LocalReranker


def _cands():
    return [
        {"doc_id": "a", "title": "招生简章", "text": "2024 年招生专业及计划"},
        {"doc_id": "b", "title": "放假通知", "text": "暑假时间安排"},
        {"doc_id": "c", "title": "课程介绍", "text": "数据结构课程大纲"},
    ]


def test_disabled_when_flag_off():
    rr = LocalReranker(enabled=False, model_path="任意路径")
    cands = _cands()
    ranked, mode = rr.rerank("q", cands)
    assert mode == "disabled"
    assert ranked == cands  # 原顺序返回


def test_skip_when_no_model_path(monkeypatch):
    monkeypatch.setattr(Config, "RERANK_LOCAL_PATH", "")
    rr = LocalReranker(enabled=True, model_path="")
    cands = _cands()
    ranked, mode = rr.rerank("q", cands)
    assert mode == "skipped_no_model"
    assert ranked == cands  # 原顺序返回,不中断


def test_rerank_reorders_with_mock_scores(monkeypatch):
    rr = LocalReranker(enabled=True, model_path=".")
    monkeypatch.setattr(rr, "_ensure_loaded", lambda: True)

    def fake_score_batch(query, passages):
        # 让第 2 项(放假通知)分数最高,第 1 项最低
        return [0.2, 0.9, 0.6]

    monkeypatch.setattr(rr, "_score_batch", fake_score_batch)
    ranked, mode = rr.rerank("q", _cands())
    assert mode == "local"
    assert [c["doc_id"] for c in ranked] == ["b", "c", "a"]
    assert ranked[0]["score_rerank"] == 0.9
    assert ranked[2]["score_rerank"] == 0.2


def test_inference_error_falls_back(monkeypatch):
    rr = LocalReranker(enabled=True, model_path=".")
    monkeypatch.setattr(rr, "_ensure_loaded", lambda: True)

    def boom(query, passages):
        raise RuntimeError("推理失败")

    monkeypatch.setattr(rr, "_score_batch", boom)
    cands = _cands()
    ranked, mode = rr.rerank("q", cands)
    assert mode == "skipped_error"
    assert ranked == cands  # 原顺序返回,不中断


def test_empty_candidates():
    rr = LocalReranker(enabled=True, model_path=".")
    ranked, mode = rr.rerank("q", [])
    assert mode == "skipped_no_model" or ranked == []
