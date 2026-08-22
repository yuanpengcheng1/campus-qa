# -*- coding: utf-8 -*-
import app.routers.deps as deps


def test_stats_reports_embedder(kb_setup, client):
    kb, emb, _ = kb_setup
    r = client.get("/api/kb/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["embedder"] == emb.name
    assert body["dimension"] == emb.dimension
    assert body["warning"] == ""  # 已构建、记录一致


class _FakeEmb:
    name = "fake-embedder"
    dimension = 999


def test_stats_warning_on_mismatch(kb_setup, client, monkeypatch):
    monkeypatch.setattr(deps, "embedder_instance", lambda: _FakeEmb())
    r = client.get("/api/kb/stats")
    body = r.json()
    assert "warning" in body
    assert body["warning"] != ""


def test_chat_stream_returns_sse_events(client):
    r = client.post(
        "/api/chat/stream",
        json={"question": "广州新华学院的简介是什么？", "history": []},
    )
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    body = r.text
    assert "data:" in body
    # 结束事件应为 {"done": true, ...}，容忍 JSON 键值间可能存在的空格
    import re
    assert re.search(r'"done"\s*:\s*true', body) is not None
    # 流式 done 事件应携带检索过程 trace
    assert '"trace"' in body


def test_chat_non_stream_returns_trace(client):
    r = client.post("/api/chat", json={"question": "广州新华学院的简介是什么？"})
    assert r.status_code == 200
    body = r.json()
    assert "trace" in body
    assert isinstance(body["trace"], dict)
