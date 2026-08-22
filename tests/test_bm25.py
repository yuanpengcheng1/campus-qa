# -*- coding: utf-8 -*-
"""BM25 稀疏检索器测试。"""
from app.bm25 import Bm25Index


def _demo_chunks():
    return [
        {"chunk_id": "c1", "content": "学校位于广州市天河区,校园环境优美,交通便利"},
        {"chunk_id": "c2", "content": "计算机科学与技术专业开设数据结构、操作系统等核心课程"},
        {"chunk_id": "c3", "content": "招生办公室电话 020-12345678,欢迎考生来电咨询"},
    ]


def test_build_and_search_top_n():
    idx = Bm25Index()
    idx.build(_demo_chunks())
    assert idx.doc_count == 3
    # 查询词覆盖三篇文档(学校/课程/招生),验证 top_n 截断与排序
    hits = idx.search("学校 课程 招生", top_n=2)
    assert len(hits) == 2
    # 分数降序
    assert hits[0][1] >= hits[1][1]


def test_search_matches_specific_terms():
    idx = Bm25Index()
    idx.build(_demo_chunks())
    hits = idx.search("招生办公室电话", top_n=3)
    assert hits[0][0] == "c3"


def test_empty_index_returns_empty():
    idx = Bm25Index()
    assert idx.empty
    assert idx.search("任何问题") == []


def test_save_load_roundtrip(tmp_path):
    idx = Bm25Index()
    idx.build(_demo_chunks())
    p = tmp_path / "bm25.pkl"
    idx.save(p)
    loaded = Bm25Index.load(p)
    assert loaded.doc_count == 3
    hits = loaded.search("招生简章电话", top_n=1)
    assert hits[0][0] == "c3"


def test_load_missing_file_returns_empty():
    idx = Bm25Index.load("不存在的路径.pkl")
    assert idx.empty
