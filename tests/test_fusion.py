# -*- coding: utf-8 -*-
"""RRF 融合测试。"""
from app.fusion import reciprocal_rank_fusion


def test_rrf_known_values():
    """手算验证:两路排序的融合分数与顺序。"""
    list_a = [("a", 1.0), ("b", 0.8), ("c", 0.6)]
    list_b = [("b", 1.0), ("d", 0.5)]
    out = reciprocal_rank_fusion(list_a, list_b, k=60)
    ranked = [doc for doc, _ in out]
    # a:1/61  b:1/61+1/62  c:1/63  d:1/62 → b > a > d > c
    assert ranked == ["b", "a", "d", "c"]
    scores = dict(out)
    assert abs(scores["b"] - (1 / 61 + 1 / 62)) < 1e-9
    assert abs(scores["a"] - (1 / 61)) < 1e-9
    assert abs(scores["d"] - (1 / 62)) < 1e-9


def test_rrf_k_smaller_amplifies_rank():
    list_a = [("a", 1.0), ("b", 0.9)]
    out = reciprocal_rank_fusion(list_a, k=1)
    scores = dict(out)
    assert abs(scores["a"] - 0.5) < 1e-9
    assert abs(scores["b"] - 1 / 3) < 1e-9


def test_single_list_preserves_order():
    a = [("x", 1.0), ("y", 0.5), ("z", 0.1)]
    out = reciprocal_rank_fusion(a)
    assert [d for d, _ in out] == ["x", "y", "z"]


def test_top_n_truncates():
    a = [("x", 1.0), ("y", 0.5), ("z", 0.1)]
    out = reciprocal_rank_fusion(a, top_n=2)
    assert len(out) == 2


def test_empty_inputs():
    assert reciprocal_rank_fusion() == []
    assert reciprocal_rank_fusion([], []) == []
