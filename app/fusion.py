"""
RRF(Reciprocal Rank Fusion)融合。

把两路检索的排序结果(稀疏 BM25 / 稠密向量)融合为一个排序列表,
无需对分数做归一化,按"排名"加权,稳健且业界标准。

score(d) = Σ 1 / (k + rank_i(d)),k 为融合常数(默认 60)。
"""
from __future__ import annotations


def reciprocal_rank_fusion(
    *ranked_lists: list[tuple[str, float]],
    k: int = 60,
    top_n: int | None = None,
) -> list[tuple[str, float]]:
    """
    融合多路 (doc_id, score) 排序列表。

    - ranked_lists:每路按分数降序排列的 [(doc_id, score), ...];
    - k:RRF 常数,越小排名靠前的文档权重越大;
    - top_n:返回条数上限(None 返回全部)。
    """
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:top_n] if top_n else ranked
