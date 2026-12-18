"""RRF 融合 + 交叉特征重排。

RRF（Reciprocal Rank Fusion, k=60）只看名次不看分数量纲，
天然适配「向量余弦」与「BM25 分数」两路不可比的分数。

重排用可解释的交叉特征（真实系统里对应 cross-encoder 的位置）：
权重写死在此并在 README 说明，特征明细进 trace：
  - rrf_norm       0.30  融合名次强度（相对本批候选归一化）
  - coverage       0.35  查询内容 token 在 chunk 中的覆盖率
  - title_match    0.20  章节标题 token 被查询命中的比例
  - phrase_match   0.15  查询中最长连续片段出现在 chunk 中的程度
  - length_penalty -0.05 过长 chunk 的轻微惩罚（log 归一化）
重排分数同时作为「检索置信度」用于拒答判定（见 pipeline 阈值）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .chunking import Chunk
from .tokenize import content_tokens, tokenize

RRF_K = 60

WEIGHTS: dict[str, float] = {
    "rrf_norm": 0.30,
    "coverage": 0.35,
    "title_match": 0.20,
    "phrase_match": 0.15,
    "length_penalty": -0.05,
}


def rrf_fuse(
    rankings: list[list[tuple[Chunk, float]]], k: int = RRF_K
) -> list[tuple[Chunk, float]]:
    """多路排名融合：score = Σ 1/(k + rank)，rank 从 1 开始。"""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _score) in enumerate(ranking, start=1):
            by_id[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
    fused = [(by_id[cid], score) for cid, score in scores.items()]
    fused.sort(key=lambda item: (-item[1], item[0].chunk_id))
    return fused


@dataclass
class RerankedChunk:
    """重排后的候选及其特征明细。"""

    chunk: Chunk
    rrf_score: float
    rerank_score: float
    features: dict[str, float]


def _phrase_match(query: str, text: str) -> float:
    """查询汉字串与 chunk 的最长公共子串占查询长度的比例。"""
    han_q = "".join(ch for ch in query if "一" <= ch <= "鿿")
    if len(han_q) < 2:
        return 0.0
    best = 0
    for length in range(min(len(han_q), 12), 1, -1):
        if any(han_q[i : i + length] in text for i in range(len(han_q) - length + 1)):
            best = length
            break
    return best / len(han_q)


def rerank(
    query: str,
    fused: list[tuple[Chunk, float]],
    *,
    use_rerank: bool = True,
) -> list[RerankedChunk]:
    """计算交叉特征并（可选）按重排分数排序。

    ``use_rerank=False`` 时保持 RRF 顺序（消融用），但仍计算
    rerank_score 作为置信度，保证拒答判定口径一致。
    """
    query_tokens = set(content_tokens(query))
    max_rrf = max((s for _c, s in fused), default=0.0) or 1.0
    results: list[RerankedChunk] = []
    for chunk, rrf_score in fused:
        chunk_tokens = set(tokenize(chunk.index_text))
        coverage = (
            len(query_tokens & chunk_tokens) / len(query_tokens) if query_tokens else 0.0
        )
        title_tokens = set(tokenize(chunk.section_title))
        title_match = (
            len(query_tokens & title_tokens) / len(title_tokens) if title_tokens else 0.0
        )
        features = {
            "rrf_norm": rrf_score / max_rrf,
            "coverage": coverage,
            "title_match": title_match,
            "phrase_match": _phrase_match(query, chunk.index_text),
            "length_penalty": min(1.0, math.log10(max(len(chunk.text), 10)) / 3.0),
        }
        score = sum(WEIGHTS[name] * value for name, value in features.items())
        results.append(
            RerankedChunk(
                chunk=chunk, rrf_score=rrf_score, rerank_score=score, features=features
            )
        )
    if use_rerank:
        results.sort(key=lambda r: (-r.rerank_score, r.chunk.chunk_id))
    return results
