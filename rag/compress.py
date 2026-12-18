"""上下文压缩：在字符预算内挑选最相关的句子，保留引用。

解决「召回冗余塞满窗口」：Top-K chunk 全文拼进上下文既费窗口
又引入噪声。压缩按句子与查询的 token 重叠打分贪心选取，
每句保留所属 chunk_id，压缩后引用关系不丢失。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .rerank import RerankedChunk
from .tokenize import content_tokens, tokenize

_SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；]?")


def split_sentences(text: str) -> list[str]:
    """按中文句末标点切句。"""
    return [s.strip() for s in _SENTENCE_RE.findall(text) if len(s.strip()) >= 4]


@dataclass
class ContextSentence:
    """压缩后上下文中的一句，带引用来源。"""

    text: str
    chunk_id: str
    score: float


def compress_context(
    query: str,
    ranked: list[RerankedChunk],
    *,
    budget_chars: int = 700,
    top_chunks: int = 3,
    idf: dict[str, float] | None = None,
) -> list[ContextSentence]:
    """从前 ``top_chunks`` 个 chunk 中按相关性选句，控制总长 ≤ 预算。

    句子分数 = 命中 token 的 IDF 之和 / sqrt(句长) + chunk 名次奖励：
    稀有词（年假）比常见词（工资）更能定位答案句；除以 sqrt(句长)
    避免长句靠堆词取胜，名次奖励让 Top1 chunk 的句子优先入选。
    """
    query_tokens = set(content_tokens(query))
    candidates: list[tuple[float, int, int, ContextSentence]] = []
    for rank, item in enumerate(ranked[:top_chunks]):
        rank_bonus = 0.5 / (rank + 1)
        for pos, sentence in enumerate(split_sentences(item.chunk.text)):
            hits = query_tokens & set(tokenize(sentence))
            hit_score = sum((idf or {}).get(tok, 1.0) for tok in hits)
            score = hit_score / max(len(sentence), 1) ** 0.5 + rank_bonus
            candidates.append(
                (score, rank, pos, ContextSentence(sentence, item.chunk.chunk_id, score))
            )
    candidates.sort(key=lambda item: -item[0])
    chosen: list[tuple[int, int, ContextSentence]] = []
    used = 0
    for _score, rank, pos, sentence in candidates:
        if used + len(sentence.text) > budget_chars and chosen:
            continue
        chosen.append((rank, pos, sentence))
        used += len(sentence.text)
        if used >= budget_chars:
            break
    # 恢复阅读顺序：先按 chunk 名次，再按句在原文中的位置
    chosen.sort(key=lambda item: (item[0], item[1]))
    return [sentence for _rank, _pos, sentence in chosen]
