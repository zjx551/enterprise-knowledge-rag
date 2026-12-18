"""BM25 关键词检索（Okapi BM25，k1=1.5, b=0.75）。"""

from __future__ import annotations

import math
from collections import Counter

from .chunking import Chunk
from .tokenize import tokenize


class BM25Index:
    """对 chunks 建倒排统计并打分。"""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = [tokenize(c.index_text) for c in chunks]
        self.doc_tf: list[Counter[str]] = [Counter(t) for t in self.doc_tokens]
        self.avg_len = (
            sum(len(t) for t in self.doc_tokens) / len(self.doc_tokens)
            if self.doc_tokens
            else 0.0
        )
        df: Counter[str] = Counter()
        for tf in self.doc_tf:
            df.update(tf.keys())
        n = len(chunks)
        # Robertson IDF（加 1 平滑，保证恒正）
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str], doc_idx: int) -> float:
        """单个文档的 BM25 分数。"""
        tf = self.doc_tf[doc_idx]
        doc_len = len(self.doc_tokens[doc_idx]) or 1
        total = 0.0
        for term in set(query_tokens):
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self.idf.get(term, 0.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * doc_len / self.avg_len)
            total += idf * freq * (self.k1 + 1.0) / denom
        return total

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """返回按 BM25 分数降序的 (chunk, score)，过滤零分。"""
        query_tokens = tokenize(query)
        scored = [
            (chunk, self.score(query_tokens, i))
            for i, chunk in enumerate(self.chunks)
        ]
        scored = [(c, s) for c, s in scored if s > 0]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k]
