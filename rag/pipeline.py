"""检索流水线：改写 → 双路召回 → RRF 融合 → 重排 → 压缩 → 作答。

每一步的中间结果都写入 trace（dict，可直接 json 序列化落盘），
答错时可回放定位是哪一环出了问题。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .answer import Answer, compose_answer
from .bm25 import BM25Index
from .chunking import Chunk, load_chunks
from .compress import compress_context
from .embeddings import HashingEmbedder, cosine
from .rerank import RerankedChunk, rerank, rrf_fuse
from .rewrite import rewrite_query

# 拒答阈值：由评测集置信度分布标定（见 results/eval_report.md 的
# 「置信度分布」一节：可答题最低 0.4355、不可答题最高 0.3049，
# 阈值取间隔中点附近的 0.37）。改文档/同义词表后应重跑 eval 复核。
CONFIDENCE_THRESHOLD = 0.37


@dataclass
class PipelineConfig:
    """消融开关：评测时逐个关掉组件看指标变化。"""

    use_rewrite: bool = True
    use_vector: bool = True
    use_bm25: bool = True
    use_rerank: bool = True
    top_k: int = 10
    threshold: float = CONFIDENCE_THRESHOLD


@dataclass
class AskResult:
    """一次问答的完整结果（答案 + 排名 + trace）。"""

    answer: Answer
    ranked: list[RerankedChunk]
    confidence: float
    trace: dict = field(default_factory=dict)


class KnowledgeBase:
    """内存知识库：chunks + BM25 索引 + 哈希向量索引。"""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.embedder = HashingEmbedder()
        self.vectors = [self.embedder.embed(c.index_text) for c in chunks]
        self.by_id = {c.chunk_id: c for c in chunks}

    @classmethod
    def from_docs_dir(cls, docs_dir: Path) -> "KnowledgeBase":
        """从 Markdown 文档目录构建。"""
        return cls(load_chunks(docs_dir))

    def vector_search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """向量路召回：余弦相似度降序。"""
        qvec = self.embedder.embed(query)
        scored = [
            (chunk, cosine(qvec, vec)) for chunk, vec in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k]

    def ask(self, question: str, config: PipelineConfig | None = None) -> AskResult:
        """执行完整流水线并返回带 trace 的结果。"""
        cfg = config or PipelineConfig()
        rewrite = rewrite_query(question) if cfg.use_rewrite else None
        retrieval_query = rewrite.expanded_query if rewrite else question
        sub_questions = rewrite.sub_questions if rewrite else [question]

        # 双路召回（主查询）；子问题多于一个时各自再召回一轮参与融合
        queries = [retrieval_query]
        if cfg.use_rewrite and len(sub_questions) > 1:
            queries += [rewrite_query(sq).expanded_query for sq in sub_questions]

        vector_rankings: list[list[tuple[Chunk, float]]] = []
        bm25_rankings: list[list[tuple[Chunk, float]]] = []
        for q in queries:
            if cfg.use_vector:
                vector_rankings.append(self.vector_search(q, cfg.top_k))
            if cfg.use_bm25:
                bm25_rankings.append(self.bm25.search(q, cfg.top_k))

        fused = rrf_fuse(vector_rankings + bm25_rankings)
        ranked = rerank(retrieval_query, fused, use_rerank=cfg.use_rerank)
        confidence = ranked[0].rerank_score if ranked else 0.0
        # 压缩选句用原始问题打分：扩展词只服务召回，避免稀释选句
        context = compress_context(question, ranked, idf=self.bm25.idf)
        answer = compose_answer(
            context,
            confidence,
            cfg.threshold,
            multi_topic=len(sub_questions) > 1,
            max_sentences=min(3, len(sub_questions)) if len(sub_questions) > 1 else 3,
        )

        trace = {
            "question": question,
            "rewrite": {
                "enabled": cfg.use_rewrite,
                "expansions": rewrite.expansions if rewrite else {},
                "expanded_query": retrieval_query,
                "sub_questions": sub_questions,
            },
            "vector_topk": [
                {"chunk_id": c.chunk_id, "score": round(s, 6)}
                for c, s in (vector_rankings[0] if vector_rankings else [])
            ],
            "bm25_topk": [
                {"chunk_id": c.chunk_id, "score": round(s, 6)}
                for c, s in (bm25_rankings[0] if bm25_rankings else [])
            ],
            "rrf_ranking": [
                {"chunk_id": c.chunk_id, "rrf_score": round(s, 6)} for c, s in fused
            ],
            "reranked": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "section_title": r.chunk.section_title,
                    "rrf_score": round(r.rrf_score, 6),
                    "rerank_score": round(r.rerank_score, 6),
                    "features": {k: round(v, 6) for k, v in r.features.items()},
                }
                for r in ranked
            ],
            "compressed_context": [
                {"text": s.text, "chunk_id": s.chunk_id, "score": round(s.score, 6)}
                for s in context
            ],
            "confidence": round(confidence, 6),
            "threshold": cfg.threshold,
            "refused": answer.refused,
            "answer": answer.text,
            "citations": answer.citations,
        }
        return AskResult(answer=answer, ranked=ranked, confidence=confidence, trace=trace)
