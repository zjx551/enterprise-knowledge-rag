"""单元测试（标准库 unittest，离线运行）。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

from rag.bm25 import BM25Index
from rag.chunking import chunk_markdown, load_chunks
from rag.embeddings import HashingEmbedder, cosine
from rag.evaluate import evaluate_config, load_questions
from rag.pipeline import KnowledgeBase, PipelineConfig
from rag.rerank import rrf_fuse
from rag.rewrite import decompose, expand_synonyms, rewrite_query
from rag.tokenize import content_tokens, tokenize

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"
QUESTIONS = ROOT / "data" / "eval" / "questions.json"


class TestTokenize(unittest.TestCase):
    def test_han_bigrams(self) -> None:
        self.assertIn("年假", tokenize("年假天数"))
        self.assertIn("假天", tokenize("年假天数"))

    def test_ascii_and_stopwords(self) -> None:
        tokens = tokenize("VPN 怎么连接？")
        self.assertIn("vpn", tokens)
        self.assertNotIn("怎么", tokens)

    def test_content_tokens_dedup(self) -> None:
        self.assertEqual(content_tokens("年假 年假"), ["年假"])


class TestChunking(unittest.TestCase):
    def test_stable_ids_and_titles(self) -> None:
        chunks = load_chunks(DOCS)
        self.assertEqual(len(chunks), 24)
        ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("attendance#02-年假", ids)

    def test_chunk_markdown(self) -> None:
        chunks = chunk_markdown("demo", "# 标题\n\n## 第一节\n正文。\n")
        self.assertEqual(chunks[0].chunk_id, "demo#01-第一节")
        self.assertEqual(chunks[0].doc_title, "标题")


class TestRewrite(unittest.TestCase):
    def test_synonym_expansion(self) -> None:
        expanded, expansions = expand_synonyms("带薪休假有多少天")
        self.assertIn("年假", expanded)
        self.assertEqual(expansions["带薪休假"], ["年假"])

    def test_decompose_compound(self) -> None:
        parts = decompose("年假有多少天，并且病假工资怎么发？")
        self.assertEqual(len(parts), 2)

    def test_decompose_single(self) -> None:
        self.assertEqual(decompose("年假有多少天？"), ["年假有多少天？"])

    def test_rewrite_result_trace_fields(self) -> None:
        result = rewrite_query("质保期是几年")
        self.assertIn("保修", result.expanded_query)


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.from_docs_dir(DOCS)

    def test_bm25_ranks_relevant_first(self) -> None:
        index = BM25Index(self.kb.chunks)
        top = index.search("年假 10 天", top_k=3)
        self.assertEqual(top[0][0].chunk_id, "attendance#02-年假")
        self.assertGreater(top[0][1], 0)

    def test_hashing_embedding_cosine(self) -> None:
        embedder = HashingEmbedder()
        same = cosine(embedder.embed("年假天数"), embedder.embed("年假天数"))
        diff = cosine(embedder.embed("年假天数"), embedder.embed("发票遗失"))
        self.assertAlmostEqual(same, 1.0, places=5)
        self.assertGreater(same, diff)

    def test_rrf_fusion(self) -> None:
        chunks = self.kb.chunks[:3]
        fused = rrf_fuse(
            [[(chunks[0], 9.0), (chunks[1], 1.0)], [(chunks[1], 5.0), (chunks[0], 4.0)]]
        )
        scores = {c.chunk_id: s for c, s in fused}
        # 两路都出现且名次互补 -> 分数相等（1/61+1/62）
        self.assertAlmostEqual(
            scores[chunks[0].chunk_id], scores[chunks[1].chunk_id], places=9
        )
        self.assertAlmostEqual(scores[chunks[0].chunk_id], 1 / 61 + 1 / 62, places=9)

    def test_ask_with_citation(self) -> None:
        result = self.kb.ask("入职满三年每年有多少天带薪休假？")
        self.assertFalse(result.answer.refused)
        self.assertEqual(result.ranked[0].chunk.chunk_id, "attendance#02-年假")
        self.assertTrue(result.answer.sentences)
        for sentence in result.answer.sentences:
            self.assertIn(f"[{sentence['citation']}]", result.answer.text)

    def test_refusal_unanswerable(self) -> None:
        result = self.kb.ask("公司食堂周五的菜单是什么？")
        self.assertTrue(result.answer.refused)
        self.assertIn("未收录", result.answer.text)
        self.assertIn("转人工", result.answer.text)
        self.assertEqual(result.answer.citations, [])

    def test_trace_completeness(self) -> None:
        trace = self.kb.ask("质保期是几年？").trace
        for key in (
            "question", "rewrite", "vector_topk", "bm25_topk", "rrf_ranking",
            "reranked", "compressed_context", "confidence", "threshold",
            "refused", "answer", "citations",
        ):
            self.assertIn(key, trace)
        self.assertIn("保修", trace["rewrite"]["expanded_query"])


class TestEvaluate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.from_docs_dir(DOCS)
        cls.questions = load_questions(QUESTIONS)

    def test_eval_set_shape(self) -> None:
        self.assertEqual(len(self.questions), 21)
        self.assertEqual(sum(q.answerable for q in self.questions), 17)
        self.assertEqual(sum(not q.answerable for q in self.questions), 4)
        for q in self.questions:
            if q.answerable:
                self.assertIn(q.gold_chunk, self.kb.by_id)

    def test_full_pipeline_metrics(self) -> None:
        metrics = evaluate_config(self.kb, self.questions, PipelineConfig())
        self.assertEqual(metrics["top1"], 17)
        self.assertEqual(metrics["refusal_correct"], 4)
        self.assertEqual(metrics["citation_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
