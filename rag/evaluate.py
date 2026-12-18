"""离线评测：检索 / 拒答 / 忠实度分开评估 + 组件消融。

指标定义：
- Top1 / Top3 / Recall@5：gold chunk 是否排在第 1 / 前 3 / 前 5
  （单 gold 时 Recall@k 与命中率相同，仍按定义计算）。
- 拒答准确率：不可答题中被正确判为「未收录」的比例。
- 忠实度（与召回率分开）：引用覆盖率 = 带引用的答案句 / 答案句总数；
  关键词包含率 = 被引用 chunk 原文包含全部标注关键词的题 / 可答题。
- 消融：逐个关掉改写 / 向量路 / BM25 路 / 重排，报告同一组指标。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .pipeline import KnowledgeBase, PipelineConfig

ABLATIONS: dict[str, PipelineConfig] = {
    "full（完整流水线）": PipelineConfig(),
    "no_rewrite（关改写）": PipelineConfig(use_rewrite=False),
    "bm25_only（仅 BM25）": PipelineConfig(use_vector=False),
    "vector_only（仅向量）": PipelineConfig(use_bm25=False),
    "no_rerank（关重排）": PipelineConfig(use_rerank=False),
}


@dataclass
class EvalQuestion:
    """一条标注问题。"""

    qid: str
    question: str
    answerable: bool
    gold_chunk: str | None
    keywords: list[str]


def load_questions(path: Path) -> list[EvalQuestion]:
    """读取标注集 JSON。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalQuestion(
            qid=item["id"],
            question=item["question"],
            answerable=bool(item["answerable"]),
            gold_chunk=item.get("gold_chunk"),
            keywords=list(item.get("keywords", [])),
        )
        for item in data["questions"]
    ]


def evaluate_config(
    kb: KnowledgeBase, questions: list[EvalQuestion], config: PipelineConfig
) -> dict:
    """用某个配置跑完整标注集，返回指标与逐题明细。"""
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    top1 = top3 = recall5 = 0
    cited_sentences = total_sentences = 0
    keyword_hits = 0
    refused_correct = 0
    details: list[dict] = []

    for q in questions:
        result = kb.ask(q.question, config)
        ranked_ids = [r.chunk.chunk_id for r in result.ranked]
        detail = {
            "id": q.qid,
            "question": q.question,
            "answerable": q.answerable,
            "gold_chunk": q.gold_chunk,
            "top1_chunk": ranked_ids[0] if ranked_ids else None,
            "confidence": round(result.confidence, 4),
            "refused": result.answer.refused,
        }
        if q.answerable:
            if ranked_ids[:1] == [q.gold_chunk]:
                top1 += 1
            if q.gold_chunk in ranked_ids[:3]:
                top3 += 1
            if q.gold_chunk in ranked_ids[:5]:
                recall5 += 1
            sentences = result.answer.sentences
            total_sentences += len(sentences)
            cited_sentences += sum(1 for s in sentences if s.get("citation"))
            cited_text = " ".join(
                kb.by_id[cid].text for cid in result.answer.citations if cid in kb.by_id
            )
            if q.keywords and all(kw in cited_text for kw in q.keywords):
                keyword_hits += 1
            detail["top1_correct"] = ranked_ids[:1] == [q.gold_chunk]
        else:
            if result.answer.refused:
                refused_correct += 1
            detail["refusal_correct"] = result.answer.refused
        details.append(detail)

    n_ans = len(answerable) or 1
    n_un = len(unanswerable) or 1
    return {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "top1": top1,
        "top3": top3,
        "recall_at_5": recall5,
        "top1_rate": top1 / n_ans,
        "top3_rate": top3 / n_ans,
        "recall_at_5_rate": recall5 / n_ans,
        "refusal_correct": refused_correct,
        "refusal_rate": refused_correct / n_un,
        "citation_coverage": (cited_sentences / total_sentences)
        if total_sentences
        else 0.0,
        "keyword_containment": keyword_hits / n_ans,
        "keyword_hits": keyword_hits,
        "details": details,
    }


def run_evaluation(kb: KnowledgeBase, questions: list[EvalQuestion]) -> dict:
    """跑完整流水线 + 全部消融，汇总置信度分布。"""
    results = {
        name: evaluate_config(kb, questions, cfg) for name, cfg in ABLATIONS.items()
    }
    full_details = next(iter(results.values()))["details"]
    ans_conf = [d["confidence"] for d in full_details if d["answerable"]]
    un_conf = [d["confidence"] for d in full_details if not d["answerable"]]
    return {
        "configs": results,
        "confidence_distribution": {
            "answerable_min": min(ans_conf) if ans_conf else None,
            "answerable_max": max(ans_conf) if ans_conf else None,
            "unanswerable_min": min(un_conf) if un_conf else None,
            "unanswerable_max": max(un_conf) if un_conf else None,
            "threshold": PipelineConfig().threshold,
        },
    }


def render_report(report: dict) -> str:
    """把评测结果渲染为 Markdown 报告（数字全部来自实测）。"""
    lines: list[str] = []
    lines.append("# 评测报告（离线实测，`python -m rag eval` 生成）")
    lines.append("")
    lines.append("## 主指标与消融")
    lines.append("")
    lines.append(
        "| 配置 | Top1 | Top3 | Recall@5 | 不可答拒答 | 引用覆盖率 | 关键词包含率 |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for name, m in report["configs"].items():
        lines.append(
            f"| {name} | {m['top1']}/{m['answerable']} | {m['top3']}/{m['answerable']} "
            f"| {m['recall_at_5']}/{m['answerable']} "
            f"| {m['refusal_correct']}/{m['unanswerable']} "
            f"| {m['citation_coverage']:.3f} | {m['keyword_containment']:.3f} |"
        )
    dist = report["confidence_distribution"]
    lines.append("")
    lines.append("## 置信度分布与拒答阈值")
    lines.append("")
    lines.append(
        f"- 可答题置信度：min={dist['answerable_min']:.4f}，max={dist['answerable_max']:.4f}"
    )
    lines.append(
        f"- 不可答题置信度：min={dist['unanswerable_min']:.4f}，max={dist['unanswerable_max']:.4f}"
    )
    lines.append(
        f"- 拒答阈值：{dist['threshold']}（取可答最低与不可答最高之间间隔的中部；"
        "间隔越宽阈值越不敏感，换文档后需重跑本评测复核）"
    )
    lines.append("")
    lines.append("## 逐题明细（完整流水线）")
    lines.append("")
    lines.append("| id | 问题 | gold | Top1 | 置信度 | 拒答 | 判定 |")
    lines.append("|---|---|---|---|---|---|---|")
    full = next(iter(report["configs"].values()))
    for d in full["details"]:
        if d["answerable"]:
            verdict = "Top1 正确" if d.get("top1_correct") else "Top1 错误"
        else:
            verdict = "拒答正确" if d.get("refusal_correct") else "应拒未拒"
        lines.append(
            f"| {d['id']} | {d['question']} | {d['gold_chunk'] or '—'} "
            f"| {d['top1_chunk'] or '—'} | {d['confidence']:.4f} "
            f"| {'是' if d['refused'] else '否'} | {verdict} |"
        )
    lines.append("")
    return "\n".join(lines)
