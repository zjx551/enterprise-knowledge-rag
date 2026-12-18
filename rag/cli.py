"""命令行入口：ask / search / eval。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate import load_questions, render_report, run_evaluation
from .pipeline import KnowledgeBase

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = ROOT / "data" / "docs"
DEFAULT_QUESTIONS = ROOT / "data" / "eval" / "questions.json"
DEFAULT_RESULTS = ROOT / "results"


def _kb(args: argparse.Namespace) -> KnowledgeBase:
    return KnowledgeBase.from_docs_dir(Path(args.docs))


def cmd_ask(args: argparse.Namespace) -> int:
    """问答：打印答案与引用；--trace 打印/保存完整检索链路。"""
    result = _kb(args).ask(args.question)
    print(result.answer.text)
    if result.answer.citations:
        print("引用：" + "、".join(f"[{c}]" for c in result.answer.citations))
    print(f"置信度：{result.confidence:.4f}（阈值 {result.trace['threshold']}）")
    if args.trace:
        print(json.dumps(result.trace, ensure_ascii=False, indent=2))
    if args.trace_out:
        Path(args.trace_out).write_text(
            json.dumps(result.trace, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"trace 已保存：{args.trace_out}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """只检索不作答：打印重排后的 Top-K 及分数。"""
    result = _kb(args).ask(args.question)
    for rank, item in enumerate(result.ranked[: args.top_k], start=1):
        print(
            f"{rank}. [{item.chunk.chunk_id}] {item.chunk.section_title} "
            f"rerank={item.rerank_score:.4f} rrf={item.rrf_score:.4f}"
        )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """跑评测 + 消融，写 results/eval_report.md 与 eval_results.json。"""
    kb = _kb(args)
    questions = load_questions(Path(args.questions))
    report = run_evaluation(kb, questions)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_report(report)
    (out_dir / "eval_report.md").write_text(markdown, encoding="utf-8")
    (out_dir / "eval_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(markdown)
    print(f"报告已写入：{out_dir / 'eval_report.md'}")
    full = next(iter(report["configs"].values()))
    # CI 门禁：完整流水线必须 Top1 全对且不可答全拒
    if full["top1"] < full["answerable"] or full["refusal_correct"] < full["unanswerable"]:
        print("评测门禁未通过：Top1 或拒答未达标", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = argparse.ArgumentParser(prog="rag", description="企业知识库问答系统（RAG）")
    parser.add_argument("--docs", default=str(DEFAULT_DOCS), help="文档目录")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="提问并得到带引用答案")
    p_ask.add_argument("question")
    p_ask.add_argument("--trace", action="store_true", help="打印完整检索链路 JSON")
    p_ask.add_argument("--trace-out", default=None, help="把 trace 保存到文件")
    p_ask.set_defaults(func=cmd_ask)

    p_search = sub.add_parser("search", help="只看检索排名")
    p_search.add_argument("question")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.set_defaults(func=cmd_search)

    p_eval = sub.add_parser("eval", help="跑 21 题评测与消融")
    p_eval.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    p_eval.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
