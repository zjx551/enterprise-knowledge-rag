"""抽取式作答：逐句引用，置信度不足则拒答，绝不外推。

答案句子全部摘自压缩上下文原文，每句后附 ``[chunk_id]`` 引用，
因此「忠实度」可被机械核查（引用覆盖率 + 关键词包含）。
置信度低于阈值时返回固定的「未收录」拒答并提示转人工。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .compress import ContextSentence

REFUSAL_TEXT = "未收录：知识库中没有找到与该问题相关的内容，无法基于现有制度文档回答。建议转人工处理（联系对应部门或服务台确认），请勿依据猜测执行。"


@dataclass
class Answer:
    """一次作答结果。"""

    text: str
    citations: list[str] = field(default_factory=list)
    refused: bool = False
    sentences: list[dict[str, str]] = field(default_factory=list)


def compose_answer(
    context: list[ContextSentence],
    confidence: float,
    threshold: float,
    *,
    max_sentences: int = 3,
    multi_topic: bool = False,
) -> Answer:
    """置信度达标则摘句作答，否则拒答。

    单问题优先用 Top1 chunk 的高分句保证聚焦；复合问题
    （子问题分解 >1）则每个 chunk 取最佳一句，覆盖各子问题。
    """
    if confidence < threshold or not context:
        return Answer(text=REFUSAL_TEXT, citations=[], refused=True, sentences=[])
    top_chunk = context[0].chunk_id
    ranked = sorted(context, key=lambda s: -s.score)
    picked: list[ContextSentence] = []
    if multi_topic:
        seen_chunks: set[str] = set()
        for sentence in ranked:
            if sentence.chunk_id not in seen_chunks:
                picked.append(sentence)
                seen_chunks.add(sentence.chunk_id)
            if len(picked) >= max_sentences:
                break
    else:
        for sentence in ranked:
            if sentence.chunk_id == top_chunk and len(picked) < max_sentences:
                picked.append(sentence)
        for sentence in ranked:
            if len(picked) >= max_sentences:
                break
            if sentence not in picked:
                picked.append(sentence)
    # 按上下文阅读顺序（chunk 名次 + 原文位置）输出，而非分数顺序
    order = {id(s): i for i, s in enumerate(context)}
    picked.sort(key=lambda s: order[id(s)])
    sentences = [
        {"text": s.text, "citation": s.chunk_id} for s in picked[:max_sentences]
    ]
    text = "".join(f"{s['text']}[{s['citation']}]" for s in sentences)
    citations = sorted({s["citation"] for s in sentences})
    return Answer(text=text, citations=citations, refused=False, sentences=sentences)
