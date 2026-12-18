"""中文分词（无第三方依赖版）。

策略：英文/数字按词切分；连续汉字切为重叠二元组（bigram），
单字汉字保留为 unigram。二元组是无词典中文检索的常用近似：
「年假天数」→ 年假/假天/天数，查询与文档只要共享词组即可命中。
停用二元组（疑问词、虚词组合）被过滤，避免稀释 BM25 与覆盖率。
"""

from __future__ import annotations

import re

_ASCII_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?|%")
_HAN_RUN = re.compile(r"[一-鿿]+")

STOP_TOKENS: frozenset[str] = frozenset(
    {
        "请问", "多少", "什么", "怎么", "如何", "是否", "可以", "一下",
        "需要", "一般", "分别", "呢", "吗", "的", "了", "是", "在",
        "和", "与", "或", "也", "还", "要", "能", "会", "有", "我",
        "你", "他", "这", "那", "个", "些", "时", "后", "前", "内",
        "上", "下", "中", "为", "对", "把", "被", "让", "给", "到",
        "从", "以", "及", "等", "之", "于", "其", "而", "但", "若",
        "怎样", "哪", "谁", "几", "多久", "时候", "为什么",
    }
)


def tokenize(text: str) -> list[str]:
    """把文本切为检索 token 列表（保留重复，供词频统计）。"""
    lowered = text.lower()
    tokens: list[str] = []
    # 按出现顺序混合处理英文词与汉字串
    pos = 0
    for match in re.finditer(r"[a-z0-9]+(?:\.[0-9]+)?%?|[一-鿿]+", lowered):
        chunk = match.group(0)
        if _HAN_RUN.fullmatch(chunk):
            if len(chunk) == 1:
                tokens.append(chunk)
            else:
                tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
        else:
            tokens.append(chunk)
        pos = match.end()
    _ = pos
    return [t for t in tokens if t not in STOP_TOKENS]


def content_tokens(text: str) -> list[str]:
    """去重后的内容 token（保持首次出现顺序），用于覆盖率计算。"""
    seen: dict[str, None] = {}
    for tok in tokenize(text):
        seen.setdefault(tok, None)
    return list(seen)
