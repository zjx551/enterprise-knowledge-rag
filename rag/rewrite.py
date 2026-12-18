"""Query 改写：同义扩展 + 子问题分解。

解决「问法不同搜不到」：用户说「带薪休假 / 质保 / 登录凭证」，
制度文档写的是「年假 / 保修 / 密码」。同义词表把口语说法扩展为
文档用词后一并检索；改写结果完整写入 trace，可回放。

子问题分解把复合问句（「A 并且 B？」「A？B？」）拆开分别检索，
避免一个长问句的关键词互相稀释。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# 口语/同义说法 -> 文档用词。双向都登记，问法与文档哪边都可能出现。
SYNONYMS: dict[str, tuple[str, ...]] = {
    "带薪休假": ("年假",),
    "年假": ("带薪休假",),
    "生病请假": ("病假",),
    "病假": ("生病请假",),
    "居家办公": ("远程办公",),
    "远程办公": ("居家办公",),
    "登录凭证": ("密码",),
    "密码": ("登录凭证",),
    "质保": ("保修",),
    "保修": ("质保",),
    "报销凭证": ("发票",),
    "发票": ("报销凭证",),
    "丢了": ("遗失",),
    "遗失": ("丢了",),
    "打款": ("到账",),
    "到账": ("打款",),
    "坏了": ("故障", "维修"),
    "故障": ("坏了",),
    "酒店": ("住宿",),
    "住宿": ("酒店",),
    "电脑": ("笔记本",),
    "笔记本": ("电脑",),
    "退货": ("退换货",),
    "换货": ("退换货",),
    "加班": ("调休",),
    "迟到": ("考勤异常",),
    "出差": ("差旅",),
    "差旅": ("出差",),
}

_SPLIT_RE = re.compile(r"[；;？?]|并且|以及|同时|另外|还有")


@dataclass
class RewriteResult:
    """一次改写的全部中间产物（进 trace）。"""

    original: str
    expansions: dict[str, list[str]] = field(default_factory=dict)
    expanded_query: str = ""
    sub_questions: list[str] = field(default_factory=list)


def expand_synonyms(query: str) -> tuple[str, dict[str, list[str]]]:
    """同义扩展：返回（扩展后查询串， 命中的同义词映射）。"""
    expansions: dict[str, list[str]] = {}
    extra: list[str] = []
    for term, synonyms in SYNONYMS.items():
        if term in query:
            added = [s for s in synonyms if s not in query]
            if added:
                expansions[term] = added
                extra.extend(added)
    expanded = query if not extra else f"{query} {' '.join(extra)}"
    return expanded, expansions


def decompose(query: str) -> list[str]:
    """子问题分解：按连接词/标点拆分，过滤过短碎片。"""
    parts = [p.strip(" ，,。") for p in _SPLIT_RE.split(query)]
    parts = [p for p in parts if len(p) >= 4]
    return parts if len(parts) > 1 else [query.strip()]


def rewrite_query(query: str) -> RewriteResult:
    """完整改写：先分解子问题，再对整体做同义扩展。"""
    expanded, expansions = expand_synonyms(query)
    return RewriteResult(
        original=query,
        expansions=expansions,
        expanded_query=expanded,
        sub_questions=decompose(query),
    )
