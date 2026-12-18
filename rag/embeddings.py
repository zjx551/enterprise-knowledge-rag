"""本地哈希向量（离线 embedding 替身）+ 余弦相似度。

诚实说明：这不是语义 embedding 模型。它把 token 与汉字三元组
哈希到固定维度做带符号投影，相似度本质是词面重叠的平滑版——
好处是零依赖、离线、可复现；坏处是抓不住真正的语义近义
（那部分由 Query 改写的同义词表补）。接口（``embed`` / ``cosine``）
与真实 embedding 模型一致，接入 sentence-transformers / API
embedding 时只需替换 ``HashingEmbedder`` 一个类。
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

from .tokenize import tokenize


class HashingEmbedder:
    """带符号哈希投影向量化器（确定性：md5 取位，不用随机种子）。"""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _features(self, text: str) -> Counter[str]:
        feats: Counter[str] = Counter()
        for tok in tokenize(text):
            feats[f"t:{tok}"] += 1
        han = "".join(ch for ch in text if "一" <= ch <= "鿿")
        for i in range(len(han) - 2):
            feats[f"g:{han[i : i + 3]}"] += 1
        return feats

    def embed(self, text: str) -> list[float]:
        """把文本编码为 L2 归一化向量。"""
        vec = [0.0] * self.dim
        for feat, count in self._features(text).items():
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度（输入已归一化时即点积，这里仍做完整计算）。"""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
