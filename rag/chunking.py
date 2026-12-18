"""文档加载与分块：Markdown 二级标题 = 一个 chunk。

chunk ID 形如 ``attendance#02-年假``（doc_id#序号-章节标题），
在文档顺序不变时稳定，可直接用作引用与评测标注的 gold id。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """一个可检索、可引用的知识片段。"""

    chunk_id: str  # 例：attendance#02-年假
    doc_id: str  # 例：attendance
    doc_title: str  # 例：考勤与假期制度
    section_title: str  # 例：年假
    text: str  # 章节正文（不含标题行）

    @property
    def index_text(self) -> str:
        """用于建索引的文本：标题权重靠重复一次实现。"""
        return f"{self.doc_title} {self.section_title} {self.section_title} {self.text}"


def _slug(title: str) -> str:
    """把章节标题压成 ID 友好的形式（保留汉字与字母数字）。"""
    return re.sub(r"[^0-9A-Za-z一-鿿]+", "", title)


def chunk_markdown(doc_id: str, markdown: str) -> list[Chunk]:
    """把一篇 Markdown 文档按 ``##`` 章节切成 chunks。"""
    doc_title = doc_id
    sections: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    for line in markdown.splitlines():
        if line.startswith("# ") and current is None and not sections:
            doc_title = line[2:].strip()
        elif line.startswith("## "):
            current = (line[3:].strip(), [])
            sections.append(current)
        elif current is not None:
            current[1].append(line)
    chunks: list[Chunk] = []
    for idx, (title, lines) in enumerate(sections, start=1):
        text = "\n".join(lines).strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{idx:02d}-{_slug(title)}",
                doc_id=doc_id,
                doc_title=doc_title,
                section_title=title,
                text=text,
            )
        )
    return chunks


def load_chunks(docs_dir: Path) -> list[Chunk]:
    """加载目录下全部 ``*.md`` 文档并分块（按文件名排序保证稳定）。"""
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8")))
    if not chunks:
        raise FileNotFoundError(f"在 {docs_dir} 下未找到可分块的 Markdown 文档")
    return chunks
