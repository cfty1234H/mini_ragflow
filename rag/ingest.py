"""文档入库。负责切分、版本判断、向量编码和保存。"""

import re
from hashlib import sha256
from pathlib import Path
from typing import Literal, TypedDict

from . import embeddings, storage
from .storage import Document


TEXT_CHUNK_CHARS = 400
MARKDOWN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


class IngestResult(TypedDict):
    """indexed 包含新建和更新，unchanged 表示内容相同。"""

    status: Literal["indexed", "unchanged"]
    document: Document


def split_document(text: str, filename: str) -> list[str]:
    """按段落切分 TXT 或 Markdown，保留 Markdown 的围栏代码块。"""

    suffix = Path(filename).suffix.lower()
    if suffix not in {".txt", ".md"}:
        raise ValueError("请选择 .txt 或 .md 文档。")

    chunks = []
    lines = []
    open_fence = None

    def flush_paragraph() -> None:
        paragraph = "\n".join(lines).strip()
        lines.clear()
        for start in range(0, len(paragraph), TEXT_CHUNK_CHARS):
            excerpt = paragraph[start : start + TEXT_CHUNK_CHARS].strip()
            if excerpt:
                chunks.append(excerpt)

    for line in text.splitlines():
        fence = MARKDOWN_FENCE.match(line) if suffix == ".md" else None
        if open_fence is not None:
            # 围栏里的空行和缩进属于代码正文。
            lines.append(line)
            if fence and fence[1].startswith(open_fence) and not fence[2].strip():
                chunks.append("\n".join(lines))
                lines.clear()
                open_fence = None
        elif fence:
            flush_paragraph()
            open_fence = fence[1]
            lines.append(line)
        elif line.strip():
            lines.append(line)
        else:
            flush_paragraph()

    if open_fence is not None:
        # 未闭合的围栏读到文件末尾。
        chunks.append("\n".join(lines))
    else:
        flush_paragraph()

    if not chunks:
        raise ValueError("文档没有可入库的文本。")
    return chunks


def ingest_document(source: str, content: str) -> IngestResult:
    """由 API 调用。按文件名和内容哈希判断版本，再切分、编码和保存。"""

    source = source.strip()
    content_hash = sha256(content.encode("utf-8")).hexdigest()
    current = storage.get_document(source)
    if current is not None and current["content_hash"] == content_hash:
        return {"status": "unchanged", "document": current}

    texts = split_document(content, source)
    vectors = embeddings.encode_texts(texts)
    if len(vectors) != len(texts):
        raise RuntimeError("返回的向量数与切片数不一致。")

    # 全部向量算好后才写库，编码失败时旧版本仍可检索。
    chunks = [
        storage.ChunkDraft(text=text, vector=vector)
        for text, vector in zip(texts, vectors)
    ]
    document = storage.replace_document(source, content_hash, chunks)
    return {"status": "indexed", "document": document}
