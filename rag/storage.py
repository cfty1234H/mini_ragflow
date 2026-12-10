"""SQLite 文档和切片存储。供入库、检索和文档管理调用。"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Optional, TypedDict


DB_PATH = Path(__file__).resolve().with_name("mini_ragflow.sqlite3")


class Document(TypedDict):
    """数据库返回的文档记录。source 是同一文档的稳定标识。"""

    id: int
    source: str
    content_hash: str


class ChunkDraft(TypedDict):
    """入库函数交给数据库的切片，包含正文和已算好的向量。"""

    text: str
    vector: list[float]


class ChunkPreview(TypedDict):
    """供预览和引用的切片信息。position 是文档内序号，从 0 开始。"""

    id: int
    doc_id: int
    source: str
    position: int
    text: str


class Chunk(ChunkPreview):
    """供检索使用的完整切片记录。"""

    vector: list[float]


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    """打开连接，提交或回滚事务后关闭。"""

    with closing(sqlite3.connect(DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        # 外键设置只对当前连接有效，删除文档时由 SQLite 清理其切片。
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection


def init_db() -> None:
    """在 DB_PATH 创建文档表和切片表，可重复调用。"""

    with _connection() as connection:
        connection.executescript(
            """
            BEGIN;
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                source TEXT NOT NULL UNIQUE,
                content_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                text TEXT NOT NULL,
                vector TEXT NOT NULL,
                UNIQUE (doc_id, position)
            );
            COMMIT;
            """
        )


def get_document(source: str) -> Optional[Document]:
    """按 source 查文档，查不到时返回 None。由入库函数判断内容是否变化。"""

    with _connection() as connection:
        row = connection.execute(
            "SELECT id, source, content_hash FROM documents WHERE source = ?", (source,)
        ).fetchone()
    return dict(row) if row is not None else None


def replace_document(
    source: str, content_hash: str, chunks: list[ChunkDraft]
) -> Document:
    """在一次事务中保存文档及本次切片。同名更新会保留文档 ID。"""

    # SQLite 列存的是 JSON 文本，读取时再还原成 float 列表。
    rows = [
        (position, chunk["text"], json.dumps(chunk["vector"], allow_nan=False))
        for position, chunk in enumerate(chunks)
    ]

    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO documents (source, content_hash) VALUES (?, ?)
            ON CONFLICT(source) DO UPDATE SET content_hash = excluded.content_hash
            """,
            (source, content_hash),
        )
        row = connection.execute(
            "SELECT id, source, content_hash FROM documents WHERE source = ?", (source,)
        ).fetchone()
        doc_id = row["id"]

        # 旧切片删除和新切片写入必须一起提交，失败时会一起回滚。
        connection.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        connection.executemany(
            "INSERT INTO chunks (doc_id, position, text, vector) VALUES (?, ?, ?, ?)",
            [(doc_id, position, text, vector) for position, text, vector in rows],
        )

    return dict(row)


def list_documents() -> list[Document]:
    """返回所有文档记录。由 api.get_documents() 调用。"""

    with _connection() as connection:
        rows = connection.execute(
            "SELECT id, source, content_hash FROM documents ORDER BY id"
        ).fetchall()
    return [dict(row) for row in rows]


def list_chunks(doc_id: Optional[int] = None) -> list[Chunk]:
    """读取单个文档或全库的切片，按文档和切片序号排列。"""

    query = """
        SELECT chunks.id, chunks.doc_id, documents.source, chunks.position,
               chunks.text, chunks.vector
        FROM chunks JOIN documents ON chunks.doc_id = documents.id
    """
    parameters = ()
    if doc_id is not None:
        query += " WHERE chunks.doc_id = ?"
        parameters = (doc_id,)
    query += " ORDER BY chunks.doc_id, chunks.position"

    with _connection() as connection:
        rows = connection.execute(query, parameters).fetchall()

    chunks = []
    for row in rows:
        chunk = dict(row)
        chunk["vector"] = json.loads(chunk["vector"])
        chunks.append(chunk)
    return chunks


def delete_document(doc_id: int) -> bool:
    """删除文档和它的切片，找到并删除时返回 True。"""

    with _connection() as connection:
        result = connection.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    return result.rowcount > 0
