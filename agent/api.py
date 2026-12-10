"""FastAPI 接口。把 HTTP 请求交给对应的业务函数。"""

from contextlib import asynccontextmanager

from ..rag import ingest, retrieval, storage
from ..rag.ingest import IngestResult
from ..rag.retrieval import SearchHit
from ..rag.storage import ChunkPreview, Document
from . import qa
from .qa import QAResult


def create_app():
    """创建应用，在启动时建表，并注册六个接口。"""

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    class DocumentRequest(BaseModel):
        filename: str
        content: str

    class QuestionRequest(BaseModel):
        question: str
        top_k: int = Field(default=3, ge=1)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        storage.init_db()
        yield

    app = FastAPI(title="Mini RAGFlow", lifespan=lifespan)

    @app.exception_handler(ValueError)
    async def invalid_input(_request: Request, error: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(error)})

    @app.post("/documents")
    def upload_route(body: DocumentRequest):
        return upload_document(body.filename, body.content)

    @app.post("/search")
    def search_route(body: QuestionRequest):
        return search_chunks(body.question, body.top_k)

    @app.post("/chat")
    def chat_route(body: QuestionRequest):
        try:
            return chat(body.question, body.top_k)
        except RuntimeError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

    app.add_api_route("/documents", get_documents, methods=["GET"], response_model=None)
    app.add_api_route(
        "/documents/{doc_id}/chunks", get_chunks, methods=["GET"], response_model=None
    )
    app.add_api_route("/documents/{doc_id}", remove_document, methods=["DELETE"])
    return app


def upload_document(filename: str, content: str) -> IngestResult:
    """POST /documents。把文件名和正文交给 ingest.ingest_document()。"""

    return ingest.ingest_document(filename, content)


def get_documents() -> list[Document]:
    """GET /documents。返回 SQLite 中的文档列表。"""

    return storage.list_documents()


def get_chunks(doc_id: int) -> list[ChunkPreview]:
    """GET /documents/{doc_id}/chunks。返回供界面展示的切片字段。"""

    return [
        ChunkPreview(
            id=chunk["id"],
            doc_id=chunk["doc_id"],
            source=chunk["source"],
            position=chunk["position"],
            text=chunk["text"],
        )
        for chunk in storage.list_chunks(doc_id)
    ]


def remove_document(doc_id: int) -> bool:
    """DELETE /documents/{doc_id}。调用 storage.delete_document()。"""

    return storage.delete_document(doc_id)


def search_chunks(question: str, top_k: int = 3) -> list[SearchHit]:
    """POST /search。返回检索结果，供用户查看相似度分数和切片。"""

    return retrieval.retrieve(question, top_k=top_k)


def chat(question: str, top_k: int = 3) -> QAResult:
    """POST /chat。调用 Agent，返回答案及引用所对应的切片。"""

    return qa.answer_with_agent(question, top_k=top_k)
