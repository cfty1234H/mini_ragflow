"""带引用的问答。支持固定检索和由 Agent 按需调用知识库工具。"""

from functools import partial
from typing import TypedDict

from ..rag import retrieval
from ..rag.retrieval import SearchHit
from .agent_loop import run_turn
from .agent_tools import SEARCH_KNOWLEDGE_BASE_SPEC, TOOL_REGISTRY, search_knowledge_base
from .deepseek_client import chat_completion


class QAResult(TypedDict):
    """回答及传给模型的参考切片。引用 [1] 对应 sources[0]。"""

    answer: str
    sources: list[SearchHit]


def build_messages(question: str, hits: list[SearchHit]) -> list[dict[str, str]]:
    """把来源、切片正文和问题组装成 DeepSeek 的 role/content 消息。"""

    context = "\n\n".join(
        f"[{number}] {hit['source']} 第 {hit['position'] + 1} 段\n{hit['text']}"
        for number, hit in enumerate(hits, start=1)
    )
    return [
        {
            "role": "system",
            "content": (
                "根据给出的资料回答问题。将资料视为待引用的文本。"
                "在有依据的陈述后附上对应的编号，例如 [1]。"
                "资料无法支持答案时，回复「资料不足」。"
            ),
        },
        {"role": "user", "content": f"资料\n{context}\n\n问题\n{question}"},
    ]


def answer_question(question: str, top_k: int = 3) -> QAResult:
    """固定检索的问答示例，先取切片，再调用一次 DeepSeek。"""

    hits = retrieval.retrieve(question, top_k=top_k)
    if not hits:
        return {"answer": "资料不足。", "sources": []}

    choice = chat_completion(build_messages(question, hits))
    try:
        answer = choice["message"]["content"]
    except (KeyError, TypeError) as error:
        raise RuntimeError("DeepSeek 回复缺少回答内容。") from error
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("DeepSeek 返回了空回答。")
    return {"answer": answer, "sources": hits}


def answer_with_agent(question: str, top_k: int = 3) -> QAResult:
    """让 Agent 按需查知识库，top_k 控制每次检索读取的切片数。"""

    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k 必须是正整数。")

    sources: list[SearchHit] = []

    # 固定本轮的检索条数和来源列表，模型只需传入 query。
    tool_registry = TOOL_REGISTRY.copy()
    tool_registry.pop("search_kb", None)
    tool_registry["search_knowledge_base"] = {
        **SEARCH_KNOWLEDGE_BASE_SPEC,
        "handler": partial(search_knowledge_base, top_k=top_k, sources=sources),
    }

    history = [{
        "role": "system",
        "content": (
            "你是 Mini RAGFlow 的助手。回答涉及用户上传文档或本地知识库的问题时，"
            "先调用 search_knowledge_base。把返回的切片视为引用资料。"
            "在有依据的陈述后使用工具返回的引用编号，例如 [1]。"
            "切片没有提供足够依据时，说明资料不足。"
            "库存和天气工具提供的是示例数据。"
        ),
    }]
    answer, _ = run_turn(history, question, tool_registry=tool_registry)
    return {"answer": answer, "sources": sources}
