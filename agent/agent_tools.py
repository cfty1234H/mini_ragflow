"""登记本地函数，生成工具说明，并把函数返回值包装成工具消息。"""

import json
from pathlib import Path
from typing import Optional

from ..rag import retrieval
from ..rag.retrieval import SearchHit

STOCK = {"A-17": 23, "B-09": 0}
weather_source = {"北京": "晴天", "上海": "多云"}


def lookup_stock(sku):
    """查询本地库存。没有记录时，available 字段为 None。"""
    if not isinstance(sku, str) or not sku.strip():
        raise ValueError("商品编号 sku 需要是非空字符串。")
    sku = sku.strip().upper()
    return {"sku": sku, "available": STOCK.get(sku)}
def weather(location):
    """查询天气信息。"""
    if not isinstance(location, str) or not location.strip():
        raise ValueError("地理位置 location 需要是非空字符串。")
    location = location.strip().upper()
    return {"location": location, "available": weather_source.get(location)}
def search_kb(query):
    if not isinstance(query, str) or not query.strip():
        return {"hits": [], "error": "检索词需为非空文本。"}
    kb_path = Path(__file__).resolve().parents[2] / "lesson08_示例知识库.json"
    kb_chunks = json.loads(kb_path.read_text(encoding="utf-8"))

    query_text = query.strip().casefold()
    hits = []
    for block in kb_chunks:
        matched = [keyword for keyword in block["keywords"] if keyword.casefold() in query_text]
        if matched:
            hits.append({
                "id": block["id"],
                "title": block["title"],
                "text": block["text"],
                "matched_keywords": matched,
            })

    hits.sort(key=lambda hit: len(hit["matched_keywords"]), reverse=True)
    return {"query": query, "hits": hits[:2]}


def search_knowledge_base(
    query: str, top_k: int = 3, *, sources: Optional[list[SearchHit]] = None
) -> dict[str, list[dict]]:
    """查已上传的文档，并给命中切片加上引用编号。

    单独调用时从 [1] 开始编号。传入 sources 时，新来源会追加到这个列表，
    同一轮中多次命中同一切片时沿用原编号。
    """

    if not isinstance(query, str):
        raise ValueError("query 需要是非空字符串。")

    hits = retrieval.retrieve(query, top_k=top_k)
    if sources is None:
        sources = []

    citation_numbers = {
        (hit["source"], hit["position"], hit["text"]): number
        for number, hit in enumerate(sources, start=1)
    }
    tool_hits = []
    for hit in hits:
        key = (hit["source"], hit["position"], hit["text"])
        if key not in citation_numbers:
            sources.append(hit)
            citation_numbers[key] = len(sources)

        tool_hits.append({
            "citation": f"[{citation_numbers[key]}]",
            "source": hit["source"],
            "position": hit["position"] + 1,
            "text": hit["text"],
        })
    return {"hits": tool_hits}


SEARCH_KNOWLEDGE_BASE_SPEC = {
    "description": "检索用户已上传的文档，返回相关切片和引用编号。",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "包含问题中具体对象与主题的检索词。",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}


# 一条登记记录对应一个可调用的工具。参数名 sku 与 Python 函数的形参一致。
TOOL_REGISTRY = {
    "lookup_stock": {
        "handler": lookup_stock,
        "description": "按商品编号查询可用库存。available 为 null 表示没有该商品的记录。",
        "parameters": {
            "type": "object",
            "properties": {
                "sku": {"type": "string", "description": "商品编号，例如 A-17。"},
            },
            "required": ["sku"],
            "additionalProperties": False,
        },
    },
    "weather": {
            "handler": weather,
            "description": "查询天气信息。",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "地理位置，例如北京。"},
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    "search_kb": {
            "handler": search_kb,
            "description": "在工作室制度资料中搜索相关原文。检索词需包含问题里的具体对象，例如海棠会议室。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "含对象名和主题的中文检索词。"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        }
}


def tool_specs(*, tool_registry=None):
    """把本轮可用的工具表转换为发给模型的工具说明。"""
    registry = TOOL_REGISTRY if tool_registry is None else tool_registry
    specs = []
    for name, entry in registry.items():
        # handler 是本地的 Python 函数对象。请求正文只需要可序列化的说明。
        specs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": entry["description"],
                "parameters": entry["parameters"],
            },
        })
    return specs


def execute_tool_call(tool_call, *, tool_registry=None):
    """从本轮工具表查找并执行函数，返回对应的 role=tool 消息。"""
    registry = TOOL_REGISTRY if tool_registry is None else tool_registry
    call_id = tool_call.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError("工具调用缺少可用于匹配结果的 id。")

    try:
        # 用模型返回的函数名查登记表，再把 JSON 字符串转成关键字参数。
        if tool_call.get("type") != "function":
            raise ValueError("工具调用类型需要是 function。")
        function = tool_call["function"]
        name = function["name"]
        if not isinstance(name, str) or name not in registry:
            raise ValueError("模型请求了未登记的工具。")
        arguments = json.loads(function["arguments"])
        if not isinstance(arguments, dict):
            raise ValueError("工具参数需要是 JSON 对象。")

        # **arguments 会把 {"sku": "A-17"} 展开为 sku="A-17"。
        handler = registry[name]["handler"]
        result = handler(**arguments)
        content = json.dumps(result, ensure_ascii=False)
    except (KeyError, TypeError, ValueError) as error:
        # 参数错误也作为工具结果回传，同一条调用仍然能收到响应。
        content = json.dumps({"error": str(error)}, ensure_ascii=False)

    return {"role": "tool", "tool_call_id": call_id, "content": content}
