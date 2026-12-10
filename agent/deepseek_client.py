"""DeepSeek 聊天接口。负责发送一轮请求并取回第一条候选消息。"""

import json
import os
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def normalize_api_key(api_key):
    """在构造 Authorization 请求头前清理并检查 Key。"""
    # 某些 Windows 控制台会把 Ctrl+V 当成输入字符传给 getpass。
    api_key = api_key.replace("\x16", "").strip()
    if not api_key:
        raise ValueError("请设置 DEEPSEEK_API_KEY，或在隐藏输入框中粘贴有效的 Key。")
    if not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise ValueError("DeepSeek API Key 包含空格或无效字符。请从 DeepSeek 开放平台重新复制 Key。")
    return api_key


def read_error_detail(error, api_key):
    """读取服务端的简短错误消息，并隐藏当前请求使用的 Key。"""
    if error.fp is None:
        return ""
    try:
        with error:
            body = error.read(8192)
    except (HTTPException, OSError):
        return ""

    try:
        data = json.loads(body)
    except ValueError:
        content_type = error.headers.get("Content-Type", "") if error.headers else ""
        if not content_type.lower().startswith("text/plain"):
            return ""
        detail = body.decode("utf-8", errors="replace")
    else:
        info = data.get("error") if isinstance(data, dict) else None
        detail = info.get("message") if isinstance(info, dict) else info

    if not isinstance(detail, str):
        return ""
    safe_detail = detail.replace(api_key, "[API Key 已隐藏]")
    return " ".join(safe_detail.split())[:400]


def chat_completion(messages, *, tools=None, api_key=None):
    """提交消息列表，返回含 message 和 finish_reason 的候选字典。"""
    if api_key is None:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    api_key = normalize_api_key(api_key)

    # 沿用前几课的非流式请求。有工具说明时，由模型决定要不要使用工具。
    payload = {
        "model": "deepseek-flash",
        "messages": messages,
        "thinking": {"type": "disabled"},
        "stream": False,
        "max_tokens": 512,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    # 将 Python 字典转成 JSON，再发给 DeepSeek。
    request = Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            completion = json.load(response)
    except HTTPError as error:
        detail = read_error_detail(error, api_key)
        stage = "回传工具结果时" if messages and messages[-1].get("role") == "tool" else "发送对话时"
        hint = detail or "请查看 DeepSeek 错误码文档。"
        raise RuntimeError(f"{stage}，DeepSeek 返回 HTTP {error.code}。{hint}") from None
    except OSError as error:
        raise RuntimeError("连接 DeepSeek 失败或请求超时。请检查网络。") from error

    # 保留停止原因。调用者用它判断是最终回复还是工具请求。
    return completion["choices"][0]
