"""执行一次用户提问，直到 DeepSeek 给出答复。"""

from .agent_tools import execute_tool_call, tool_specs
from .deepseek_client import chat_completion


def run_turn(
    history, user_text, *, api_key=None, max_model_calls=4, tool_registry=None
):
    """返回 (答复正文, 新对话历史)。可以提供本轮用的工具表。

    max_model_calls 包含本轮发给模型的每一次请求。
    """
    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError("user_text 需要是非空字符串。")
    if type(max_model_calls) is not int or max_model_calls < 1:
        raise ValueError("max_model_calls 需要是正整数。")

    # 在新列表里处理本轮。拿到答复后，调用者再把新列表保存成 history。
    working_messages = history + [{"role": "user", "content": user_text}]
    tools = tool_specs(tool_registry=tool_registry)

    for request_number in range(1, max_model_calls + 1):
        choice = chat_completion(working_messages, tools=tools, api_key=api_key)
        assistant_message = choice["message"]
        finish_reason = choice["finish_reason"]

        # 普通回复和工具执行后的回复都从这里返回。
        if finish_reason == "stop":
            answer = assistant_message.get("content")
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("DeepSeek 停止生成时没有返回正文。")
            working_messages.append(assistant_message)
            return answer, working_messages

        if finish_reason != "tool_calls":
            raise RuntimeError(f"DeepSeek 本轮未完整结束，停止原因 {finish_reason}。")

        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            raise RuntimeError("DeepSeek 返回了 tool_calls 状态，但工具请求列表为空。")

        # 留出一次模型请求来回传工具结果。达到上限时从循环退出。
        if request_number == max_model_calls:
            break

        # 先放完整的 assistant 消息，再追加每条调用对应的 tool 消息。
        working_messages.append(assistant_message)
        for call in tool_calls:
            tool_message = execute_tool_call(call, tool_registry=tool_registry)
            working_messages.append(tool_message)
        # 下一次循环会把带有工具结果的 working_messages 再发给模型。

    raise RuntimeError(f"达到 {max_model_calls} 次模型请求，仍未收到最终答复。")
