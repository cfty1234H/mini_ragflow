"""Streamlit 界面。每个页面通过 HTTP 调用本地 FastAPI。"""

import os
from typing import Any, Optional

import requests
import streamlit as st


def _request(
    base_url: str, method: str, path: str, payload: Optional[dict] = None
) -> Any:
    """发送请求，返回响应中的 JSON。错误信息直接显示在当前页面。"""

    try:
        response = requests.request(
            method, base_url.rstrip("/") + path, json=payload, timeout=(3, 180)
        )
    except requests.Timeout:
        st.error("等待 API 响应超时。")
        return None
    except requests.RequestException:
        st.error("无法连接本地 API。请确认 FastAPI 已启动。")
        return None

    try:
        data = response.json()
    except ValueError:
        st.error(f"API 返回的内容无法解析。HTTP {response.status_code}")
        return None

    if response.ok:
        return data
    detail = data.get("detail") if isinstance(data, dict) else None
    st.error(detail if isinstance(detail, str) else f"请求失败。HTTP {response.status_code}")
    return None


def render_documents(base_url: str) -> None:
    """上传 UTF-8 文档，查看已入库的切片或删除文档。"""

    notice = st.session_state.pop("document_notice", None)
    if notice:
        st.success(notice)

    with st.form("document_upload"):
        uploaded = st.file_uploader("选择文档", type=["txt", "md"])
        submitted = st.form_submit_button("入库")

    if submitted:
        if uploaded is None:
            st.warning("请先选择文件。")
        else:
            try:
                content = uploaded.getvalue().decode("utf-8-sig")
            except UnicodeDecodeError:
                st.error("请先将文件保存为 UTF-8 编码。")
            else:
                with st.spinner("正在切分并编码文档"):
                    result = _request(
                        base_url, "POST", "/documents",
                        {"filename": uploaded.name, "content": content},
                    )
                if result is not None:
                    if result["status"] == "unchanged":
                        st.info("文件内容与库中的版本一致。")
                    else:
                        st.success("文档已入库。")

    documents = _request(base_url, "GET", "/documents")
    if documents is None:
        return
    if not documents:
        st.info("上传一份 TXT 或 Markdown 文档开始使用。")
        return

    document_names = {document["id"]: document["source"] for document in documents}
    doc_id = st.selectbox("已入库文档", list(document_names), format_func=document_names.get)
    if st.button("删除所选文档"):
        removed = _request(base_url, "DELETE", f"/documents/{doc_id}")
        if removed is not None:
            st.session_state["document_notice"] = (
                "文档及切片已删除。" if removed else "文档已不存在。"
            )
            st.rerun()

    if st.checkbox("查看切片"):
        chunks = _request(base_url, "GET", f"/documents/{doc_id}/chunks")
        if chunks is not None:
            for chunk in chunks:
                with st.expander(f"第 {chunk['position'] + 1} 段"):
                    st.code(chunk["text"], language=None)


def _send_question(base_url: str, route: str, result_key: str, label: str) -> Any:
    """接收问题和 top_k，提交给检索或问答接口。"""

    with st.form(f"{result_key}_form"):
        question = st.text_area("问题", key=f"{result_key}_question")
        top_k = st.number_input(
            "返回切片数", min_value=1, value=3, step=1, key=f"{result_key}_top_k"
        )
        submitted = st.form_submit_button(label)

    # 表单提交时发请求。结果保存在当前页面会话中，切换操作后仍可查看。
    if submitted:
        st.session_state.pop(result_key, None)
        if not question.strip():
            st.warning("请输入问题。")
        else:
            with st.spinner("正在处理"):
                result = _request(
                    base_url, "POST", route, {"question": question, "top_k": top_k}
                )
            if result is not None:
                st.session_state[result_key] = result

    return st.session_state.get(result_key)


def render_retrieval_test(base_url: str) -> None:
    """展示 /search 返回的切片，从高到低列出相似度。"""

    hits = _send_question(base_url, "/search", "search_result", "检索")
    if hits is None:
        return
    if not hits:
        st.info("暂未检索到切片。")
        return

    for number, hit in enumerate(hits, start=1):
        title = f"[{number}] {hit['source']} · 相似度 {hit['score']:.3f}"
        with st.expander(title, expanded=number == 1):
            st.code(hit["text"], language=None)


def render_chat(base_url: str) -> None:
    """展示 /chat 返回的答案及引用对应的原文。"""

    result = _send_question(base_url, "/chat", "chat_result", "提交问题")
    if result is None:
        return

    st.markdown(result["answer"])
    for number, source in enumerate(result["sources"], start=1):
        with st.expander(f"[{number}] {source['source']} · 第 {source['position'] + 1} 段"):
            st.code(source["text"], language=None)


def main() -> None:
    """创建页面，并把同一个 API 地址传给三个标签页。"""

    st.set_page_config(page_title="Mini RAGFlow", layout="wide")
    st.title("Mini RAGFlow")
    base_url = os.environ.get("MINI_RAGFLOW_API_URL", "http://127.0.0.1:8000")

    documents, retrieval, chat = st.tabs(["文档管理", "检索测试", "带引用问答"])
    with documents:
        render_documents(base_url)
    with retrieval:
        render_retrieval_test(base_url)
    with chat:
        render_chat(base_url)


if __name__ == "__main__":
    main()
