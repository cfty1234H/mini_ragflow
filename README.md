# Mini RAGFlow

Mini RAGFlow 是一个用 Python 实现的轻量级中文文档知识库。项目使用 BGE 模型为文档切片生成向量，并将切片和向量存入本地 SQLite。问答时，DeepSeek Agent 可以调用知识库工具检索相关内容并给出引用。

## 主要功能

- 上传 UTF-8 编码的 TXT 或 Markdown 文档，自动切分和入库。支持预览切片、更新和删除文档。
- 按余弦相似度检索相关切片，在「检索测试」页面查看来源、原文和分数。
- 在「带引用问答」页面提问，并展开回答所参考的文档片段。

## 本地启动

首次克隆后，在 `mini_ragflow` 目录下用 PowerShell 创建环境并启动服务。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn streamlit requests torch transformers
$env:MINI_RAGFLOW_UI_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:DEEPSEEK_API_KEY = '<你的 DeepSeek API 密钥>'
.\.venv\Scripts\python.exe main.py
```

DeepSeek API 密钥用于问答。BGE 模型优先从本地缓存加载，缺少缓存时会尝试下载。

启动后，在网页的「文档管理」中上传文件，即可进行检索或问答。 [Streamlit 界面](http://127.0.0.1:8502) · [FastAPI 接口文档](http://127.0.0.1:8000/docs)

## 项目结构

- `main.py` 同时启动 FastAPI 后端和 Streamlit 界面。
- `agent/` 包含 API、界面、DeepSeek 调用和 Agent 工具。
- `rag/` 负责文档切分、向量编码、SQLite 存储和检索。
