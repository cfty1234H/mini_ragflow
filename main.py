"""Mini RAGFlow 的启动入口。

文档通过 agent.api 进入 rag.ingest，由 rag.embeddings 编码，再存入 rag.storage。
问答由 agent.qa 启动 Agent 循环，知识库工具调用 rag.retrieval 查找切片。
"""

import os
from pathlib import Path
from subprocess import Popen
import sys
from threading import Thread
from time import sleep


PROJECT_DIR = Path(__file__).resolve().parent
HOST = "127.0.0.1"
API_PORT = 8000
UI_PORT = 8502
UI_PYTHON = Path(r"E:\conda\python.exe")

# 直接运行 main.py 时，从项目上一级导入 mini_ragflow 包。
if not __package__:
    sys.path.insert(0, str(PROJECT_DIR.parent))

from mini_ragflow.agent.api import create_app


def main() -> int:
    """在同一个终端启动 FastAPI 和 Streamlit，退出时结束两项服务。"""

    import uvicorn

    ui_python = Path(os.environ.get("MINI_RAGFLOW_UI_PYTHON", str(UI_PYTHON)))
    if not ui_python.is_file():
        raise SystemExit(
            f"找不到 Streamlit 的 Python {ui_python}。"
            "请将 MINI_RAGFLOW_UI_PYTHON 设为安装了 Streamlit 的解释器路径。"
        )

    server = uvicorn.Server(uvicorn.Config(create_app(), host=HOST, port=API_PORT))
    backend = Thread(target=server.run, name="mini-ragflow-api")
    ui_process = None
    backend.start()

    try:
        # 等待 FastAPI 完成数据库初始化并开始监听。
        while backend.is_alive() and not server.started:
            sleep(0.05)
        if not server.started:
            return 1

        ui_env = os.environ.copy()
        ui_env["MINI_RAGFLOW_API_URL"] = f"http://{HOST}:{API_PORT}"
        ui_env.pop("DEEPSEEK_API_KEY", None)
        command = [
            str(ui_python),
            "-B",
            "-m", "streamlit", "run",
            str(PROJECT_DIR / "agent" / "ui.py"),
            "--server.address", HOST,
            "--server.port", str(UI_PORT),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ]
        ui_process = Popen(command, cwd=PROJECT_DIR, env=ui_env)

        while backend.is_alive() and ui_process.poll() is None:
            sleep(0.2)
        return ui_process.returncode if ui_process.returncode is not None else 1
    except KeyboardInterrupt:
        return 0
    finally:
        server.should_exit = True
        try:
            if ui_process is not None and ui_process.poll() is None:
                ui_process.terminate()
                ui_process.wait()
        finally:
            backend.join()


if __name__ == "__main__":
    raise SystemExit(main())
