# -*- coding: utf-8 -*-
"""
FastAPI 应用入口。

启动:
    uvicorn main:app --reload --port 8000
或:
    python main.py

首次启动时会自动构建知识库(演示数据/真实官网),之后即可访问:
    http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Config
from app.routers import api

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Config.ensure_dirs()
    # 首次启动时自动构建知识库(若为空)
    from app.routers.deps import builder_instance, kb_instance

    kb = kb_instance()
    if kb.count() == 0:
        logger.info("知识库为空,首次启动自动构建 ...")
        report = await asyncio.to_thread(builder_instance().build)
        logger.info("自动构建结果: %s", report.message)
    else:
        logger.info("知识库已存在,共 %s 个文本块", kb.count())

    yield

    # 关闭时释放大模型客户端
    from app.routers.deps import rag_instance

    try:
        await rag_instance().llm.aclose()
    except Exception:  # noqa: BLE001
        pass


app = FastAPI(
    title="校园智能问答系统",
    description="基于 FastAPI + RAG + DeepSeek 的校园信息智能问答系统",
    version="1.0.0",
    lifespan=lifespan,
)

# 开发期跨域(前端为同源静态页,此配置备用)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api.router)

# 静态资源
if Config.STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(Config.STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(Path(Config.STATIC_DIR) / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)