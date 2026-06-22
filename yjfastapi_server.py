"""
================================================================================
鼠标轨迹预测系统 - FastAPI 后端服务器
================================================================================
作者: Ryan
功能: 提供鼠标轨迹预测的 RESTful API 服务，接收鼠标运动特征，返回预测的下一个位置
技术栈: FastAPI, Pydantic, Uvicorn, NumPy
运行方式: python fastapi_server.py
API 文档: http://127.0.0.1:8000/docs
================================================================================
"""

from fastapi import FastAPI
from pydantic import BaseModel
from datetime import datetime
import uvicorn
import numpy as np

# 创建 FastAPI 应用
app = FastAPI(title="鼠标轨迹预测API")


class MouseInput(BaseModel):
    x: float
    y: float
    dx: float
    dy: float
    velocity: float
    dt: float


@app.get("/")
def root():
    return {"message": "鼠标轨迹预测API服务正在运行", "status": "online"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: MouseInput):
    """预测下一个鼠标位置 - 简单版本"""
    # 简单的预测逻辑：继续沿相同方向移动
    pred_x = data.x + data.dx
    pred_y = data.y + data.dy

    return {
        "predicted_x": pred_x,
        "predicted_y": pred_y,
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("🚀 FastAPI 服务启动中...")
    print("📍 API 文档: http://127.0.0.1:8000/docs")
    print("📍 健康检查: http://127.0.0.1:8000/health")
    print("=" * 50 + "\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")