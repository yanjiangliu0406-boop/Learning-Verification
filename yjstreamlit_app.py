"""
================================================================================
鼠标轨迹预测系统 - Streamlit 可视化仪表盘
================================================================================
作者: Ryan
功能: 提供鼠标轨迹预测的可视化界面，实时展示实际轨迹与预测轨迹的对比
技术栈: Streamlit, Plotly, Requests, NumPy
运行方式: streamlit run streamlit_app.py
================================================================================
"""

import streamlit as st
import requests
import numpy as np
import time
import plotly.graph_objects as go

# 页面配置
st.set_page_config(
    page_title="鼠标轨迹预测系统",
    page_icon="🖱️",
    layout="wide"
)

st.title("🖱️ 鼠标轨迹预测系统")
st.markdown("---")

# API 地址
API_URL = "http://localhost:8000"

# 侧边栏
with st.sidebar:
    st.header("📡 服务状态")

    # 检查 API 连接
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            st.success("✅ FastAPI 服务已连接")
            api_ok = True
        else:
            st.error("❌ API 服务异常")
            api_ok = False
    except:
        st.error("❌ 无法连接 API 服务")
        st.info("💡 请先在另一个终端运行: python fastapi_server.py")
        api_ok = False

    st.markdown("---")

    if api_ok:
        st.header("🎮 预测参数")
        n_points = st.slider("轨迹点数", 20, 200, 50)
        speed = st.slider("移动速度", 50, 500, 200)

# 主内容
if not api_ok:
    st.stop()

st.subheader("🎯 实时轨迹预测")

col1, col2 = st.columns([3, 1])

with col1:
    chart_placeholder = st.empty()

with col2:
    error_placeholder = st.empty()

if st.button("▶️ 开始实时预测", type="primary", use_container_width=True):
    # 初始化
    actual_x = [500]
    actual_y = [400]
    pred_x = []
    pred_y = []
    errors = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    for i in range(n_points):
        # 生成随机移动
        dx = np.random.normal(0, speed / 20)
        dy = np.random.normal(0, speed / 20)

        new_x = np.clip(actual_x[-1] + dx, 0, 1920)
        new_y = np.clip(actual_y[-1] + dy, 0, 1080)

        actual_x.append(new_x)
        actual_y.append(new_y)

        # 调用 API 预测
        try:
            payload = {
                "x": actual_x[-2],
                "y": actual_y[-2],
                "dx": float(dx),
                "dy": float(dy),
                "velocity": float(np.hypot(dx, dy) / 0.016),
                "dt": 16.0
            }
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=1)

            if response.status_code == 200:
                result = response.json()
                pred_x.append(result["predicted_x"])
                pred_y.append(result["predicted_y"])

                # 计算误差
                error = np.hypot(
                    new_x - result["predicted_x"],
                    new_y - result["predicted_y"]
                )
                errors.append(error)
        except Exception as e:
            pass

        # 更新图表
        fig = go.Figure()

        # 实际轨迹
        fig.add_trace(go.Scatter(
            x=actual_x, y=actual_y,
            mode='lines+markers',
            name='实际轨迹',
            line=dict(color='blue', width=2),
            marker=dict(size=4)
        ))

        # 预测轨迹
        if pred_x and pred_y:
            fig.add_trace(go.Scatter(
                x=pred_x, y=pred_y,
                mode='lines+markers',
                name='预测轨迹',
                line=dict(color='red', width=2, dash='dash'),
                marker=dict(size=4)
            ))

        fig.update_layout(
            height=500,
            title="鼠标移动轨迹对比",
            xaxis_title="X 坐标 (px)",
            yaxis_title="Y 坐标 (px)",
            showlegend=True
        )

        chart_placeholder.plotly_chart(fig, use_container_width=True)

        # 更新误差显示
        if errors:
            error_placeholder.metric("平均预测误差", f"{np.mean(errors):.2f} 像素")

        # 更新进度
        progress_bar.progress((i + 1) / n_points)
        status_text.text(f"进度: {i + 1}/{n_points}")

        time.sleep(0.03)

    status_text.text("✅ 预测完成!")
    st.balloons()

st.markdown("---")
st.caption("🔬 鼠标轨迹预测系统 | FastAPI + Streamlit")