#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
鼠标轨迹预测系统 - 完整单文件版（增强 Streamlit 可视化）
功能：
    1. 数据采集与特征工程
    2. 模型训练（RandomForest）+ MLflow 实验跟踪
    3. FastAPI 部署模型输出
    4. Streamlit 可视化仪表盘（模型结果可视化 + 实时预测）

使用方法：
    【终端1 - 启动 FastAPI】: python yjmousDemo4_tracker_complete.py 然后选择 1
    【终端2 - 启动 Streamlit】: streamlit run yjmousDemo4_tracker_complete.py
================================================================================
"""

import sys
import os
import time
import json
import queue
import threading
import subprocess
import warnings
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import mlflow
import mlflow.sklearn
import joblib
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


# ==================== 第一部分：鼠标数据采集器 ====================
class MouseDataCollector:
    """鼠标数据采集器，实时计算运动特征"""

    def __init__(self, buffer_size=1000):
        self.points = []  # (x, y, timestamp)
        self.features_buffer = []
        self.buffer_size = buffer_size
        self.data_queue = queue.Queue()
        self.is_collecting = False

    def add_point(self, x, y, timestamp):
        """添加一个新采集点，自动计算运动特征"""
        if len(self.points) > 0:
            prev_x, prev_y, prev_t = self.points[-1]
            dx = x - prev_x
            dy = y - prev_y
            dt = timestamp - prev_t

            if dt > 0:
                velocity = np.hypot(dx, dy) / dt
                features = {
                    'timestamp': timestamp,
                    'x': x, 'y': y,
                    'dx': dx, 'dy': dy,
                    'velocity': velocity,
                    'dt': dt * 1000,  # 转换为毫秒
                    'acceleration': 0
                }

                # 计算加速度（需要前两个点）
                if len(self.points) >= 2:
                    prev2_x, prev2_y, prev2_t = self.points[-2]
                    prev_dt = prev_t - prev2_t
                    if prev_dt > 0:
                        prev_v = np.hypot(prev_x - prev2_x, prev_y - prev2_y) / prev_dt
                        features['acceleration'] = (velocity - prev_v) / dt

                self.features_buffer.append(features)
                if len(self.features_buffer) > self.buffer_size:
                    self.features_buffer.pop(0)

        self.points.append((x, y, timestamp))
        self.data_queue.put((x, y, timestamp))

    def get_features_dataframe(self):
        """获取特征 DataFrame，用于训练"""
        if not self.features_buffer:
            return pd.DataFrame()

        df = pd.DataFrame(self.features_buffer)
        df['direction'] = np.arctan2(df['dy'], df['dx'])
        df['distance'] = np.hypot(df['dx'], df['dy'])
        df['velocity_ma3'] = df['velocity'].rolling(3, min_periods=1).mean()
        df['velocity_std3'] = df['velocity'].rolling(3, min_periods=1).std().fillna(0)

        return df


# ==================== 第二部分：预测模型（含 MLflow 跟踪） ====================
class MouseMovementPredictor:
    """鼠标移动预测模型，支持 MLflow 实验跟踪"""

    def __init__(self):
        self.model_x = None
        self.model_y = None
        self.scaler = None
        self.training_metrics = {}  # 存储训练指标，供可视化使用

    def generate_synthetic_data(self, n_samples=5000):
        """生成模拟鼠标移动数据用于训练"""
        np.random.seed(42)
        data = []

        for i in range(n_samples):
            x = np.random.uniform(0, 1920)
            y = np.random.uniform(0, 1080)
            dx = np.random.normal(0, 50) + 10 * np.sin(i / 100)
            dy = np.random.normal(0, 50) + 10 * np.cos(i / 100)
            dt = np.random.exponential(8) / 1000.0  # 秒
            velocity = np.hypot(dx, dy) / dt if dt > 0 else 0
            next_x = x + dx + np.random.normal(0, 5)
            next_y = y + dy + np.random.normal(0, 5)

            data.append({
                'x': x, 'y': y,
                'dx': dx, 'dy': dy,
                'velocity': velocity,
                'dt': dt * 1000,  # 毫秒
                'target_x': next_x,
                'target_y': next_y
            })

        return pd.DataFrame(data)

    def prepare_features(self, df):
        """特征工程：从原始特征衍生复合特征"""
        df['dx_dy_ratio'] = df['dx'] / (df['dy'] + 1e-6)
        df['velocity_dt'] = df['velocity'] * df['dt']
        df['distance'] = np.hypot(df['dx'], df['dy'])
        return df

    def train(self, df=None, experiment_name="MouseMovementPrediction"):
        """训练模型，并记录到 MLflow"""
        mlflow.set_experiment(experiment_name)

        if df is None:
            df = self.generate_synthetic_data()
            print(f"生成合成数据: {len(df)} 条")

        df = self.prepare_features(df)

        feature_cols = ['x', 'y', 'dx', 'dy', 'velocity', 'dt',
                        'dx_dy_ratio', 'velocity_dt', 'distance']

        X = df[feature_cols]
        y_x = df['target_x']
        y_y = df['target_y']

        # 划分训练集和测试集
        X_train, X_test, y_x_train, y_x_test, y_y_train, y_y_test = train_test_split(
            X, y_x, y_y, test_size=0.2, random_state=42
        )

        # 标准化
        self.scaler = StandardScaler()
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        # 超参数
        n_estimators, max_depth = 100, 10

        # MLflow 实验记录
        with mlflow.start_run(run_name="RandomForest_Both") as run:
            mlflow.log_params({
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "feature_count": len(feature_cols),
                "train_samples": len(X_train),
                "test_samples": len(X_test)
            })

            print("训练 X 坐标模型...")
            self.model_x = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1
            )
            self.model_x.fit(X_train_s, y_x_train)

            print("训练 Y 坐标模型...")
            self.model_y = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1
            )
            self.model_y.fit(X_train_s, y_y_train)

            # 预测与评估
            pred_x = self.model_x.predict(X_test_s)
            pred_y = self.model_y.predict(X_test_s)

            # 计算指标
            r2_x = r2_score(y_x_test, pred_x)
            r2_y = r2_score(y_y_test, pred_y)
            rmse_x = np.sqrt(mean_squared_error(y_x_test, pred_x))
            rmse_y = np.sqrt(mean_squared_error(y_y_test, pred_y))
            mae_x = mean_absolute_error(y_x_test, pred_x)
            mae_y = mean_absolute_error(y_y_test, pred_y)

            # 保存指标供可视化使用
            self.training_metrics = {
                'r2_x': r2_x, 'r2_y': r2_y,
                'rmse_x': rmse_x, 'rmse_y': rmse_y,
                'mae_x': mae_x, 'mae_y': mae_y,
                'test_samples': len(X_test),
                'feature_count': len(feature_cols)
            }

            # 记录到 MLflow
            mlflow.log_metrics({
                "r2_x": r2_x, "r2_y": r2_y,
                "rmse_x": rmse_x, "rmse_y": rmse_y,
                "mae_x": mae_x, "mae_y": mae_y
            })

            # 特征重要性
            importances = self.model_x.feature_importances_
            for name, imp in zip(feature_cols, importances):
                mlflow.log_metric(f"feat_imp_{name}", imp)

            # 保存特征重要性图
            self._plot_importance(feature_cols, importances)
            mlflow.log_artifact("feature_importance.png")

            # 保存预测误差分布图
            self._plot_error_distribution(y_x_test, pred_x, y_y_test, pred_y)
            mlflow.log_artifact("error_distribution.png")

            # 保存模型到 MLflow
            mlflow.sklearn.log_model(self.model_x, "model_x")
            mlflow.sklearn.log_model(self.model_y, "model_y")

            print(f"\n========== MLflow Run ID: {run.info.run_id} ==========")
            print(f"X 模型 - R²: {r2_x:.4f}, RMSE: {rmse_x:.2f}px, MAE: {mae_x:.2f}px")
            print(f"Y 模型 - R²: {r2_y:.4f}, RMSE: {rmse_y:.2f}px, MAE: {mae_y:.2f}px")
            print("==================================================\n")

        # 保存到本地
        joblib.dump(self.model_x, 'model_x.pkl')
        joblib.dump(self.model_y, 'model_y.pkl')
        joblib.dump(self.scaler, 'scaler.pkl')
        print("模型已保存至本地: model_x.pkl, model_y.pkl, scaler.pkl")

        return self.model_x, self.model_y

    def _plot_importance(self, names, importances):
        """绘制特征重要性图"""
        plt.figure(figsize=(10, 6))
        indices = np.argsort(importances)[::-1]
        colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
        plt.barh(range(len(indices)), importances[indices], color=colors, alpha=0.8)
        plt.yticks(range(len(indices)), [names[i] for i in indices])
        plt.xlabel("特征重要性")
        plt.title("随机森林特征重要性（X坐标预测）")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150)
        plt.close()

    def _plot_error_distribution(self, y_x_test, pred_x, y_y_test, pred_y):
        """绘制预测误差分布图"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # X 坐标误差
        errors_x = y_x_test - pred_x
        axes[0].hist(errors_x, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='零误差线')
        axes[0].set_xlabel('预测误差 (像素)')
        axes[0].set_ylabel('频数')
        axes[0].set_title(f'X坐标预测误差分布\n均值: {errors_x.mean():.2f}px, 标准差: {errors_x.std():.2f}px')
        axes[0].legend()

        # Y 坐标误差
        errors_y = y_y_test - pred_y
        axes[1].hist(errors_y, bins=30, color='coral', edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='零误差线')
        axes[1].set_xlabel('预测误差 (像素)')
        axes[1].set_ylabel('频数')
        axes[1].set_title(f'Y坐标预测误差分布\n均值: {errors_y.mean():.2f}px, 标准差: {errors_y.std():.2f}px')
        axes[1].legend()

        plt.tight_layout()
        plt.savefig("error_distribution.png", dpi=150)
        plt.close()

    def load_models(self):
        """从本地文件加载训练好的模型"""
        if all(os.path.exists(f) for f in ['model_x.pkl', 'model_y.pkl', 'scaler.pkl']):
            self.model_x = joblib.load('model_x.pkl')
            self.model_y = joblib.load('model_y.pkl')
            self.scaler = joblib.load('scaler.pkl')
            return True
        return False

    def predict(self, features):
        """使用模型进行预测"""
        if self.model_x is None:
            self.load_models()

        dx, dy = features['dx'], features['dy']
        vec = [[
            features['x'], features['y'], dx, dy,
            features['velocity'], features['dt'],
            dx / (dy + 1e-6),
            features['velocity'] * features['dt'],
            np.hypot(dx, dy)
        ]]

        scaled = self.scaler.transform(vec)
        pred_x = self.model_x.predict(scaled)[0]
        pred_y = self.model_y.predict(scaled)[0]

        return {'predicted_x': float(pred_x), 'predicted_y': float(pred_y)}


# ==================== 第三部分：FastAPI 服务 ====================
def run_fastapi():
    """启动 FastAPI 服务（阻塞）"""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn

    app = FastAPI(title="鼠标轨迹预测API", version="2.0")
    predictor = MouseMovementPredictor()

    if not predictor.load_models():
        print("警告：模型未加载，请先执行训练（菜单选项1或3）")

    class MouseFeatures(BaseModel):
        x: float
        y: float
        dx: float
        dy: float
        velocity: float
        dt: float

    class PredictionResponse(BaseModel):
        predicted_x: float
        predicted_y: float
        timestamp: str

    @app.get("/")
    def root():
        return {"message": "Mouse Movement Prediction API", "status": "running"}

    @app.get("/health")
    def health():
        return {"status": "healthy", "models_loaded": predictor.model_x is not None}

    @app.get("/model_metrics")
    def model_metrics():
        """获取模型性能指标"""
        return predictor.training_metrics if predictor.training_metrics else {"message": "未找到训练指标"}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(f: MouseFeatures):
        if predictor.model_x is None:
            raise HTTPException(status_code=503, detail="模型未加载")
        result = predictor.predict(f.dict())
        result['timestamp'] = datetime.now().isoformat()
        return result

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")


# ==================== 第四部分：Streamlit 可视化仪表盘 ====================
def streamlit_app():
    """Streamlit 仪表盘主函数 - 可视化模型结果"""
    import streamlit as st
    import requests
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # 页面配置
    st.set_page_config(
        page_title="鼠标轨迹预测系统",
        page_icon="🖱️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # 自定义 CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<p class="main-header">🖱️ 鼠标轨迹预测系统</p>', unsafe_allow_html=True)
    st.markdown("---")

    API_URL = "http://localhost:8000"

    # ==================== 侧边栏 ====================
    with st.sidebar:
        st.header("🎛️ 控制面板")

        # API 连接状态
        try:
            resp = requests.get(f"{API_URL}/health", timeout=2)
            if resp.status_code == 200 and resp.json().get("models_loaded"):
                st.success("✅ API 服务已连接")
                st.info(f"📡 服务地址: {API_URL}")
                api_ok = True
            else:
                st.error("❌ API 服务异常或模型未加载")
                api_ok = False
        except:
            st.error("❌ 无法连接 API 服务")
            st.info("💡 请先运行: `python yjmousDemo4_tracker_complete.py` 并选择选项 1")
            api_ok = False

        st.markdown("---")

        # 模型信息展示
        if api_ok:
            try:
                metrics = requests.get(f"{API_URL}/model_metrics", timeout=2).json()
                if 'r2_x' in metrics:
                    st.subheader("📊 模型性能指标")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("X 模型 R²", f"{metrics['r2_x']:.4f}")
                        st.metric("X 模型 RMSE", f"{metrics['rmse_x']:.2f} px")
                    with col2:
                        st.metric("Y 模型 R²", f"{metrics['r2_y']:.4f}")
                        st.metric("Y 模型 RMSE", f"{metrics['rmse_y']:.2f} px")
            except:
                pass

        st.markdown("---")

        # 模拟参数
        st.subheader("🎮 模拟参数")
        n_points = st.slider("轨迹点数", 20, 200, 50)
        speed = st.slider("移动速度", 50, 500, 200)

    # ==================== 主内容区域 ====================
    if not api_ok:
        st.warning("⚠️ 请先启动 FastAPI 服务")
        st.stop()

    # 实时轨迹预测
    st.subheader("实时轨迹预测演示")

    col1, col2 = st.columns([3, 1])
    with col1:
        chart_placeholder = st.empty()
    with col2:
        stats_placeholder = st.empty()

    if st.button("▶️ 开始实时预测", type="primary", use_container_width=True):
        actual_x, actual_y = [500], [400]
        pred_x, pred_y = [], []
        errors = []

        progress = st.progress(0)
        status_text = st.empty()

        for i in range(n_points):
            dx = np.random.normal(0, speed / 20)
            dy = np.random.normal(0, speed / 20)
            new_x = np.clip(actual_x[-1] + dx, 0, 1920)
            new_y = np.clip(actual_y[-1] + dy, 0, 1080)
            actual_x.append(new_x)
            actual_y.append(new_y)

            features = {
                'x': actual_x[-2], 'y': actual_y[-2],
                'dx': dx, 'dy': dy,
                'velocity': np.hypot(dx, dy) / 0.016,
                'dt': 16
            }

            try:
                resp = requests.post(f"{API_URL}/predict", json=features, timeout=1)
                if resp.status_code == 200:
                    pred = resp.json()
                    pred_x.append(pred['predicted_x'])
                    pred_y.append(pred['predicted_y'])
                    error = np.hypot(new_x - pred['predicted_x'], new_y - pred['predicted_y'])
                    errors.append(error)
            except:
                pass

            # 更新轨迹图
            fig = make_subplots(rows=1, cols=1)
            fig.add_trace(go.Scatter(
                x=actual_x, y=actual_y,
                mode='lines+markers',
                name='实际轨迹',
                line=dict(color='#1f77b4', width=2)
            ))
            if pred_x and pred_y:
                fig.add_trace(go.Scatter(
                    x=pred_x, y=pred_y,
                    mode='lines+markers',
                    name='预测轨迹',
                    line=dict(color='#ff7f0e', width=2, dash='dash')
                ))

            fig.update_layout(height=500, title="鼠标移动轨迹对比")
            chart_placeholder.plotly_chart(fig, use_container_width=True)

            if errors:
                stats_placeholder.metric("平均预测误差", f"{np.mean(errors):.2f} px")

            progress.progress((i + 1) / n_points)
            status_text.text(f"进度: {i + 1}/{n_points}")
            time.sleep(0.03)

        status_text.text("✅ 预测完成!")
        st.balloons()

        # 显示误差趋势
        if errors:
            st.subheader("📈 预测误差趋势")
            fig_error = go.Figure()
            fig_error.add_trace(go.Scatter(
                y=errors,
                mode='lines+markers',
                name='预测误差',
                line=dict(color='red', width=2)
            ))
            fig_error.update_layout(
                title="每步预测误差变化",
                xaxis_title="步骤",
                yaxis_title="误差 (像素)",
                height=300
            )
            st.plotly_chart(fig_error, use_container_width=True)

    # 特征重要性图
    st.markdown("---")
    st.subheader("📊 特征重要性分析")

    if os.path.exists("feature_importance.png"):
        st.image("feature_importance.png", caption="特征重要性图", use_container_width=True)
    else:
        st.info("请先训练模型以查看特征重要性图")

    st.markdown("---")
    st.caption("🔬 鼠标轨迹预测系统 | RandomForest + FastAPI + Streamlit | MLflow 实验跟踪")


# ==================== 第五部分：主菜单 ====================
def show_menu():
    """显示主菜单"""
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                     鼠标轨迹预测系统 - 完整版                          ║
    ╠══════════════════════════════════════════════════════════════════════╣
    ║                                                                      ║
    ║   请选择运行模式:                                                     ║
    ║                                                                      ║
    ║      [1] 训练模型（MLflow记录）并启动 FastAPI 服务                     ║
    ║      [2] 启动 Streamlit 可视化仪表盘                                  ║
    ║      [3] 仅训练模型（不启动API，保存到本地）                           ║
    ║      [4] 测试 API 健康状态（需先启动 FastAPI）                         ║
    ║      [5] 查看 MLflow 实验跟踪指南                                     ║
    ║      [6] 退出                                                         ║
    ║                                                                      ║
    ║   💡 提示:                                                           ║
    ║      - 选项1 会阻塞终端，请在新终端中运行选项2                         ║
    ║      - 或者在一个终端运行选项1，另一个终端运行: streamlit run 本文件   ║
    ║                                                                      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)


def show_mlflow_guide():
    """显示 MLflow 使用指南"""
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                        MLflow 实验跟踪指南                            ║
    ╠══════════════════════════════════════════════════════════════════════╣
    ║                                                                      ║
    ║   1. 确保已经训练过模型（使用菜单选项1或3）                            ║
    ║                                                                      ║
    ║   2. 在终端中运行:                                                    ║
    ║        mlflow ui --host 127.0.0.1 --port 5000                        ║
    ║                                                                      ║
    ║   3. 在浏览器中访问: http://localhost:5000                           ║
    ║                                                                      ║
    ║   4. 在 MLflow UI 中可以查看:                                        ║
    ║      - 实验运行记录                                                   ║
    ║      - 模型参数 (n_estimators, max_depth 等)                         ║
    ║      - 评估指标 (R², RMSE, MAE)                                      ║
    ║      - 特征重要性                                                    ║
    ║      - 模型文件（可下载）                                             ║
    ║                                                                      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)


def main():
    """主函数 - 显示菜单并处理用户输入"""
    while True:
        show_menu()
        choice = input("请输入选项 [1-6]: ").strip()

        if choice == '1':
            print("\n🚀 开始训练模型...")
            predictor = MouseMovementPredictor()
            predictor.train()
            print("\n✅ 模型训练完成！")
            print("\n🌐 启动 FastAPI 服务...")
            print("   API 文档: http://127.0.0.1:8000/docs")
            print("   按 Ctrl+C 停止服务\n")
            run_fastapi()
            break

        elif choice == '2':
            print("\n🎨 正在启动 Streamlit 仪表盘...")
            env = os.environ.copy()
            env["STREAMLIT_RUN"] = "1"
            script_path = os.path.abspath(__file__)
            cmd = ["streamlit", "run", script_path]
            try:
                subprocess.run(cmd, env=env)
            except KeyboardInterrupt:
                print("\n⏹️ Streamlit 服务已停止")
            except FileNotFoundError:
                print("❌ 错误：未找到 streamlit 命令")
                print("   请先安装: pip install streamlit")
            input("\n按回车键返回菜单...")

        elif choice == '3':
            print("\n🔧 仅训练模型...")
            predictor = MouseMovementPredictor()
            predictor.train()
            print("\n✅ 训练完成！模型已保存到本地。")
            input("\n按回车键返回菜单...")

        elif choice == '4':
            print("\n🔍 测试 API 健康状态...")
            import requests
            try:
                resp = requests.get("http://localhost:8000/health", timeout=2)
                if resp.status_code == 200:
                    data = resp.json()
                    print(f"✅ API 状态: {data['status']}")
                    print(f"✅ 模型已加载: {data['models_loaded']}")
                else:
                    print(f"❌ API 返回状态码: {resp.status_code}")
            except Exception as e:
                print(f"❌ 无法连接 API: {e}")
                print("   请先运行选项1启动 FastAPI 服务")
            input("\n按回车键返回菜单...")

        elif choice == '5':
            show_mlflow_guide()
            input("\n按回车键返回菜单...")

        elif choice == '6':
            print("👋 再见！")
            sys.exit(0)

        else:
            print("❌ 无效选项，请重新输入。")


# ==================== 程序入口 ====================
if __name__ == "__main__":
    # 检测是否通过 streamlit run 启动
    is_streamlit = False
    for arg in sys.argv:
        if 'streamlit' in arg.lower():
            is_streamlit = True
            break

    if is_streamlit:
        # 通过 streamlit run 启动，直接运行仪表盘
        streamlit_app()
    else:
        # 通过 python 启动，显示菜单
        main()