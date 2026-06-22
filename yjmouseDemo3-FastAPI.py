#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
鼠标轨迹预测系统 - 完整单文件版
功能：数据采集、模型训练（MLflow）、FastAPI 模型部署、Streamlit 可视化仪表盘
使用方式：
    1. 训练模型并启动 FastAPI：   python script.py  → 选择 1
    2. 启动 Streamlit 仪表盘：    streamlit run script.py
    3. 或者通过菜单中的选项 2 自动启动 Streamlit（需要 streamlit 已安装）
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

# ==================== 全局标志：检测 Streamlit 运行环境 ====================
# 当通过 streamlit run 命令启动时，该环境变量会被设置为 '1'
# 或者在命令行中传入了 '--streamlit' 参数
IS_STREAMLIT = (
    '--streamlit' in sys.argv or
    os.environ.get('STREAMLIT_RUN') == '1' or
    (len(sys.argv) > 0 and 'streamlit' in sys.argv[0].lower())
)

# ==================== 第一部分：鼠标数据采集器 ====================
class MouseDataCollector:
    """鼠标数据采集器，实时计算运动特征"""
    def __init__(self, buffer_size=1000):
        self.points = []               # (x, y, timestamp)
        self.features_buffer = []
        self.buffer_size = buffer_size
        self.data_queue = queue.Queue()

    def add_point(self, x, y, timestamp):
        if len(self.points) > 0:
            prev_x, prev_y, prev_t = self.points[-1]
            dx = x - prev_x
            dy = y - prev_y
            dt = timestamp - prev_t
            if dt > 0:
                velocity = np.hypot(dx, dy) / dt
                features = {
                    'timestamp': timestamp, 'x': x, 'y': y,
                    'dx': dx, 'dy': dy, 'velocity': velocity,
                    'dt': dt * 1000, 'acceleration': 0
                }
                # 计算加速度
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
        if not self.features_buffer:
            return pd.DataFrame()
        df = pd.DataFrame(self.features_buffer)
        df['direction'] = np.arctan2(df['dy'], df['dx'])
        df['distance'] = np.hypot(df['dx'], df['dy'])
        df['velocity_ma3'] = df['velocity'].rolling(3, min_periods=1).mean()
        return df


# ==================== 第二部分：预测模型（含 MLflow 跟踪） ====================
class MouseMovementPredictor:
    def __init__(self):
        self.model_x = None
        self.model_y = None
        self.scaler = None

    def generate_synthetic_data(self, n_samples=5000):
        """生成模拟鼠标移动数据用于训练"""
        np.random.seed(42)
        data = []
        for i in range(n_samples):
            x = np.random.uniform(0, 1920)
            y = np.random.uniform(0, 1080)
            dx = np.random.normal(0, 50) + 10 * np.sin(i / 100)
            dy = np.random.normal(0, 50) + 10 * np.cos(i / 100)
            dt = np.random.exponential(8) / 1000.0
            velocity = np.hypot(dx, dy) / dt if dt > 0 else 0
            next_x = x + dx + np.random.normal(0, 5)
            next_y = y + dy + np.random.normal(0, 5)
            data.append({
                'x': x, 'y': y, 'dx': dx, 'dy': dy,
                'velocity': velocity, 'dt': dt * 1000,
                'target_x': next_x, 'target_y': next_y
            })
        return pd.DataFrame(data)

    def prepare_features(self, df):
        df['dx_dy_ratio'] = df['dx'] / (df['dy'] + 1e-6)
        df['velocity_dt'] = df['velocity'] * df['dt']
        df['distance'] = np.hypot(df['dx'], df['dy'])
        return df

    def train(self, df=None, experiment_name="MouseMovementPrediction"):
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

        X_train, X_test, y_x_train, y_x_test, y_y_train, y_y_test = train_test_split(
            X, y_x, y_y, test_size=0.2, random_state=42)

        self.scaler = StandardScaler()
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        # 超参数
        n_estimators, max_depth = 100, 10

        with mlflow.start_run(run_name="RandomForest_Both") as run:
            mlflow.log_params({
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "feature_count": len(feature_cols)
            })

            print("训练 X 坐标模型...")
            self.model_x = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                                 random_state=42, n_jobs=-1)
            self.model_x.fit(X_train_s, y_x_train)

            print("训练 Y 坐标模型...")
            self.model_y = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                                 random_state=42, n_jobs=-1)
            self.model_y.fit(X_train_s, y_y_train)

            # 预测与评估
            pred_x = self.model_x.predict(X_test_s)
            pred_y = self.model_y.predict(X_test_s)
            r2_x = r2_score(y_x_test, pred_x)
            r2_y = r2_score(y_y_test, pred_y)
            rmse_x = np.sqrt(mean_squared_error(y_x_test, pred_x))
            rmse_y = np.sqrt(mean_squared_error(y_y_test, pred_y))
            mlflow.log_metrics({"r2_x": r2_x, "r2_y": r2_y, "rmse_x": rmse_x, "rmse_y": rmse_y})

            # 特征重要性
            importances = self.model_x.feature_importances_
            for name, imp in zip(feature_cols, importances):
                mlflow.log_metric(f"feat_imp_{name}", imp)
            # 绘制并保存重要性图
            self._plot_importance(feature_cols, importances)
            mlflow.log_artifact("feature_importance.png")

            # 保存模型到 MLflow
            mlflow.sklearn.log_model(self.model_x, "model_x")
            mlflow.sklearn.log_model(self.model_y, "model_y")

            print(f"MLflow Run ID: {run.info.run_id}")
            print(f"X 模型 R²: {r2_x:.4f}, RMSE: {rmse_x:.2f}px")
            print(f"Y 模型 R²: {r2_y:.4f}, RMSE: {rmse_y:.2f}px")

        # 保存到本地
        joblib.dump(self.model_x, 'model_x.pkl')
        joblib.dump(self.model_y, 'model_y.pkl')
        joblib.dump(self.scaler, 'scaler.pkl')
        print("模型已保存至本地: model_x.pkl, model_y.pkl, scaler.pkl")
        return self.model_x, self.model_y

    def _plot_importance(self, names, importances):
        plt.figure(figsize=(8,5))
        indices = np.argsort(importances)[::-1]
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [names[i] for i in indices])
        plt.xlabel("Feature Importance")
        plt.title("RandomForest Feature Importance (X model)")
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()

    def load_models(self):
        if all(os.path.exists(f) for f in ['model_x.pkl', 'model_y.pkl', 'scaler.pkl']):
            self.model_x = joblib.load('model_x.pkl')
            self.model_y = joblib.load('model_y.pkl')
            self.scaler = joblib.load('scaler.pkl')
            return True
        return False

    def predict(self, features):
        if self.model_x is None:
            self.load_models()
        dx, dy = features['dx'], features['dy']
        vec = [[
            features['x'], features['y'], dx, dy,
            features['velocity'], features['dt'],
            dx/(dy+1e-6), features['velocity']*features['dt'],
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
    from pydantic import BaseModel, Field
    import uvicorn

    app = FastAPI(title="鼠标轨迹预测API")
    predictor = MouseMovementPredictor()
    if not predictor.load_models():
        print("警告：模型未加载，请先执行训练（菜单选项1或3）")

    class MouseFeatures(BaseModel):
        x: float; y: float; dx: float; dy: float
        velocity: float; dt: float

    class PredictionResponse(BaseModel):
        predicted_x: float
        predicted_y: float
        timestamp: str

    @app.get("/health")
    def health():
        return {"status": "healthy", "models_loaded": predictor.model_x is not None}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(f: MouseFeatures):
        if predictor.model_x is None:
            raise HTTPException(status_code=503, detail="模型未加载")
        result = predictor.predict(f.dict())
        result['timestamp'] = datetime.now().isoformat()
        return result

    @app.get("/")
    def root():
        return {"message": "Mouse Movement Prediction API"}

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")


# ==================== 第四部分：Streamlit 仪表盘 ====================
def streamlit_app():
    """Streamlit 仪表盘主函数（仅在 streamlit 模式下运行）"""
    import streamlit as st
    import requests
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import time

    st.set_page_config(page_title="鼠标轨迹预测系统", layout="wide")
    st.title("🖱️ 鼠标轨迹预测系统")
    st.markdown("---")

    API_URL = "http://localhost:8000"

    # 侧边栏检查 API 状态
    with st.sidebar:
        st.header("控制面板")
        try:
            resp = requests.get(f"{API_URL}/health", timeout=2)
            if resp.status_code == 200 and resp.json().get("models_loaded"):
                st.success("✅ API 服务已连接，模型已加载")
                api_ok = True
            else:
                st.error("❌ API 服务异常或模型未加载")
                api_ok = False
        except:
            st.error("❌ 无法连接 API 服务，请先启动 FastAPI（运行本脚本选择选项1）")
            api_ok = False

        if api_ok:
            st.subheader("模型信息")
            st.write("类型: RandomForestRegressor")
            st.write("特征数: 9")

        n_points = st.slider("模拟轨迹点数", 20, 200, 50)
        speed = st.slider("移动速度强度", 50, 500, 200)

    if not api_ok:
        st.stop()

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("实时轨迹预测")
        chart_placeholder = st.empty()
    with col2:
        st.subheader("统计信息")
        stats_placeholder = st.empty()

    if st.button("开始实时预测", type="primary"):
        actual_x, actual_y = [500], [400]
        pred_x, pred_y = [], []
        errors = []
        progress = st.progress(0)

        for i in range(n_points):
            dx = np.random.normal(0, speed/20)
            dy = np.random.normal(0, speed/20)
            new_x = np.clip(actual_x[-1] + dx, 0, 1920)
            new_y = np.clip(actual_y[-1] + dy, 0, 1080)
            actual_x.append(new_x)
            actual_y.append(new_y)

            features = {
                'x': actual_x[-2], 'y': actual_y[-2],
                'dx': dx, 'dy': dy,
                'velocity': np.hypot(dx, dy)/0.016,
                'dt': 16
            }
            try:
                resp = requests.post(f"{API_URL}/predict", json=features, timeout=1)
                if resp.status_code == 200:
                    pred = resp.json()
                    pred_x.append(pred['predicted_x'])
                    pred_y.append(pred['predicted_y'])
                    err = np.hypot(new_x - pred['predicted_x'], new_y - pred['predicted_y'])
                    errors.append(err)
            except:
                pass

            # 绘图
            fig = make_subplots(rows=1, cols=1)
            fig.add_trace(go.Scatter(x=actual_x, y=actual_y, mode='lines+markers',
                                     name='实际轨迹', line=dict(color='blue', width=2)))
            if pred_x:
                fig.add_trace(go.Scatter(x=pred_x, y=pred_y, mode='lines+markers',
                                         name='预测轨迹', line=dict(color='red', width=2, dash='dash')))
            fig.update_layout(height=500)
            chart_placeholder.plotly_chart(fig, use_container_width=True)

            if errors:
                stats_placeholder.metric("平均预测误差", f"{np.mean(errors):.2f} 像素")
            progress.progress((i+1)/n_points)
            time.sleep(0.03)

        st.success("预测完成！")
        st.balloons()


# ==================== 第五部分：主菜单与进程控制 ====================
def show_menu():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║             鼠标轨迹预测系统 - 完整版                         ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  请选择运行模式:                                             ║
    ║    [1] 训练模型（MLflow记录）并启动 FastAPI 服务              ║
    ║    [2] 启动 Streamlit 可视化仪表盘（自动打开新窗口）          ║
    ║    [3] 仅训练模型（不启动API）                               ║
    ║    [4] 测试 API 健康状态（需先启动 FastAPI）                  ║
    ║    [5] 退出                                                  ║
    ║                                                              ║
    ║  提示: 选项1会阻塞终端，请在新终端中运行选项2。                ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

def main():
    if IS_STREAMLIT:
        # 由 streamlit run 启动，直接运行仪表盘
        streamlit_app()
        return

    while True:
        show_menu()
        choice = input("请输入选项 [1-5]: ").strip()
        if choice == '1':
            print("\n开始训练模型...")
            predictor = MouseMovementPredictor()
            predictor.train()
            print("\n启动 FastAPI 服务...")
            run_fastapi()   # 阻塞
            break
        elif choice == '2':
            print("\n正在启动 Streamlit 仪表盘...")
            # 通过子进程启动 streamlit，并传递环境变量避免递归菜单
            env = os.environ.copy()
            env["STREAMLIT_RUN"] = "1"
            # 获取当前脚本的绝对路径
            script_path = os.path.abspath(__file__)
            cmd = ["streamlit", "run", script_path, "--", "--streamlit"]
            try:
                subprocess.run(cmd, env=env)
            except KeyboardInterrupt:
                print("\nStreamlit 服务已停止")
            except FileNotFoundError:
                print("错误：未找到 streamlit 命令，请先安装: pip install streamlit")
            input("按回车键返回菜单...")
        elif choice == '3':
            print("\n仅训练模型...")
            predictor = MouseMovementPredictor()
            predictor.train()
            print("训练完成。")
            input("按回车键返回菜单...")
        elif choice == '4':
            print("\n测试 API 健康状态...")
            import requests
            try:
                resp = requests.get("http://localhost:8000/health", timeout=2)
                if resp.status_code == 200:
                    data = resp.json()
                    print(f"✅ API 正常，模型已加载: {data['models_loaded']}")
                else:
                    print(f"❌ API 返回状态码: {resp.status_code}")
            except Exception as e:
                print(f"❌ 无法连接 API: {e}")
            input("按回车键返回菜单...")
        elif choice == '5':
            print("再见！")
            sys.exit(0)
        else:
            print("无效选项，请重新输入。")


if __name__ == "__main__":
    main()