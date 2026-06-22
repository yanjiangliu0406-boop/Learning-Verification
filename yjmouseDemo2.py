"""
鼠标轨迹预测系统 - 单文件完整版（集成 MLflow 实验跟踪）
包含：数据采集、模型训练（MLflow记录）、FastAPI服务、Streamlit仪表盘
"""

import sys
import subprocess
import threading
import time
import queue
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional, List, Dict
import warnings
warnings.filterwarnings('ignore')

# ==================== 第一部分：数据采集器 ====================

class MouseDataCollector:
    """鼠标数据采集器"""

    def __init__(self, buffer_size=1000):
        self.points = []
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
                features = {
                    'timestamp': timestamp,
                    'x': x, 'y': y, 'dx': dx, 'dy': dy,
                    'velocity': np.hypot(dx, dy) / dt,
                    'dt': dt * 1000,
                    'acceleration': 0
                }

                if len(self.points) >= 2:
                    prev2_x, prev2_y, prev2_t = self.points[-2]
                    prev_dt = prev_t - prev2_t
                    if prev_dt > 0:
                        prev_velocity = np.hypot(prev_x - prev2_x, prev_y - prev2_y) / prev_dt
                        features['acceleration'] = (features['velocity'] - prev_velocity) / dt

                self.features_buffer.append(features)
                if len(self.features_buffer) > self.buffer_size:
                    self.features_buffer.pop(0)

        self.points.append((x, y, timestamp))
        self.data_queue.put((x, y, timestamp))

    def get_features_dataframe(self):
        if not self.features_buffer:
            return pd.DataFrame()
        df = pd.DataFrame(self.features_buffer)
        df['speed'] = df['velocity']
        df['direction'] = np.arctan2(df['dy'], df['dx'])
        df['distance'] = np.hypot(df['dx'], df['dy'])
        # 滑动窗口特征
        df['velocity_ma3'] = df['velocity'].rolling(window=3, min_periods=1).mean()
        df['velocity_std3'] = df['velocity'].rolling(window=3, min_periods=1).std().fillna(0)
        return df


# ==================== 第二部分：模型训练（含 MLflow） ====================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import mlflow
import mlflow.sklearn
import joblib
import os
import matplotlib.pyplot as plt

class MouseMovementPredictor:
    """鼠标移动预测模型（集成 MLflow 实验跟踪）"""

    def __init__(self):
        self.model_x = None
        self.model_y = None
        self.scaler = None

    def generate_synthetic_data(self, n_samples=5000):
        """生成训练数据"""
        np.random.seed(42)
        data = []
        for i in range(n_samples):
            x = np.random.uniform(0, 1920)
            y = np.random.uniform(0, 1080)
            dx = np.random.normal(0, 50) + 10 * np.sin(i / 100)
            dy = np.random.normal(0, 50) + 10 * np.cos(i / 100)
            velocity = np.hypot(dx, dy) / np.random.uniform(0.01, 0.05)
            dt = np.random.exponential(8)

            next_x = x + dx + np.random.normal(0, 5)
            next_y = y + dy + np.random.normal(0, 5)

            data.append({
                'x': x, 'y': y, 'dx': dx, 'dy': dy,
                'velocity': velocity, 'dt': dt,
                'target_x': next_x, 'target_y': next_y
            })
        return pd.DataFrame(data)

    def prepare_features(self, df):
        df['dx_dy_ratio'] = df['dx'] / (df['dy'] + 1e-6)
        df['velocity_dt'] = df['velocity'] * df['dt']
        df['distance'] = np.hypot(df['dx'], df['dy'])
        return df

    def train(self, df=None, experiment_name="MouseMovementPrediction"):
        """训练模型并使用 MLflow 记录实验"""
        # 设置 MLflow 实验
        mlflow.set_experiment(experiment_name)

        if df is None:
            df = self.generate_synthetic_data()
            print(f"生成合成数据: {len(df)} 条记录")

        df = self.prepare_features(df)
        feature_cols = ['x', 'y', 'dx', 'dy', 'velocity', 'dt',
                       'dx_dy_ratio', 'velocity_dt', 'distance']

        X = df[feature_cols]
        y_x = df['target_x']
        y_y = df['target_y']

        X_train, X_test, y_x_train, y_x_test, y_y_train, y_y_test = train_test_split(
            X, y_x, y_y, test_size=0.2, random_state=42
        )

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # 模型超参数
        n_estimators = 100
        max_depth = 10

        # 开始 MLflow run
        with mlflow.start_run(run_name="RandomForest_Both") as run:
            # 记录参数
            mlflow.log_params({
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "feature_count": len(feature_cols),
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "random_state": 42
            })

            # 训练 X 模型
            print("训练 X 坐标预测模型...")
            self.model_x = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1)
            self.model_x.fit(X_train_scaled, y_x_train)

            # 训练 Y 模型
            print("训练 Y 坐标预测模型...")
            self.model_y = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1)
            self.model_y.fit(X_train_scaled, y_y_train)

            # 预测
            pred_x = self.model_x.predict(X_test_scaled)
            pred_y = self.model_y.predict(X_test_scaled)

            # 计算指标
            r2_x = r2_score(y_x_test, pred_x)
            r2_y = r2_score(y_y_test, pred_y)
            rmse_x = np.sqrt(mean_squared_error(y_x_test, pred_x))
            rmse_y = np.sqrt(mean_squared_error(y_y_test, pred_y))
            mae_x = mean_absolute_error(y_x_test, pred_x)
            mae_y = mean_absolute_error(y_y_test, pred_y)
            combined_rmse = np.sqrt((rmse_x**2 + rmse_y**2) / 2)

            # 记录指标
            mlflow.log_metrics({
                "r2_score_x": r2_x,
                "r2_score_y": r2_y,
                "rmse_x": rmse_x,
                "rmse_y": rmse_y,
                "mae_x": mae_x,
                "mae_y": mae_y,
                "combined_rmse": combined_rmse
            })

            # 记录特征重要性（X 模型）
            importances = self.model_x.feature_importances_
            for name, imp in zip(feature_cols, importances):
                mlflow.log_metric(f"feature_importance_{name}", imp)

            # 记录模型
            mlflow.sklearn.log_model(self.model_x, "model_x")
            mlflow.sklearn.log_model(self.model_y, "model_y")
            mlflow.log_artifact("scaler.pkl")  # 将在保存后上传

            # 打印结果
            print(f"\n========== MLflow Run ID: {run.info.run_id} ==========")
            print(f"X 模型 - R2: {r2_x:.4f}, RMSE: {rmse_x:.2f}px, MAE: {mae_x:.2f}px")
            print(f"Y 模型 - R2: {r2_y:.4f}, RMSE: {rmse_y:.2f}px, MAE: {mae_y:.2f}px")
            print(f"综合 RMSE: {combined_rmse:.2f}px")
            print("==================================================\n")

        # 保存模型到本地
        joblib.dump(self.model_x, 'model_x.pkl')
        joblib.dump(self.model_y, 'model_y.pkl')
        joblib.dump(self.scaler, 'scaler.pkl')

        # 保存特征重要性图（可选）
        self._plot_feature_importance(feature_cols, importances)

        return self.model_x, self.model_y

    def _plot_feature_importance(self, feature_names, importances):
        """绘制特征重要性并保存为图片（MLflow 可记录）"""
        plt.figure(figsize=(8, 5))
        indices = np.argsort(importances)[::-1]
        plt.barh(range(len(indices)), importances[indices], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Feature Importance')
        plt.title('RandomForest Feature Importance (X model)')
        plt.tight_layout()
        plt.savefig('feature_importance.png')
        plt.close()
        mlflow.log_artifact('feature_importance.png')

    def load_models(self):
        if os.path.exists('model_x.pkl') and os.path.exists('model_y.pkl'):
            self.model_x = joblib.load('model_x.pkl')
            self.model_y = joblib.load('model_y.pkl')
            self.scaler = joblib.load('scaler.pkl')
            return True
        return False

    def predict(self, features):
        if self.model_x is None:
            self.load_models()

        feature_array = np.array([[
            features['x'], features['y'], features['dx'], features['dy'],
            features['velocity'], features['dt'],
            features.get('dx_dy_ratio', features['dx']/(features['dy']+1e-6)),
            features.get('velocity_dt', features['velocity']*features['dt']),
            features.get('distance', np.hypot(features['dx'], features['dy']))
        ]])

        feature_scaled = self.scaler.transform(feature_array)
        pred_x = self.model_x.predict(feature_scaled)[0]
        pred_y = self.model_y.predict(feature_scaled)[0]

        return {'predicted_x': float(pred_x), 'predicted_y': float(pred_y)}


# ==================== 第三部分：FastAPI 服务 ====================

def run_fastapi():
    """在独立线程中运行FastAPI服务"""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn

    app = FastAPI(title="鼠标轨迹预测API")
    predictor = MouseMovementPredictor()
    predictor.load_models()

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
    async def root():
        return {"message": "鼠标轨迹预测API", "status": "running"}

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(features: MouseFeatures):
        try:
            result = predictor.predict(features.dict())
            result['timestamp'] = datetime.now().isoformat()
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/model_info")
    async def model_info():
        return {
            "model_type": "RandomForestRegressor",
            "features": ["x", "y", "dx", "dy", "velocity", "dt"],
            "loaded": predictor.model_x is not None
        }

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


# ==================== 第四部分：Streamlit 仪表盘 ====================

def run_streamlit():
    """运行Streamlit仪表盘"""
    import streamlit as st
    import requests
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    st.set_page_config(page_title="鼠标轨迹预测系统", layout="wide")

    st.title("🖱️ 鼠标轨迹预测系统")
    st.markdown("---")

    API_URL = "http://localhost:8000"

    with st.sidebar:
        st.header("控制面板")
        try:
            response = requests.get(f"{API_URL}/health", timeout=2)
            if response.status_code == 200:
                st.success("✅ API服务已连接")
                api_ok = True
            else:
                st.error("❌ API服务异常")
                api_ok = False
        except:
            st.error("❌ 无法连接API服务（请确保FastAPI已启动）")
            api_ok = False

        st.markdown("---")
        if api_ok:
            try:
                info = requests.get(f"{API_URL}/model_info").json()
                st.subheader("模型信息")
                st.write(f"**类型:** {info['model_type']}")
                st.write(f"**状态:** {'已加载' if info['loaded'] else '未加载'}")
            except:
                pass

        st.markdown("---")
        n_points = st.slider("预测点数", 20, 200, 50)
        speed = st.slider("移动速度", 50, 500, 200)

    if api_ok:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("轨迹预测")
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
                new_x = actual_x[-1] + dx
                new_y = actual_y[-1] + dy
                new_x = np.clip(new_x, 0, 1920)
                new_y = np.clip(new_y, 0, 1080)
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
                        error = np.hypot(new_x - pred['predicted_x'], new_y - pred['predicted_y'])
                        errors.append(error)
                except:
                    pass

                fig = make_subplots(rows=1, cols=1)
                fig.add_trace(go.Scatter(x=actual_x, y=actual_y, mode='lines+markers',
                                        name='实际轨迹', line=dict(color='blue', width=2)))
                if pred_x and pred_y:
                    fig.add_trace(go.Scatter(x=pred_x, y=pred_y, mode='lines+markers',
                                            name='预测轨迹', line=dict(color='red', width=2, dash='dash')))
                fig.update_layout(height=500, title="鼠标移动轨迹")
                chart_placeholder.plotly_chart(fig, use_container_width=True)

                if errors:
                    stats_placeholder.metric("平均预测误差", f"{np.mean(errors):.2f} 像素")
                progress.progress((i+1)/n_points)
                time.sleep(0.03)
            st.success("预测完成!")
            st.balloons()
    else:
        st.warning("请先启动FastAPI服务（运行本程序时选择选项1）")

    with st.expander("📖 使用说明"):
        st.markdown("""
        ### 运行方式
        1. 首先运行本程序并选择选项1启动API服务（会自动训练模型并记录到MLflow）
        2. 在新终端运行 `mlflow ui` 查看实验记录（默认 http://localhost:5000）
        3. 然后运行本程序并选择选项2启动可视化仪表盘
        
        ### MLflow 实验跟踪
        - 训练过程中自动记录参数、指标、特征重要性、模型文件
        - 可以在 MLflow UI 中对比不同实验
        """)


# ==================== 第五部分：主程序 ====================

def main():
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║           鼠标轨迹预测系统 - 完整版（集成 MLflow）              ║
    ╠═══════════════════════════════════════════════════════════════╣
    ║  请选择运行模式:                                               ║
    ║                                                               ║
    ║    [1] 训练模型（MLflow记录） + 启动FastAPI服务                ║
    ║    [2] 启动Streamlit可视化仪表盘                               ║
    ║    [3] 仅训练模型（MLflow记录）                                ║
    ║    [4] 测试API（需要先启动服务）                               ║
    ║    [5] 查看MLflow实验指南                                      ║
    ║    [6] 退出                                                   ║
    ║                                                               ║
    ║  提示：运行选项1后，可打开新终端执行 `mlflow ui` 查看实验记录   ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)

    choice = input("请输入选项 [1-6]: ").strip()

    if choice == '1':
        print("\n正在训练模型（MLflow 实验记录中）...")
        predictor = MouseMovementPredictor()
        predictor.train()
        print("模型训练完成并已保存！")
        print("MLflow 实验数据保存在 ./mlruns 目录")
        print("\n正在启动FastAPI服务...")
        print("服务地址: http://localhost:8000")
        print("API文档: http://localhost:8000/docs")
        print("按 Ctrl+C 停止服务\n")
        run_fastapi()

    elif choice == '2':
        print("\n正在启动Streamlit仪表盘...")
        print("请在浏览器中打开显示的地址")
        run_streamlit()

    elif choice == '3':
        print("\n正在训练模型（MLflow 实验记录中）...")
        predictor = MouseMovementPredictor()
        predictor.train()
        print("模型训练完成！模型文件已保存: model_x.pkl, model_y.pkl, scaler.pkl")
        print("运行 'mlflow ui' 查看实验记录")

    elif choice == '4':
        print("\n测试API连接...")
        import requests
        try:
            resp = requests.get("http://localhost:8000/health")
            if resp.status_code == 200:
                print("✅ API服务正常运行")
                test_data = {
                    'x': 500, 'y': 400, 'dx': 10, 'dy': 5,
                    'velocity': 300, 'dt': 16
                }
                resp = requests.post("http://localhost:8000/predict", json=test_data)
                if resp.status_code == 200:
                    result = resp.json()
                    print(f"✅ 预测成功: {result}")
                else:
                    print(f"❌ 预测失败: {resp.status_code}")
            else:
                print("❌ API服务异常")
        except Exception as e:
            print(f"❌ 无法连接API服务: {e}")
            print("请先运行选项1启动服务")

    elif choice == '5':
        print("""
        ╔═══════════════════════════════════════════════════════════════╗
        ║                    MLflow 实验查看指南                        ║
        ╠═══════════════════════════════════════════════════════════════╣
        ║  1. 确保已训练过模型（选项1或3）                               ║
        ║  2. 打开新终端，在项目目录下运行:                              ║
        ║         mlflow ui --host 127.0.0.1 --port 5000                ║
        ║  3. 浏览器访问 http://localhost:5000                          ║
        ║  4. 在 MLflow UI 中可以看到:                                  ║
        ║      - 每次实验的运行记录（Run）                               ║
        ║      - 参数（Parameters）: n_estimators, max_depth 等         ║
        ║      - 指标（Metrics）: r2_score, rmse, mae                   ║
        ║      - 模型文件（Artifacts）: model_x, model_y, 特征重要性图   ║
        ║  5. 可以对比不同参数下的实验结果                               ║
        ╚═══════════════════════════════════════════════════════════════╝
        """)

    elif choice == '6':
        print("再见！")
        sys.exit(0)

    else:
        print("无效选项，请重新运行程序")


if __name__ == "__main__":
    main()

# Main Improvements (MLflow Integration)
# Added MLflow logging to the training function train():
# Start an experiment run via mlflow.start_run().
# Log hyperparameters including n_estimators, max_depth, feature_count and train_samples.
# Log evaluation metrics including r2_score_x, r2_score_y, rmse_x, rmse_y and combined_rmse.
# Record the importance value of each feature.
# Save model files to MLflow artifacts using log_model.
# Generate and store the feature importance chart named feature_importance.png.
# New menu option 5: Guide for viewing MLflow experiments.
# Prompt message: Remind users to launch mlflow ui to check experimental results after training completes.
