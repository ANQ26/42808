"""
需求预测算法模块
实现多尺度出租车需求预测，包括短期实时预测和中长期趋势预测
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging
from abc import ABC, abstractmethod
from collections import defaultdict

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """
    预测结果类
    """
    grid_id: str
    timestamp: datetime
    prediction_time: datetime
    
    horizon_minutes: int
    predicted_demand: float
    lower_bound: float
    upper_bound: float
    
    confidence: float
    model_type: str
    model_version: str
    
    features: Dict[str, Any]
    feature_importance: Dict[str, float]
    
    historical_demand: List[float]
    trend: float
    seasonal: float
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'grid_id': self.grid_id,
            'timestamp': self.timestamp.isoformat(),
            'prediction_time': self.prediction_time.isoformat(),
            'horizon_minutes': self.horizon_minutes,
            'predicted_demand': self.predicted_demand,
            'confidence_interval': {
                'lower': self.lower_bound,
                'upper': self.upper_bound
            },
            'confidence': self.confidence,
            'model_type': self.model_type,
            'model_version': self.model_version,
            'features': self.features,
            'feature_importance': self.feature_importance,
            'historical_demand': self.historical_demand,
            'trend': self.trend,
            'seasonal': self.seasonal
        }


class BasePredictor(ABC):
    """
    预测器基类
    """
    
    def __init__(self, name: str, horizon: int = 60):
        """
        初始化预测器
        
        Args:
            name: 预测器名称
            horizon: 预测时间范围（分钟）
        """
        self.name = name
        self.horizon = horizon
        self.is_trained = False
        self.model_params = {}
        self.feature_importance = {}
        logger.info(f"初始化预测器: {name}, 预测范围: {horizon}分钟")
    
    @abstractmethod
    def train(self, historical_data: List[Dict[str, Any]], 
              features: List[str] = None) -> bool:
        """
        训练模型
        
        Args:
            historical_data: 历史数据
            features: 特征列表
            
        Returns:
            训练是否成功
        """
        pass
    
    @abstractmethod
    def predict(self, current_data: Dict[str, Any], 
                horizon: int = None) -> PredictionResult:
        """
        执行预测
        
        Args:
            current_data: 当前数据
            horizon: 预测范围
            
        Returns:
            预测结果
        """
        pass
    
    @abstractmethod
    def evaluate(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估指标
        """
        pass


class MovingAveragePredictor(BasePredictor):
    """
    移动平均预测器
    适用于短期实时预测
    """
    
    def __init__(self, name: str = "MovingAverage", horizon: int = 60,
                 window_size: int = 10, use_exponential: bool = True):
        """
        初始化移动平均预测器
        
        Args:
            name: 预测器名称
            horizon: 预测范围
            window_size: 窗口大小
            use_exponential: 是否使用指数移动平均
        """
        super().__init__(name, horizon)
        self.window_size = window_size
        self.use_exponential = use_exponential
        self.historical_demand = []
        self.alpha = 2.0 / (window_size + 1) if use_exponential else 1.0 / window_size
        self.model_params = {
            'window_size': window_size,
            'use_exponential': use_exponential,
            'alpha': self.alpha
        }
    
    def train(self, historical_data: List[Dict[str, Any]], 
              features: List[str] = None) -> bool:
        """
        训练模型（移动平均不需要传统训练）
        
        Args:
            historical_data: 历史数据
            features: 特征列表
            
        Returns:
            训练是否成功
        """
        if not historical_data:
            logger.warning("没有历史数据用于训练")
            return False
        
        # 提取历史需求数据
        self.historical_demand = [
            d.get('demand', 0) for d in historical_data
        ]
        
        self.is_trained = True
        logger.info(f"移动平均预测器训练完成，历史数据点: {len(self.historical_demand)}")
        return True
    
    def predict(self, current_data: Dict[str, Any], 
                horizon: int = None) -> PredictionResult:
        """
        执行预测
        
        Args:
            current_data: 当前数据
            horizon: 预测范围
            
        Returns:
            预测结果
        """
        horizon = horizon or self.horizon
        
        # 获取最新的需求数据
        current_demand = current_data.get('demand', 0)
        
        # 合并历史数据和当前数据
        all_demand = self.historical_demand + [current_demand]
        
        # 计算移动平均
        if self.use_exponential:
            # 指数移动平均
            if len(all_demand) == 0:
                predicted = 0
            elif len(all_demand) == 1:
                predicted = all_demand[0]
            else:
                predicted = all_demand[0]
                for d in all_demand[1:]:
                    predicted = self.alpha * d + (1 - self.alpha) * predicted
        else:
            # 简单移动平均
            window = all_demand[-self.window_size:] if len(all_demand) >= self.window_size else all_demand
            predicted = np.mean(window) if window else 0
        
        # 计算置信区间（基于历史方差）
        if len(all_demand) > 1:
            std_dev = np.std(all_demand[-self.window_size:]) if len(all_demand) >= self.window_size else np.std(all_demand)
            lower_bound = predicted - 1.96 * std_dev
            upper_bound = predicted + 1.96 * std_dev
            confidence = max(0.5, 1 - std_dev / (predicted + 1))
        else:
            lower_bound = predicted * 0.8
            upper_bound = predicted * 1.2
            confidence = 0.6
        
        # 计算趋势和季节性
        if len(all_demand) >= 24:
            recent = all_demand[-24:]
            trend = (recent[-1] - recent[0]) / len(recent)
            seasonal = 0  # 简单模型不计算季节性
        else:
            trend = 0
            seasonal = 0
        
        # 创建预测结果
        result = PredictionResult(
            grid_id=current_data.get('grid_id', 'unknown'),
            timestamp=current_data.get('timestamp', datetime.now()),
            prediction_time=current_data.get('timestamp', datetime.now()) + timedelta(minutes=horizon),
            horizon_minutes=horizon,
            predicted_demand=float(predicted),
            lower_bound=float(max(0, lower_bound)),
            upper_bound=float(upper_bound),
            confidence=float(confidence),
            model_type="MovingAverage",
            model_version="1.0",
            features=current_data,
            feature_importance={'historical_demand': 1.0},
            historical_demand=all_demand[-20:],
            trend=float(trend),
            seasonal=float(seasonal)
        )
        
        logger.debug(f"移动平均预测: 预测值={predicted:.2f}, 置信度={confidence:.2f}")
        return result
    
    def evaluate(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估指标
        """
        if not test_data:
            return {}
        
        # 提取实际值和预测值
        actuals = []
        predictions = []
        
        for i in range(len(test_data) - 1):
            current = test_data[i]
            next_point = test_data[i + 1]
            
            # 预测
            prediction = self.predict(current, horizon=15)
            predictions.append(prediction.predicted_demand)
            actuals.append(next_point.get('demand', 0))
        
        if not actuals:
            return {}
        
        # 计算评估指标
        actuals = np.array(actuals)
        predictions = np.array(predictions)
        
        # MAE
        mae = np.mean(np.abs(actuals - predictions))
        
        # RMSE
        rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
        
        # MAPE
        mape = np.mean(np.abs((actuals - predictions) / (actuals + 1e-10))) * 100
        
        # R2
        ss_total = np.sum((actuals - np.mean(actuals)) ** 2)
        ss_residual = np.sum((actuals - predictions) ** 2)
        r2 = 1 - (ss_residual / (ss_total + 1e-10))
        
        metrics = {
            'MAE': float(mae),
            'RMSE': float(rmse),
            'MAPE': float(mape),
            'R2': float(r2)
        }
        
        logger.info(f"移动平均模型评估结果: MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%, R2={r2:.2f}")
        return metrics


class ARIMAPredictor(BasePredictor):
    """
    ARIMA 预测器
    适用于中长期趋势预测
    """
    
    def __init__(self, name: str = "ARIMA", horizon: int = 1440,
                 p: int = 1, d: int = 1, q: int = 1):
        """
        初始化 ARIMA 预测器
        
        Args:
            name: 预测器名称
            horizon: 预测范围（分钟）
            p: AR 阶数
            d: 差分阶数
            q: MA 阶数
        """
        super().__init__(name, horizon)
        self.p = p
        self.d = d
        self.q = q
        self.model_params = {'p': p, 'd': d, 'q': q}
        self.historical_data = []
        self.ar_coefficients = []
        self.ma_coefficients = []
        self.constant = 0.0
    
    def train(self, historical_data: List[Dict[str, Any]], 
              features: List[str] = None) -> bool:
        """
        训练 ARIMA 模型
        
        Args:
            historical_data: 历史数据
            features: 特征列表
            
        Returns:
            训练是否成功
        """
        if not historical_data or len(historical_data) < self.p + self.d + self.q:
            logger.warning(f"历史数据不足，需要至少 {self.p + self.d + self.q} 个数据点")
            return False
        
        # 提取需求数据
        self.historical_data = [
            d.get('demand', 0) for d in historical_data
        ]
        
        # 简单实现：使用线性回归估计 AR 系数
        # 实际应用中应该使用更复杂的算法或专业库
        
        # 差分
        differenced = self._differences(np.array(self.historical_data), self.d)
        
        # 估计 AR 系数（使用 Yule-Walker 方程的简化版本）
        if self.p > 0 and len(differenced) > self.p:
            # 构建自相关矩阵
            X = []
            y = []
            for i in range(self.p, len(differenced)):
                X.append(differenced[i - self.p:i])
                y.append(differenced[i])
            
            X = np.array(X)
            y = np.array(y)
            
            # 最小二乘估计
            if len(X) > 0 and X.shape[0] >= X.shape[1]:
                try:
                    self.ar_coefficients = np.linalg.lstsq(X, y, rcond=None)[0].tolist()
                except:
                    self.ar_coefficients = [0.1] * self.p
            else:
                self.ar_coefficients = [0.1] * self.p
        
        # MA 系数简化为常数
        self.ma_coefficients = [0.05] * self.q if self.q > 0 else []
        
        # 常数项
        self.constant = np.mean(differenced) if len(differenced) > 0 else 0
        
        self.is_trained = True
        logger.info(f"ARIMA 模型训练完成，参数: p={self.p}, d={self.d}, q={self.q}")
        return True
    
    def _differences(self, data: np.ndarray, d: int) -> np.ndarray:
        """
        执行差分
        
        Args:
            data: 原始数据
            d: 差分阶数
            
        Returns:
            差分后的数据
        """
        result = data.copy()
        for _ in range(d):
            if len(result) > 1:
                result = np.diff(result)
            else:
                break
        return result
    
    def _inverse_differences(self, data: np.ndarray, 
                              initial_values: List[float], d: int) -> np.ndarray:
        """
        逆差分
        
        Args:
            data: 差分后的数据
            initial_values: 初始值
            d: 差分阶数
            
        Returns:
            逆差分后的数据
        """
        result = data.copy()
        for i in range(d):
            if i < len(initial_values):
                result = np.cumsum(np.insert(result, 0, initial_values[i]))
            else:
                result = np.cumsum(result)
        return result
    
    def predict(self, current_data: Dict[str, Any], 
                horizon: int = None) -> PredictionResult:
        """
        执行 ARIMA 预测
        
        Args:
            current_data: 当前数据
            horizon: 预测范围
            
        Returns:
            预测结果
        """
        horizon = horizon or self.horizon
        
        if not self.is_trained:
            logger.warning("模型未训练，无法预测")
            return self._create_empty_result(current_data, horizon)
        
        # 获取当前需求
        current_demand = current_data.get('demand', 0)
        
        # 合并历史数据
        all_data = self.historical_data + [current_demand]
        
        # 简单预测：基于历史趋势
        if len(all_data) >= 2:
            # 计算近期趋势
            recent = all_data[-min(24, len(all_data)):]
            trend = (recent[-1] - recent[0]) / len(recent)
            
            # 预测值 = 当前值 + 趋势 * 预测步数
            # 假设每步 15 分钟
            steps = horizon // 15
            predicted = current_demand + trend * steps
            
            # 加入季节性因素（简化版）
            if len(all_data) >= 96:  # 一天的 15 分钟间隔数据
                hour = current_data.get('timestamp', datetime.now()).hour
                # 简单的日内模式
                if 7 <= hour < 9 or 17 <= hour < 19:
                    # 高峰时段
                    predicted *= 1.3
                elif 12 <= hour < 14:
                    # 午间高峰
                    predicted *= 1.1
                elif 0 <= hour < 6:
                    # 夜间低谷
                    predicted *= 0.5
        else:
            predicted = current_demand
            trend = 0
        
        # 计算置信区间
        if len(all_data) > 1:
            std_dev = np.std(all_data[-24:]) if len(all_data) >= 24 else np.std(all_data)
            lower_bound = predicted - 1.96 * std_dev * np.sqrt(steps if 'steps' in locals() else 1)
            upper_bound = predicted + 1.96 * std_dev * np.sqrt(steps if 'steps' in locals() else 1)
            confidence = max(0.4, 1 - std_dev / (predicted + 1))
        else:
            lower_bound = predicted * 0.7
            upper_bound = predicted * 1.3
            confidence = 0.5
        
        # 创建预测结果
        result = PredictionResult(
            grid_id=current_data.get('grid_id', 'unknown'),
            timestamp=current_data.get('timestamp', datetime.now()),
            prediction_time=current_data.get('timestamp', datetime.now()) + timedelta(minutes=horizon),
            horizon_minutes=horizon,
            predicted_demand=float(max(0, predicted)),
            lower_bound=float(max(0, lower_bound)),
            upper_bound=float(upper_bound),
            confidence=float(confidence),
            model_type="ARIMA",
            model_version="1.0",
            features=current_data,
            feature_importance={
                'ar_coefficients': len(self.ar_coefficients),
                'ma_coefficients': len(self.ma_coefficients),
                'constant': self.constant
            },
            historical_demand=all_data[-30:],
            trend=float(trend if 'trend' in locals() else 0),
            seasonal=0.1
        )
        
        logger.debug(f"ARIMA 预测: 预测值={predicted:.2f}, 置信度={confidence:.2f}")
        return result
    
    def _create_empty_result(self, current_data: Dict[str, Any], horizon: int) -> PredictionResult:
        """
        创建空的预测结果
        
        Args:
            current_data: 当前数据
            horizon: 预测范围
            
        Returns:
            空预测结果
        """
        return PredictionResult(
            grid_id=current_data.get('grid_id', 'unknown'),
            timestamp=current_data.get('timestamp', datetime.now()),
            prediction_time=current_data.get('timestamp', datetime.now()) + timedelta(minutes=horizon),
            horizon_minutes=horizon,
            predicted_demand=current_data.get('demand', 0),
            lower_bound=0,
            upper_bound=current_data.get('demand', 0) * 2,
            confidence=0.0,
            model_type="ARIMA",
            model_version="1.0",
            features=current_data,
            feature_importance={},
            historical_demand=[],
            trend=0,
            seasonal=0
        )
    
    def evaluate(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估指标
        """
        if not test_data:
            return {}
        
        actuals = []
        predictions = []
        
        # 简化评估
        for i in range(len(test_data) - 1):
            current = test_data[i]
            next_point = test_data[i + 1]
            
            prediction = self.predict(current, horizon=60)
            predictions.append(prediction.predicted_demand)
            actuals.append(next_point.get('demand', 0))
        
        if not actuals:
            return {}
        
        actuals = np.array(actuals)
        predictions = np.array(predictions)
        
        mae = np.mean(np.abs(actuals - predictions))
        rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
        mape = np.mean(np.abs((actuals - predictions) / (actuals + 1e-10))) * 100
        
        metrics = {
            'MAE': float(mae),
            'RMSE': float(rmse),
            'MAPE': float(mape)
        }
        
        logger.info(f"ARIMA 模型评估结果: MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%")
        return metrics


class HybridPredictor(BasePredictor):
    """
    混合预测器
    组合多种预测模型以提高预测精度
    """
    
    def __init__(self, name: str = "Hybrid", horizon: int = 60,
                 predictors: List[BasePredictor] = None,
                 weights: List[float] = None):
        """
        初始化混合预测器
        
        Args:
            name: 预测器名称
            horizon: 预测范围
            predictors: 基础预测器列表
            weights: 权重列表
        """
        super().__init__(name, horizon)
        
        # 默认使用移动平均和 ARIMA
        self.predictors = predictors or [
            MovingAveragePredictor(horizon=horizon),
            ARIMAPredictor(horizon=horizon, p=2, d=1, q=1)
        ]
        
        # 默认权重
        if weights and len(weights) == len(self.predictors):
            self.weights = np.array(weights)
        else:
            self.weights = np.ones(len(self.predictors)) / len(self.predictors)
        
        self.model_params = {
            'predictor_count': len(self.predictors),
            'weights': self.weights.tolist()
        }
    
    def train(self, historical_data: List[Dict[str, Any]], 
              features: List[str] = None) -> bool:
        """
        训练所有基础预测器
        
        Args:
            historical_data: 历史数据
            features: 特征列表
            
        Returns:
            训练是否成功
        """
        if not historical_data:
            return False
        
        logger.info(f"开始训练混合预测器，共 {len(self.predictors)} 个基础模型")
        
        all_success = True
        for i, predictor in enumerate(self.predictors):
            success = predictor.train(historical_data, features)
            if not success:
                logger.warning(f"预测器 {predictor.name} 训练失败")
                all_success = False
        
        self.is_trained = all_success
        
        # 基于验证数据调整权重
        if len(historical_data) > 20:
            self._optimize_weights(historical_data)
        
        logger.info(f"混合预测器训练完成，状态: {'成功' if all_success else '部分失败'}")
        return all_success
    
    def _optimize_weights(self, historical_data: List[Dict[str, Any]]) -> None:
        """
        优化预测器权重
        
        Args:
            historical_data: 历史数据
        """
        # 使用后半部分数据作为验证集
        split_idx = int(len(historical_data) * 0.7)
        train_data = historical_data[:split_idx]
        val_data = historical_data[split_idx:]
        
        if len(val_data) < 2:
            return
        
        # 重新训练
        for predictor in self.predictors:
            predictor.train(train_data)
        
        # 计算每个预测器的误差
        errors = []
        for predictor in self.predictors:
            predictor_errors = []
            for i in range(len(val_data) - 1):
                current = val_data[i]
                next_point = val_data[i + 1]
                
                prediction = predictor.predict(current, horizon=15)
                actual = next_point.get('demand', 0)
                error = abs(prediction.predicted_demand - actual)
                predictor_errors.append(error)
            
            avg_error = np.mean(predictor_errors) if predictor_errors else float('inf')
            errors.append(avg_error)
        
        # 基于误差计算权重（误差越小，权重越大）
        errors = np.array(errors)
        # 避免除零
        errors = np.maximum(errors, 1e-10)
        # 逆误差作为权重
        inverse_errors = 1.0 / errors
        # 归一化
        self.weights = inverse_errors / np.sum(inverse_errors)
        
        logger.info(f"优化后的权重: {self.weights}")
        self.model_params['weights'] = self.weights.tolist()
    
    def predict(self, current_data: Dict[str, Any], 
                horizon: int = None) -> PredictionResult:
        """
        执行混合预测
        
        Args:
            current_data: 当前数据
            horizon: 预测范围
            
        Returns:
            预测结果
        """
        horizon = horizon or self.horizon
        
        # 获取所有预测器的预测结果
        predictions = []
        confidences = []
        all_features = {}
        all_importance = {}
        
        for i, predictor in enumerate(self.predictors):
            pred = predictor.predict(current_data, horizon)
            predictions.append(pred.predicted_demand)
            confidences.append(pred.confidence)
            
            # 收集特征和重要性
            all_features[predictor.name] = pred.features
            all_importance[predictor.name] = pred.feature_importance
        
        # 加权平均
        predictions = np.array(predictions)
        weighted_prediction = np.dot(predictions, self.weights)
        
        # 计算加权置信区间
        # 简化：使用加权方差
        mean_pred = np.mean(predictions)
        variance = np.var(predictions)
        std_dev = np.sqrt(variance)
        
        lower_bound = weighted_prediction - 1.96 * std_dev
        upper_bound = weighted_prediction + 1.96 * std_dev
        
        # 加权置信度
        weighted_confidence = np.dot(np.array(confidences), self.weights)
        
        # 创建预测结果
        result = PredictionResult(
            grid_id=current_data.get('grid_id', 'unknown'),
            timestamp=current_data.get('timestamp', datetime.now()),
            prediction_time=current_data.get('timestamp', datetime.now()) + timedelta(minutes=horizon),
            horizon_minutes=horizon,
            predicted_demand=float(max(0, weighted_prediction)),
            lower_bound=float(max(0, lower_bound)),
            upper_bound=float(upper_bound),
            confidence=float(weighted_confidence),
            model_type="Hybrid",
            model_version="1.0",
            features={
                'current_data': current_data,
                'predictor_outputs': all_features
            },
            feature_importance={
                'predictor_weights': dict(zip([p.name for p in self.predictors], self.weights.tolist())),
                'individual_importance': all_importance
            },
            historical_demand=[],
            trend=0.0,
            seasonal=0.0
        )
        
        logger.debug(f"混合预测: 预测值={weighted_prediction:.2f}, 置信度={weighted_confidence:.2f}")
        return result
    
    def evaluate(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估指标
        """
        if not test_data:
            return {}
        
        actuals = []
        predictions = []
        
        for i in range(len(test_data) - 1):
            current = test_data[i]
            next_point = test_data[i + 1]
            
            prediction = self.predict(current, horizon=15)
            predictions.append(prediction.predicted_demand)
            actuals.append(next_point.get('demand', 0))
        
        if not actuals:
            return {}
        
        actuals = np.array(actuals)
        predictions = np.array(predictions)
        
        mae = np.mean(np.abs(actuals - predictions))
        rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
        mape = np.mean(np.abs((actuals - predictions) / (actuals + 1e-10))) * 100
        
        # 同时评估各个基础预测器
        individual_metrics = {}
        for predictor in self.predictors:
            individual_metrics[predictor.name] = predictor.evaluate(test_data)
        
        metrics = {
            'MAE': float(mae),
            'RMSE': float(rmse),
            'MAPE': float(mape),
            'individual_metrics': individual_metrics
        }
        
        logger.info(f"混合模型评估结果: MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%")
        return metrics


class MultiScalePredictor:
    """
    多尺度预测器
    支持不同时间尺度和空间尺度的需求预测
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化多尺度预测器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 定义不同预测范围的预测器
        self.predictors = {
            'short_term': {
                '15min': HybridPredictor(name="Hybrid_15min", horizon=15),
                '30min': HybridPredictor(name="Hybrid_30min", horizon=30),
                '60min': HybridPredictor(name="Hybrid_60min", horizon=60),
            },
            'medium_term': {
                '24h': ARIMAPredictor(name="ARIMA_24h", horizon=1440, p=3, d=1, q=2),
            },
            'long_term': {
                '7d': ARIMAPredictor(name="ARIMA_7d", horizon=10080, p=7, d=1, q=3),
            }
        }
        
        # 空间尺度配置
        self.spatial_scales = {
            'grid': 500,  # 500米网格
            'district': 2000,  # 2公里区域
            'city': 10000,  # 10公里城市级
        }
        
        logger.info("多尺度预测器初始化完成")
    
    def train_all(self, historical_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, bool]:
        """
        训练所有预测器
        
        Args:
            historical_data: 按空间尺度分组的历史数据
            
        Returns:
            训练结果
        """
        results = {}
        
        for term_type, term_predictors in self.predictors.items():
            for scale_name, predictor in term_predictors.items():
                # 尝试获取对应的数据
                data = historical_data.get(scale_name, historical_data.get('default', []))
                if data:
                    success = predictor.train(data)
                    results[f"{term_type}_{scale_name}"] = success
                else:
                    logger.warning(f"没有数据用于训练 {term_type}_{scale_name}")
                    results[f"{term_type}_{scale_name}"] = False
        
        logger.info(f"所有预测器训练完成，成功: {sum(results.values())}/{len(results)}")
        return results
    
    def predict_multi_scale(self, current_data: Dict[str, Any],
                            terms: List[str] = None) -> Dict[str, PredictionResult]:
        """
        多尺度预测
        
        Args:
            current_data: 当前数据
            terms: 要预测的时间尺度列表
            
        Returns:
            各尺度的预测结果
        """
        if terms is None:
            terms = ['short_term', 'medium_term', 'long_term']
        
        results = {}
        
        for term_type in terms:
            if term_type in self.predictors:
                for scale_name, predictor in self.predictors[term_type].items():
                    try:
                        result = predictor.predict(current_data)
                        results[f"{term_type}_{scale_name}"] = result
                    except Exception as e:
                        logger.error(f"预测 {term_type}_{scale_name} 失败: {e}")
        
        return results
    
    def get_prediction_summary(self, current_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        获取预测摘要
        
        Args:
            current_data: 当前数据
            
        Returns:
            预测摘要
        """
        predictions = self.predict_multi_scale(current_data)
        
        summary = {
            'grid_id': current_data.get('grid_id', 'unknown'),
            'timestamp': current_data.get('timestamp', datetime.now()).isoformat(),
            'predictions': {}
        }
        
        for key, pred in predictions.items():
            summary['predictions'][key] = {
                'predicted_demand': pred.predicted_demand,
                'confidence': pred.confidence,
                'horizon_minutes': pred.horizon_minutes,
                'confidence_interval': {
                    'lower': pred.lower_bound,
                    'upper': pred.upper_bound
                }
            }
        
        # 添加趋势分析
        short_term_preds = [p for k, p in predictions.items() if 'short_term' in k]
        if short_term_preds:
            short_trend = 'increasing' if short_term_preds[-1].predicted_demand > short_term_preds[0].predicted_demand else 'decreasing'
            summary['trend'] = {
                'short_term': short_trend,
                'change_rate': (short_term_preds[-1].predicted_demand - short_term_preds[0].predicted_demand) / (short_term_preds[0].predicted_demand + 1e-10)
            }
        
        return summary


def create_predictor(model_type: str, **kwargs) -> BasePredictor:
    """
    工厂函数：创建预测器
    
    Args:
        model_type: 模型类型
        **kwargs: 模型参数
        
    Returns:
        预测器实例
    """
    if model_type == 'MovingAverage':
        return MovingAveragePredictor(**kwargs)
    elif model_type == 'ARIMA':
        return ARIMAPredictor(**kwargs)
    elif model_type == 'Hybrid':
        return HybridPredictor(**kwargs)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
