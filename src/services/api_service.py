"""
API 服务模块
提供 RESTful API 接口，支持需求预测、供需匹配、数据查询等功能
"""

import json
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
import hashlib

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class APIResponse:
    """
    API 响应类
    """
    success: bool
    data: Any
    message: str
    timestamp: str
    request_id: str
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'success': self.success,
            'data': self.data,
            'message': self.message,
            'timestamp': self.timestamp,
            'request_id': self.request_id
        }
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


class BaseAPIService(ABC):
    """
    API 服务基类
    """
    
    def __init__(self, service_name: str):
        """
        初始化 API 服务
        
        Args:
            service_name: 服务名称
        """
        self.service_name = service_name
        self.request_count = 0
        self.error_count = 0
        logger.info(f"初始化 API 服务: {service_name}")
    
    def _generate_request_id(self) -> str:
        """
        生成请求 ID
        
        Returns:
            请求 ID 字符串
        """
        timestamp = datetime.now().isoformat()
        random_str = hashlib.md5(f"{timestamp}_{self.request_count}".encode()).hexdigest()[:12]
        return f"req_{random_str}"
    
    def _create_response(self, success: bool, data: Any = None, 
                         message: str = "") -> APIResponse:
        """
        创建 API 响应
        
        Args:
            success: 是否成功
            data: 响应数据
            message: 消息
            
        Returns:
            API 响应对象
        """
        self.request_count += 1
        if not success:
            self.error_count += 1
        
        return APIResponse(
            success=success,
            data=data,
            message=message,
            timestamp=datetime.now().isoformat(),
            request_id=self._generate_request_id()
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取服务统计信息
        
        Returns:
            统计信息字典
        """
        return {
            'service_name': self.service_name,
            'total_requests': self.request_count,
            'error_count': self.error_count,
            'error_rate': self.error_count / max(1, self.request_count)
        }


class DemandPredictionAPI(BaseAPIService):
    """
    需求预测 API 服务
    """
    
    def __init__(self):
        """
        初始化需求预测 API
        """
        super().__init__("DemandPredictionAPI")
        
        # 延迟导入预测模块
        try:
            from src.algorithms.demand_prediction.demand_predictor import MultiScalePredictor
            self.predictor = MultiScalePredictor()
            self.is_initialized = True
        except ImportError as e:
            logger.warning(f"预测模块导入失败: {e}，使用模拟模式")
            self.predictor = None
            self.is_initialized = False
    
    def predict_demand(self, grid_id: str, current_data: Dict[str, Any],
                        horizon: str = '60min') -> APIResponse:
        """
        预测需求
        
        Args:
            grid_id: 网格 ID
            current_data: 当前数据
            horizon: 预测时间范围
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"收到需求预测请求: grid_id={grid_id}, horizon={horizon}")
            
            # 解析时间范围
            horizon_minutes = self._parse_horizon(horizon)
            
            # 准备预测数据
            prediction_input = {
                'grid_id': grid_id,
                'timestamp': current_data.get('timestamp', datetime.now()),
                'demand': current_data.get('demand', 0),
                'temperature': current_data.get('temperature', 20),
                'is_weekend': current_data.get('is_weekend', False),
                'is_holiday': current_data.get('is_holiday', False)
            }
            
            # 执行预测
            if self.predictor and self.is_initialized:
                # 使用真实预测器
                predictions = self.predictor.predict_multi_scale(prediction_input)
                
                # 提取对应时间范围的预测
                target_key = None
                for key in predictions.keys():
                    if str(horizon_minutes) in key:
                        target_key = key
                        break
                
                if target_key and target_key in predictions:
                    pred_result = predictions[target_key]
                    result = {
                        'grid_id': grid_id,
                        'predicted_demand': pred_result.predicted_demand,
                        'confidence': pred_result.confidence,
                        'confidence_interval': {
                            'lower': pred_result.lower_bound,
                            'upper': pred_result.upper_bound
                        },
                        'horizon_minutes': horizon_minutes,
                        'model_type': pred_result.model_type,
                        'trend': pred_result.trend,
                        'timestamp': datetime.now().isoformat()
                    }
                else:
                    # 使用默认预测
                    result = self._mock_prediction(grid_id, current_data, horizon_minutes)
            else:
                # 模拟预测
                result = self._mock_prediction(grid_id, current_data, horizon_minutes)
            
            return self._create_response(
                success=True,
                data=result,
                message=f"需求预测成功，预测时间范围: {horizon}"
            )
            
        except Exception as e:
            logger.error(f"需求预测失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"需求预测失败: {str(e)}"
            )
    
    def predict_multi_horizon(self, grid_id: str, current_data: Dict[str, Any],
                              horizons: List[str] = None) -> APIResponse:
        """
        多时间范围预测
        
        Args:
            grid_id: 网格 ID
            current_data: 当前数据
            horizons: 时间范围列表
            
        Returns:
            API 响应
        """
        if horizons is None:
            horizons = ['15min', '30min', '60min', '24h']
        
        try:
            logger.info(f"收到多时间范围预测请求: grid_id={grid_id}, horizons={horizons}")
            
            results = {}
            for horizon in horizons:
                response = self.predict_demand(grid_id, current_data, horizon)
                results[horizon] = response.data
            
            # 计算趋势
            demand_values = [r.get('predicted_demand', 0) for r in results.values()]
            if len(demand_values) >= 2:
                trend = 'increasing' if demand_values[-1] > demand_values[0] else 'decreasing'
            else:
                trend = 'stable'
            
            summary = {
                'grid_id': grid_id,
                'predictions': results,
                'trend': trend,
                'prediction_time': datetime.now().isoformat()
            }
            
            return self._create_response(
                success=True,
                data=summary,
                message=f"多时间范围预测成功，共 {len(horizons)} 个时间范围"
            )
            
        except Exception as e:
            logger.error(f"多时间范围预测失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"多时间范围预测失败: {str(e)}"
            )
    
    def _parse_horizon(self, horizon: str) -> int:
        """
        解析时间范围
        
        Args:
            horizon: 时间范围字符串
            
        Returns:
            分钟数
        """
        horizon = horizon.lower()
        
        if 'min' in horizon:
            return int(''.join(filter(str.isdigit, horizon)))
        elif 'h' in horizon:
            hours = int(''.join(filter(str.isdigit, horizon)))
            return hours * 60
        elif 'd' in horizon:
            days = int(''.join(filter(str.isdigit, horizon)))
            return days * 24 * 60
        else:
            return 60  # 默认 60 分钟
    
    def _mock_prediction(self, grid_id: str, current_data: Dict[str, Any],
                         horizon_minutes: int) -> Dict[str, Any]:
        """
        模拟预测（用于开发测试）
        
        Args:
            grid_id: 网格 ID
            current_data: 当前数据
            horizon_minutes: 预测时间范围
            
        Returns:
            模拟预测结果
        """
        base_demand = current_data.get('demand', 50)
        
        # 模拟时间影响
        hour = datetime.now().hour
        if 7 <= hour < 9 or 17 <= hour < 19:
            # 高峰时段
            base_demand *= 1.5
        elif 0 <= hour < 6:
            # 夜间
            base_demand *= 0.3
        
        # 模拟预测不确定性（随时间范围增加）
        uncertainty = 0.1 + (horizon_minutes / 1440) * 0.3
        predicted = base_demand * (1 + (0.5 - hash(grid_id) % 100 / 100) * uncertainty)
        
        # 置信区间
        std_dev = base_demand * uncertainty
        lower_bound = predicted - 1.96 * std_dev
        upper_bound = predicted + 1.96 * std_dev
        
        # 置信度
        confidence = max(0.5, 1 - uncertainty)
        
        return {
            'grid_id': grid_id,
            'predicted_demand': float(predicted),
            'confidence': float(confidence),
            'confidence_interval': {
                'lower': float(max(0, lower_bound)),
                'upper': float(upper_bound)
            },
            'horizon_minutes': horizon_minutes,
            'model_type': 'MockPredictor',
            'trend': 0.0,
            'timestamp': datetime.now().isoformat(),
            'is_mock': True
        }


class SupplyDemandAPI(BaseAPIService):
    """
    供需匹配 API 服务
    """
    
    def __init__(self):
        """
        初始化供需匹配 API
        """
        super().__init__("SupplyDemandAPI")
        
        # 延迟导入匹配模块
        try:
            from src.algorithms.supply_demand_matching.matching_engine import MatchingEngine
            self.matching_engine = MatchingEngine()
            self.is_initialized = True
        except ImportError as e:
            logger.warning(f"匹配模块导入失败: {e}，使用模拟模式")
            self.matching_engine = None
            self.is_initialized = False
        
        # 存储当前状态
        self.current_taxis = []
        self.current_requests = []
    
    def match_taxis_and_requests(self, taxis: List[Dict[str, Any]],
                                   requests: List[Dict[str, Any]],
                                   algorithm: str = 'hungarian') -> APIResponse:
        """
        执行出租车和请求匹配
        
        Args:
            taxis: 出租车列表
            requests: 请求列表
            algorithm: 匹配算法
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"收到匹配请求: taxis={len(taxis)}, requests={len(requests)}, algorithm={algorithm}")
            
            # 更新当前状态
            self.current_taxis = taxis
            self.current_requests = requests
            
            if self.matching_engine and self.is_initialized:
                # 转换为 Taxi 和 RideRequest 对象
                from src.algorithms.supply_demand_matching.matching_engine import Taxi, RideRequest
                
                taxi_objects = []
                for t in taxis:
                    taxi = Taxi(
                        taxi_id=t.get('taxi_id', ''),
                        driver_id=t.get('driver_id', ''),
                        latitude=t.get('latitude', 0),
                        longitude=t.get('longitude', 0),
                        status=t.get('status', 'available'),
                        passenger_count=t.get('passenger_count', 0),
                        max_passengers=t.get('max_passengers', 4),
                        timestamp=t.get('timestamp', datetime.now()),
                        total_trips_today=t.get('total_trips_today', 0),
                        total_revenue_today=t.get('total_revenue_today', 0)
                    )
                    taxi_objects.append(taxi)
                
                request_objects = []
                for r in requests:
                    request = RideRequest(
                        request_id=r.get('request_id', ''),
                        passenger_id=r.get('passenger_id', ''),
                        pickup_latitude=r.get('pickup_latitude', 0),
                        pickup_longitude=r.get('pickup_longitude', 0),
                        dropoff_latitude=r.get('dropoff_latitude', 0),
                        dropoff_longitude=r.get('dropoff_longitude', 0),
                        request_time=r.get('request_time', datetime.now()),
                        passenger_count=r.get('passenger_count', 1),
                        is_shared=r.get('is_shared', False),
                        estimated_distance=r.get('estimated_distance', 0),
                        estimated_duration=r.get('estimated_duration', 0),
                        priority=r.get('priority', 5),
                        special_requirements=r.get('special_requirements', []),
                        status=r.get('status', 'pending')
                    )
                    request_objects.append(request)
                
                # 执行匹配
                matches = self.matching_engine.execute_matching(
                    taxi_objects, request_objects, algorithm
                )
                
                # 转换结果
                result = {
                    'algorithm_used': algorithm,
                    'total_taxis': len(taxis),
                    'total_requests': len(requests),
                    'matched_count': len(matches),
                    'matches': [m.to_dict() for m in matches],
                    'unmatched_taxis': len(taxis) - len(matches),
                    'unmatched_requests': len(requests) - len(matches)
                }
            else:
                # 模拟匹配
                result = self._mock_matching(taxis, requests, algorithm)
            
            return self._create_response(
                success=True,
                data=result,
                message=f"匹配完成，成功匹配 {result.get('matched_count', 0)} 对"
            )
            
        except Exception as e:
            logger.error(f"匹配失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"匹配失败: {str(e)}"
            )
    
    def analyze_supply_demand(self, grid_data: Dict[str, Dict[str, Any]]) -> APIResponse:
        """
        分析供需状态
        
        Args:
            grid_data: 网格数据
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"收到供需分析请求: grids={len(grid_data)}")
            
            if self.matching_engine and self.is_initialized:
                result = self.matching_engine.analyze_supply_demand(grid_data)
            else:
                result = self._mock_supply_demand_analysis(grid_data)
            
            return self._create_response(
                success=True,
                data=result,
                message="供需分析完成"
            )
            
        except Exception as e:
            logger.error(f"供需分析失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"供需分析失败: {str(e)}"
            )
    
    def get_realtime_status(self) -> APIResponse:
        """
        获取实时状态
        
        Returns:
            API 响应
        """
        try:
            status = {
                'current_taxis_count': len(self.current_taxis),
                'current_requests_count': len(self.current_requests),
                'last_update': datetime.now().isoformat(),
                'service_statistics': self.get_statistics()
            }
            
            return self._create_response(
                success=True,
                data=status,
                message="实时状态获取成功"
            )
            
        except Exception as e:
            logger.error(f"获取实时状态失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"获取实时状态失败: {str(e)}"
            )
    
    def _mock_matching(self, taxis: List[Dict[str, Any]], 
                        requests: List[Dict[str, Any]],
                        algorithm: str) -> Dict[str, Any]:
        """
        模拟匹配
        
        Args:
            taxis: 出租车列表
            requests: 请求列表
            algorithm: 算法名称
            
        Returns:
            模拟匹配结果
        """
        import random
        
        matches = []
        available_taxis = [t for t in taxis if t.get('status') == 'available']
        pending_requests = [r for r in requests if r.get('status') == 'pending']
        
        # 模拟匹配数量
        match_count = min(len(available_taxis), len(pending_requests), 
                          random.randint(max(1, len(available_taxis) // 2), len(available_taxis)))
        
        for i in range(match_count):
            taxi = available_taxis[i] if i < len(available_taxis) else available_taxis[-1]
            request = pending_requests[i] if i < len(pending_requests) else pending_requests[-1]
            
            # 计算模拟距离
            pickup_distance = random.uniform(200, 1500)
            estimated_pickup_time = int(pickup_distance / 8)  # 约 8 m/s
            
            # 模拟行程信息
            trip_distance = random.uniform(2000, 10000)
            trip_duration = int(trip_distance / 8)
            
            # 模拟分数
            score = random.uniform(0.6, 0.95)
            reasons = [
                "距离较近，优先级适中",
                "高优先级请求，距离适中",
                "拼车兼容，距离合适"
            ]
            
            match = {
                'match_id': f"mock_match_{i}",
                'taxi_id': taxi.get('taxi_id', ''),
                'request_id': request.get('request_id', ''),
                'pickup_distance': pickup_distance,
                'estimated_pickup_time': estimated_pickup_time,
                'estimated_trip_distance': trip_distance,
                'estimated_trip_duration': trip_duration,
                'match_score': score,
                'match_reason': reasons[i % len(reasons)],
                'is_shared': request.get('is_shared', False),
                'shared_requests': [],
                'timestamp': datetime.now().isoformat()
            }
            matches.append(match)
        
        return {
            'algorithm_used': algorithm,
            'total_taxis': len(taxis),
            'total_requests': len(requests),
            'matched_count': len(matches),
            'matches': matches,
            'unmatched_taxis': len(available_taxis) - len(matches),
            'unmatched_requests': len(pending_requests) - len(matches),
            'is_mock': True
        }
    
    def _mock_supply_demand_analysis(self, grid_data: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        模拟供需分析
        
        Args:
            grid_data: 网格数据
            
        Returns:
            模拟分析结果
        """
        import random
        
        grid_details = []
        status_distribution = defaultdict(int)
        high_urgency_grids = []
        
        total_available = 0
        total_pending = 0
        total_gap = 0
        
        for grid_id, data in grid_data.items():
            taxis = data.get('taxis', [])
            requests = data.get('requests', [])
            
            available = len([t for t in taxis if t.get('status') == 'available'])
            pending = len([r for r in requests if r.get('status') == 'pending'])
            
            total_available += available
            total_pending += pending
            
            # 计算供需比
            if pending > 0:
                ratio = available / pending
            elif available > 0:
                ratio = float('inf')
            else:
                ratio = 1.0
            
            # 确定状态
            if ratio >= 1.5:
                status = 'supply_exceed'
                urgency = 0.1
            elif ratio >= 1.0:
                status = 'balanced'
                urgency = 0.3
            elif ratio >= 0.5:
                status = 'demand_exceed'
                urgency = 0.6
            else:
                status = 'critical_shortage'
                urgency = 0.9
            
            status_distribution[status] += 1
            
            if urgency >= 0.7:
                high_urgency_grids.append(grid_id)
            
            gap = max(0, pending - available)
            total_gap += gap
            
            grid_detail = {
                'grid_id': grid_id,
                'timestamp': datetime.now().isoformat(),
                'supply': {
                    'available_taxis': available,
                    'total_taxis': len(taxis),
                    'taxi_density': len(taxis) / 0.25  # 假设 0.25 平方公里
                },
                'demand': {
                    'pending_requests': pending,
                    'total_requests_last_hour': pending * 4,
                    'demand_density': pending / 0.25
                },
                'metrics': {
                    'supply_demand_ratio': ratio,
                    'gap_count': gap,
                    'avg_wait_time': 60 + (pending / max(1, available)) * 30
                },
                'status': status,
                'urgency_score': urgency
            }
            grid_details.append(grid_detail)
        
        # 确定城市级状态
        if total_available >= total_pending * 1.5:
            city_status = 'supply_exceed'
        elif total_available >= total_pending:
            city_status = 'balanced'
        elif total_available >= total_pending * 0.5:
            city_status = 'demand_exceed'
        else:
            city_status = 'critical_shortage'
        
        return {
            'timestamp': datetime.now().isoformat(),
            'city_status': city_status,
            'summary': {
                'total_available_taxis': total_available,
                'total_pending_requests': total_pending,
                'total_gap': total_gap,
                'overall_supply_demand_ratio': total_available / max(1, total_pending)
            },
            'status_distribution': dict(status_distribution),
            'high_urgency_grids': high_urgency_grids,
            'grid_details': grid_details,
            'is_mock': True
        }


class DataQueryAPI(BaseAPIService):
    """
    数据查询 API 服务
    """
    
    def __init__(self):
        """
        初始化数据查询 API
        """
        super().__init__("DataQueryAPI")
        
        # 延迟导入数据模块
        try:
            from src.data_storage.hdfs_manager import get_hdfs_manager
            self.hdfs_manager = get_hdfs_manager()
            self.is_initialized = True
        except ImportError as e:
            logger.warning(f"数据存储模块导入失败: {e}，使用模拟模式")
            self.hdfs_manager = None
            self.is_initialized = False
    
    def query_historical_data(self, data_type: str,
                               start_time: datetime = None,
                               end_time: datetime = None,
                               grid_id: str = None,
                               limit: int = 1000) -> APIResponse:
        """
        查询历史数据
        
        Args:
            data_type: 数据类型
            start_time: 开始时间
            end_time: 结束时间
            grid_id: 网格 ID
            limit: 返回数量限制
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"收到历史数据查询请求: type={data_type}, grid={grid_id}")
            
            if self.hdfs_manager and self.is_initialized:
                # 使用真实数据存储
                from src.data_storage.hdfs_manager import HDFSManager
                
                # 获取 HDFS 路径
                config = self.hdfs_manager.config
                hdfs_paths = config.get('data_storage', {}).get('hdfs_paths', {})
                raw_paths = hdfs_paths.get('raw', {})
                
                # 确定路径
                path_map = {
                    'gps_trajectory': raw_paths.get('gps_trajectory'),
                    'order_data': raw_paths.get('order_data'),
                    'weather_data': raw_paths.get('weather_data'),
                    'environment_data': raw_paths.get('environment_data')
                }
                
                hdfs_path = path_map.get(data_type)
                
                if hdfs_path:
                    # 读取数据
                    data = self.hdfs_manager.read_data(
                        hdfs_path,
                        data_format='json' if data_type in ['order_data', 'public_opinion'] else 'csv',
                        start_time=start_time,
                        end_time=end_time
                    )
                    
                    # 过滤网格
                    if grid_id:
                        data = [d for d in data if d.get('grid_id') == grid_id or 
                                d.get('grid_id_') == grid_id]
                    
                    # 限制数量
                    data = data[:limit]
                    
                    result = {
                        'data_type': data_type,
                        'total_count': len(data),
                        'data': data,
                        'query_conditions': {
                            'start_time': start_time.isoformat() if start_time else None,
                            'end_time': end_time.isoformat() if end_time else None,
                            'grid_id': grid_id,
                            'limit': limit
                        }
                    }
                else:
                    result = self._mock_query(data_type, start_time, end_time, grid_id, limit)
            else:
                # 模拟查询
                result = self._mock_query(data_type, start_time, end_time, grid_id, limit)
            
            return self._create_response(
                success=True,
                data=result,
                message=f"查询成功，返回 {result.get('total_count', 0)} 条记录"
            )
            
        except Exception as e:
            logger.error(f"数据查询失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"数据查询失败: {str(e)}"
            )
    
    def get_file_status(self, hdfs_path: str) -> APIResponse:
        """
        获取文件状态
        
        Args:
            hdfs_path: HDFS 路径
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"获取文件状态: {hdfs_path}")
            
            if self.hdfs_manager and self.is_initialized:
                status = self.hdfs_manager.get_file_status(hdfs_path)
            else:
                status = {
                    'path': hdfs_path,
                    'type': 'directory',
                    'exists': True,
                    'is_mock': True
                }
            
            return self._create_response(
                success=True,
                data=status,
                message="文件状态获取成功"
            )
            
        except Exception as e:
            logger.error(f"获取文件状态失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"获取文件状态失败: {str(e)}"
            )
    
    def list_files(self, hdfs_path: str, recursive: bool = False) -> APIResponse:
        """
        列出文件
        
        Args:
            hdfs_path: HDFS 路径
            recursive: 是否递归
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"列出文件: {hdfs_path}, recursive={recursive}")
            
            if self.hdfs_manager and self.is_initialized:
                files = self.hdfs_manager.list_files(hdfs_path, recursive)
            else:
                files = self._mock_list_files(hdfs_path)
            
            return self._create_response(
                success=True,
                data={
                    'path': hdfs_path,
                    'file_count': len(files),
                    'files': files
                },
                message=f"列出 {len(files)} 个文件/目录"
            )
            
        except Exception as e:
            logger.error(f"列出文件失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"列出文件失败: {str(e)}"
            )
    
    def _mock_query(self, data_type: str,
                    start_time: datetime = None,
                    end_time: datetime = None,
                    grid_id: str = None,
                    limit: int = 1000) -> Dict[str, Any]:
        """
        模拟数据查询
        
        Args:
            data_type: 数据类型
            start_time: 开始时间
            end_time: 结束时间
            grid_id: 网格 ID
            limit: 限制数量
            
        Returns:
            模拟查询结果
        """
        import random
        
        count = min(random.randint(50, 200), limit)
        data = []
        
        base_time = start_time or datetime.now() - timedelta(hours=24)
        
        for i in range(count):
            record_time = base_time + timedelta(minutes=i * 15)
            
            if data_type == 'gps_trajectory':
                record = {
                    'taxi_id': f"taxi_{random.randint(1, 1000)}",
                    'timestamp': record_time.isoformat(),
                    'latitude': 39.9 + random.random() * 0.1,
                    'longitude': 116.4 + random.random() * 0.1,
                    'speed': random.uniform(0, 60),
                    'direction': random.uniform(0, 360),
                    'status': random.choice(['available', 'occupied']),
                    'passenger_count': random.randint(0, 4)
                }
            elif data_type == 'order_data':
                record = {
                    'order_id': f"order_{i}_{record_time.strftime('%Y%m%d')}",
                    'taxi_id': f"taxi_{random.randint(1, 1000)}",
                    'pickup_latitude': 39.9 + random.random() * 0.1,
                    'pickup_longitude': 116.4 + random.random() * 0.1,
                    'dropoff_latitude': 39.9 + random.random() * 0.1,
                    'dropoff_longitude': 116.4 + random.random() * 0.1,
                    'pickup_time': record_time.isoformat(),
                    'dropoff_time': (record_time + timedelta(minutes=random.randint(10, 40))).isoformat(),
                    'distance': random.uniform(2000, 15000),
                    'total_amount': random.uniform(20, 100),
                    'status': 'completed'
                }
            elif data_type == 'weather_data':
                record = {
                    'grid_id': grid_id or f"grid_{random.randint(1, 100)}",
                    'timestamp': record_time.isoformat(),
                    'temperature': random.uniform(10, 30),
                    'humidity': random.uniform(30, 80),
                    'weather_condition': random.choice(['sunny', 'cloudy', 'rainy']),
                    'wind_speed': random.uniform(0, 15),
                    'precipitation': random.uniform(0, 10)
                }
            else:
                record = {
                    'grid_id': grid_id or f"grid_{random.randint(1, 100)}",
                    'timestamp': record_time.isoformat(),
                    'data_type': data_type,
                    'value': random.random() * 100
                }
            
            data.append(record)
        
        return {
            'data_type': data_type,
            'total_count': len(data),
            'data': data,
            'query_conditions': {
                'start_time': start_time.isoformat() if start_time else None,
                'end_time': end_time.isoformat() if end_time else None,
                'grid_id': grid_id,
                'limit': limit
            },
            'is_mock': True
        }
    
    def _mock_list_files(self, hdfs_path: str) -> List[Dict[str, Any]]:
        """
        模拟列出文件
        
        Args:
            hdfs_path: HDFS 路径
            
        Returns:
            模拟文件列表
        """
        import random
        
        files = []
        for i in range(random.randint(5, 15)):
            file_type = 'file' if random.random() > 0.3 else 'directory'
            files.append({
                'name': f"{file_type}_{i}",
                'path': f"{hdfs_path}/{file_type}_{i}",
                'type': file_type,
                'size': random.randint(1000, 1000000) if file_type == 'file' else 0,
                'modification_time': (datetime.now() - timedelta(hours=random.randint(1, 24))).isoformat()
            })
        
        return files


class ReportAPI(BaseAPIService):
    """
    报表 API 服务
    """
    
    def __init__(self):
        """
        初始化报表 API
        """
        super().__init__("ReportAPI")
    
    def generate_daily_report(self, date: datetime = None,
                               grid_id: str = None) -> APIResponse:
        """
        生成日报表
        
        Args:
            date: 日期
            grid_id: 网格 ID
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"生成日报表: date={date}, grid={grid_id}")
            
            if date is None:
                date = datetime.now() - timedelta(days=1)
            
            # 模拟报表数据
            report = self._generate_mock_report('daily', date, grid_id)
            
            return self._create_response(
                success=True,
                data=report,
                message=f"日报表生成成功，日期: {date.strftime('%Y-%m-%d')}"
            )
            
        except Exception as e:
            logger.error(f"生成日报表失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"生成日报表失败: {str(e)}"
            )
    
    def generate_weekly_report(self, week_start: datetime = None,
                                grid_id: str = None) -> APIResponse:
        """
        生成周报表
        
        Args:
            week_start: 周开始日期
            grid_id: 网格 ID
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"生成周报表: week_start={week_start}, grid={grid_id}")
            
            if week_start is None:
                # 上周一
                today = datetime.now()
                week_start = today - timedelta(days=today.weekday() + 7)
            
            report = self._generate_mock_report('weekly', week_start, grid_id)
            
            return self._create_response(
                success=True,
                data=report,
                message=f"周报表生成成功，开始日期: {week_start.strftime('%Y-%m-%d')}"
            )
            
        except Exception as e:
            logger.error(f"生成周报表失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"生成周报表失败: {str(e)}"
            )
    
    def generate_custom_report(self, report_config: Dict[str, Any]) -> APIResponse:
        """
        生成自定义报表
        
        Args:
            report_config: 报表配置
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"生成自定义报表: config={report_config}")
            
            report_type = report_config.get('type', 'custom')
            start_time = report_config.get('start_time')
            end_time = report_config.get('end_time')
            grid_id = report_config.get('grid_id')
            metrics = report_config.get('metrics', ['total_trips', 'revenue', 'demand'])
            
            # 模拟自定义报表
            report = {
                'report_type': report_type,
                'period': {
                    'start': start_time.isoformat() if start_time else None,
                    'end': end_time.isoformat() if end_time else None
                },
                'grid_id': grid_id,
                'metrics': metrics,
                'data': {},
                'generated_at': datetime.now().isoformat()
            }
            
            # 模拟各指标数据
            import random
            
            for metric in metrics:
                if metric == 'total_trips':
                    report['data']['total_trips'] = random.randint(1000, 5000)
                elif metric == 'revenue':
                    report['data']['total_revenue'] = round(random.uniform(50000, 200000), 2)
                elif metric == 'demand':
                    report['data']['average_demand'] = round(random.uniform(50, 200), 2)
                elif metric == 'supply_demand_ratio':
                    report['data']['average_supply_demand_ratio'] = round(random.uniform(0.8, 1.5), 2)
            
            return self._create_response(
                success=True,
                data=report,
                message="自定义报表生成成功"
            )
            
        except Exception as e:
            logger.error(f"生成自定义报表失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"生成自定义报表失败: {str(e)}"
            )
    
    def export_report(self, report_id: str, format: str = 'pdf') -> APIResponse:
        """
        导出报表
        
        Args:
            report_id: 报表 ID
            format: 导出格式
            
        Returns:
            API 响应
        """
        try:
            logger.info(f"导出报表: id={report_id}, format={format}")
            
            # 模拟导出
            export_result = {
                'report_id': report_id,
                'format': format,
                'status': 'ready',
                'download_url': f"/api/reports/download/{report_id}.{format}",
                'file_size': 1024 * 1024,  # 1MB
                'generated_at': datetime.now().isoformat()
            }
            
            return self._create_response(
                success=True,
                data=export_result,
                message=f"报表导出成功，格式: {format}"
            )
            
        except Exception as e:
            logger.error(f"导出报表失败: {e}")
            return self._create_response(
                success=False,
                data=None,
                message=f"导出报表失败: {str(e)}"
            )
    
    def _generate_mock_report(self, report_type: str, date: datetime,
                               grid_id: str = None) -> Dict[str, Any]:
        """
        生成模拟报表
        
        Args:
            report_type: 报表类型
            date: 日期
            grid_id: 网格 ID
            
        Returns:
            模拟报表数据
        """
        import random
        
        # 根据报表类型确定数据范围
        if report_type == 'daily':
            days = 1
            period_name = date.strftime('%Y-%m-%d')
        elif report_type == 'weekly':
            days = 7
            period_name = f"{date.strftime('%Y-%m-%d')} 至 {(date + timedelta(days=6)).strftime('%Y-%m-%d')}"
        else:
            days = 30
            period_name = f"{date.strftime('%Y-%m')}"
        
        # 基础数据
        total_trips = random.randint(1000 * days, 5000 * days)
        total_revenue = round(random.uniform(50000 * days, 200000 * days), 2)
        avg_demand = round(random.uniform(50, 200), 2)
        
        # 高峰时段分析
        peak_analysis = {
            'morning_peak': {
                'time_range': '07:00-09:00',
                'demand': round(avg_demand * 1.5, 2),
                'trips': round(total_trips * 0.15)
            },
            'evening_peak': {
                'time_range': '17:00-19:00',
                'demand': round(avg_demand * 1.8, 2),
                'trips': round(total_trips * 0.2)
            },
            'off_peak': {
                'time_range': '其他时段',
                'demand': round(avg_demand * 0.7, 2),
                'trips': round(total_trips * 0.65)
            }
        }
        
        # 热点区域
        hotspots = []
        for i in range(5):
            hotspots.append({
                'rank': i + 1,
                'grid_id': f"grid_{random.randint(1, 100)}",
                'demand': round(avg_demand * (2 - i * 0.2), 2),
                'trips': round(total_trips * (0.15 - i * 0.02))
            })
        
        # 供需分析
        supply_demand = {
            'average_ratio': round(random.uniform(0.8, 1.5), 2),
            'peak_ratio': round(random.uniform(0.5, 1.0), 2),
            'off_peak_ratio': round(random.uniform(1.2, 2.0), 2),
            'gap_count': random.randint(10 * days, 100 * days)
        }
        
        # 天气影响
        weather_impact = {
            'weather_conditions': {
                'sunny': round(random.uniform(60, 80), 1),
                'cloudy': round(random.uniform(15, 25), 1),
                'rainy': round(random.uniform(5, 15), 1)
            },
            'rainy_day_increase': round(random.uniform(10, 30), 1)  # 雨天需求增长百分比
        }
        
        report = {
            'report_type': report_type,
            'period': period_name,
            'grid_id': grid_id,
            'summary': {
                'total_trips': total_trips,
                'total_revenue': total_revenue,
                'average_demand': avg_demand,
                'average_trip_distance': round(random.uniform(5000, 8000), 2),
                'average_trip_duration': random.randint(15, 25)
            },
            'peak_analysis': peak_analysis,
            'hotspots': hotspots,
            'supply_demand_analysis': supply_demand,
            'weather_impact': weather_impact,
            'recommendations': [
                "建议在早高峰时段增加中心商务区的运力",
                "建议关注雨天对需求的影响，提前调度车辆",
                "建议优化热点区域的车辆调度策略"
            ],
            'generated_at': datetime.now().isoformat(),
            'is_mock': True
        }
        
        return report


class APIServiceManager:
    """
    API 服务管理器
    统一管理所有 API 服务
    """
    
    def __init__(self):
        """
        初始化 API 服务管理器
        """
        self.services = {
            'demand_prediction': DemandPredictionAPI(),
            'supply_demand': SupplyDemandAPI(),
            'data_query': DataQueryAPI(),
            'report': ReportAPI()
        }
        logger.info("API 服务管理器初始化完成")
    
    def get_service(self, service_name: str) -> Optional[BaseAPIService]:
        """
        获取服务
        
        Args:
            service_name: 服务名称
            
        Returns:
            服务实例
        """
        return self.services.get(service_name)
    
    def get_all_statistics(self) -> Dict[str, Any]:
        """
        获取所有服务的统计信息
        
        Returns:
            统计信息字典
        """
        stats = {}
        for name, service in self.services.items():
            stats[name] = service.get_statistics()
        
        return stats
    
    def health_check(self) -> Dict[str, Any]:
        """
        健康检查
        
        Returns:
            健康检查结果
        """
        health = {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'services': {}
        }
        
        for name, service in self.services.items():
            service_stats = service.get_statistics()
            error_rate = service_stats.get('error_rate', 0)
            
            if error_rate > 0.1:
                health['services'][name] = 'degraded'
                health['status'] = 'degraded'
            else:
                health['services'][name] = 'healthy'
        
        return health


# 单例实例
_api_manager_instance = None


def get_api_manager() -> APIServiceManager:
    """
    获取 API 服务管理器单例
    
    Returns:
        API 服务管理器实例
    """
    global _api_manager_instance
    
    if _api_manager_instance is None:
        _api_manager_instance = APIServiceManager()
    
    return _api_manager_instance
