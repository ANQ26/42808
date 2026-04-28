"""
供需匹配引擎
实现区域供需匹配、运力缺口研判与车辆调度优化
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging
from collections import defaultdict
from abc import ABC, abstractmethod
import heapq

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class Taxi:
    """
    出租车信息类
    """
    taxi_id: str
    driver_id: str
    latitude: float
    longitude: float
    status: str  # 'available', 'occupied', 'offline'
    passenger_count: int
    max_passengers: int
    timestamp: datetime
    
    # 运营数据
    total_trips_today: int
    total_revenue_today: float
    current_eta: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'taxi_id': self.taxi_id,
            'driver_id': self.driver_id,
            'location': {
                'latitude': self.latitude,
                'longitude': self.longitude
            },
            'status': self.status,
            'passenger_count': self.passenger_count,
            'max_passengers': self.max_passengers,
            'timestamp': self.timestamp.isoformat(),
            'stats': {
                'total_trips_today': self.total_trips_today,
                'total_revenue_today': self.total_revenue_today
            },
            'current_eta': self.current_eta
        }


@dataclass
class RideRequest:
    """
    打车请求类
    """
    request_id: str
    passenger_id: str
    
    pickup_latitude: float
    pickup_longitude: float
    dropoff_latitude: float
    dropoff_longitude: float
    
    request_time: datetime
    passenger_count: int
    is_shared: bool
    
    estimated_distance: float
    estimated_duration: int
    
    priority: int  # 0-10，越高越紧急
    special_requirements: List[str]
    
    status: str  # 'pending', 'matched', 'accepted', 'completed', 'cancelled'
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'request_id': self.request_id,
            'passenger_id': self.passenger_id,
            'pickup': {
                'latitude': self.pickup_latitude,
                'longitude': self.pickup_longitude
            },
            'dropoff': {
                'latitude': self.dropoff_latitude,
                'longitude': self.dropoff_longitude
            },
            'request_time': self.request_time.isoformat(),
            'passenger_count': self.passenger_count,
            'is_shared': self.is_shared,
            'estimated': {
                'distance': self.estimated_distance,
                'duration': self.estimated_duration
            },
            'priority': self.priority,
            'special_requirements': self.special_requirements,
            'status': self.status
        }


@dataclass
class MatchResult:
    """
    匹配结果类
    """
    match_id: str
    taxi_id: str
    request_id: str
    
    pickup_distance: float
    estimated_pickup_time: int
    estimated_trip_distance: float
    estimated_trip_duration: int
    
    match_score: float
    match_reason: str
    
    is_shared: bool
    shared_requests: List[str]
    
    timestamp: datetime
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'match_id': self.match_id,
            'taxi_id': self.taxi_id,
            'request_id': self.request_id,
            'pickup_distance': self.pickup_distance,
            'estimated_pickup_time': self.estimated_pickup_time,
            'estimated_trip_distance': self.estimated_trip_distance,
            'estimated_trip_duration': self.estimated_trip_duration,
            'match_score': self.match_score,
            'match_reason': self.match_reason,
            'is_shared': self.is_shared,
            'shared_requests': self.shared_requests,
            'timestamp': self.timestamp.isoformat()
        }


@dataclass
class GridSupplyDemand:
    """
    网格供需状态类
    """
    grid_id: str
    timestamp: datetime
    
    # 供给信息
    available_taxis: int
    total_taxis: int
    taxi_density: float
    
    # 需求信息
    pending_requests: int
    total_requests_last_hour: int
    demand_density: float
    
    # 供需指标
    supply_demand_ratio: float
    gap_count: int
    avg_wait_time: float
    
    # 状态
    status: str  # 'supply_exceed', 'balanced', 'demand_exceed', 'critical_shortage'
    urgency_score: float
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'grid_id': self.grid_id,
            'timestamp': self.timestamp.isoformat(),
            'supply': {
                'available_taxis': self.available_taxis,
                'total_taxis': self.total_taxis,
                'taxi_density': self.taxi_density
            },
            'demand': {
                'pending_requests': self.pending_requests,
                'total_requests_last_hour': self.total_requests_last_hour,
                'demand_density': self.demand_density
            },
            'metrics': {
                'supply_demand_ratio': self.supply_demand_ratio,
                'gap_count': self.gap_count,
                'avg_wait_time': self.avg_wait_time
            },
            'status': self.status,
            'urgency_score': self.urgency_score
        }


class DistanceCalculator:
    """
    距离计算器
    """
    
    @staticmethod
    def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        计算两点之间的球面距离（Haversine 公式）
        
        Args:
            lat1: 点1纬度
            lon1: 点1经度
            lat2: 点2纬度
            lon2: 点2经度
            
        Returns:
            距离（米）
        """
        R = 6371000  # 地球半径（米）
        
        # 转换为弧度
        lat1_rad = np.radians(lat1)
        lon1_rad = np.radians(lon1)
        lat2_rad = np.radians(lat2)
        lon2_rad = np.radians(lon2)
        
        # Haversine 公式
        dlon = lon2_rad - lon1_rad
        dlat = lat2_rad - lat1_rad
        
        a = np.sin(dlat / 2) ** 2 + \
            np.cos(lat1_rad) * np.cos(lat2_rad) * \
            np.sin(dlon / 2) ** 2
        
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        
        distance = R * c
        
        return distance
    
    @staticmethod
    def estimate_time(distance: float, avg_speed: float = 25.0) -> int:
        """
        估计行驶时间
        
        Args:
            distance: 距离（米）
            avg_speed: 平均速度（km/h）
            
        Returns:
            估计时间（秒）
        """
        # 转换为 m/s
        speed_mps = avg_speed * 1000 / 3600
        
        if speed_mps <= 0:
            return 0
        
        time_seconds = distance / speed_mps
        
        return int(time_seconds)


class BaseMatchingAlgorithm(ABC):
    """
    匹配算法基类
    """
    
    def __init__(self, name: str, max_distance: float = 2000.0, 
                 max_wait_time: int = 300):
        """
        初始化匹配算法
        
        Args:
            name: 算法名称
            max_distance: 最大接驾距离（米）
            max_wait_time: 最大等待时间（秒）
        """
        self.name = name
        self.max_distance = max_distance
        self.max_wait_time = max_wait_time
        self.match_count = 0
        logger.info(f"初始化匹配算法: {name}")
    
    @abstractmethod
    def match(self, available_taxis: List[Taxi], 
              pending_requests: List[RideRequest]) -> List[MatchResult]:
        """
        执行匹配
        
        Args:
            available_taxis: 可用出租车列表
            pending_requests: 待处理请求列表
            
        Returns:
            匹配结果列表
        """
        pass
    
    def calculate_match_score(self, taxi: Taxi, request: RideRequest) -> Tuple[float, str]:
        """
        计算匹配分数
        
        Args:
            taxi: 出租车
            request: 请求
            
        Returns:
            (分数, 原因) 元组
        """
        score = 1.0
        reasons = []
        
        # 计算接驾距离
        pickup_distance = DistanceCalculator.haversine_distance(
            taxi.latitude, taxi.longitude,
            request.pickup_latitude, request.pickup_longitude
        )
        
        # 距离分数（越近越好）
        if pickup_distance <= 500:
            distance_score = 1.0
            reasons.append(f"距离很近 ({pickup_distance:.0f}m)")
        elif pickup_distance <= 1000:
            distance_score = 0.8
            reasons.append(f"距离适中 ({pickup_distance:.0f}m)")
        elif pickup_distance <= self.max_distance:
            distance_score = 0.5
            reasons.append(f"距离较远 ({pickup_distance:.0f}m)")
        else:
            distance_score = 0.0
            reasons.append(f"距离超出范围 ({pickup_distance:.0f}m)")
        
        score *= distance_score
        
        # 等待时间分数
        wait_time = (datetime.now() - request.request_time).total_seconds()
        if wait_time > self.max_wait_time * 0.8:
            time_score = 1.0
            reasons.append(f"等待时间较长 ({wait_time:.0f}s)")
        elif wait_time > self.max_wait_time * 0.5:
            time_score = 0.8
            reasons.append(f"等待时间适中 ({wait_time:.0f}s)")
        else:
            time_score = 0.6
            reasons.append(f"等待时间较短 ({wait_time:.0f}s)")
        
        score *= time_score
        
        # 优先级分数
        priority_score = 0.5 + request.priority * 0.05
        score *= priority_score
        if request.priority >= 7:
            reasons.append(f"高优先级请求")
        
        # 拼车兼容性
        if request.is_shared:
            if taxi.passenger_count + request.passenger_count <= taxi.max_passengers:
                shared_score = 1.2
                reasons.append("适合拼车")
            else:
                shared_score = 0.0
                reasons.append("乘客数量超出限制")
        else:
            if taxi.passenger_count == 0:
                shared_score = 1.0
                reasons.append("空车匹配")
            else:
                shared_score = 0.0
                reasons.append("非拼车请求但车辆已载客")
        
        score *= shared_score
        
        return score, "; ".join(reasons)


class GreedyMatchingAlgorithm(BaseMatchingAlgorithm):
    """
    贪心匹配算法
    为每个请求找到最近的可用出租车
    """
    
    def __init__(self, max_distance: float = 2000.0, max_wait_time: int = 300):
        """
        初始化贪心匹配算法
        """
        super().__init__("GreedyMatching", max_distance, max_wait_time)
    
    def match(self, available_taxis: List[Taxi], 
              pending_requests: List[RideRequest]) -> List[MatchResult]:
        """
        执行贪心匹配
        
        Args:
            available_taxis: 可用出租车列表
            pending_requests: 待处理请求列表
            
        Returns:
            匹配结果列表
        """
        if not available_taxis or not pending_requests:
            logger.warning(f"没有足够的出租车或请求进行匹配: taxis={len(available_taxis)}, requests={len(pending_requests)}")
            return []
        
        logger.info(f"开始贪心匹配: {len(available_taxis)} 辆出租车, {len(pending_requests)} 个请求")
        
        matches = []
        used_taxis = set()
        matched_requests = set()
        
        # 按优先级排序请求
        sorted_requests = sorted(
            pending_requests,
            key=lambda r: (
                -r.priority,  # 优先级高的先匹配
                (datetime.now() - r.request_time).total_seconds()  # 等待时间长的先匹配
            ),
            reverse=True
        )
        
        for request in sorted_requests:
            if request.request_id in matched_requests:
                continue
            
            # 找出所有可用的出租车
            candidate_taxis = []
            
            for taxi in available_taxis:
                if taxi.taxi_id in used_taxis:
                    continue
                
                # 检查状态
                if taxi.status != 'available':
                    continue
                
                # 检查乘客容量
                if request.is_shared:
                    if taxi.passenger_count + request.passenger_count > taxi.max_passengers:
                        continue
                else:
                    if taxi.passenger_count > 0:
                        continue
                
                # 计算距离
                distance = DistanceCalculator.haversine_distance(
                    taxi.latitude, taxi.longitude,
                    request.pickup_latitude, request.pickup_longitude
                )
                
                if distance <= self.max_distance:
                    candidate_taxis.append((taxi, distance))
            
            if not candidate_taxis:
                continue
            
            # 选择最近的出租车
            candidate_taxis.sort(key=lambda x: x[1])
            best_taxi, best_distance = candidate_taxis[0]
            
            # 计算匹配分数
            score, reason = self.calculate_match_score(best_taxi, request)
            
            if score <= 0:
                continue
            
            # 估计接驾时间
            estimated_pickup_time = DistanceCalculator.estimate_time(best_distance)
            
            # 估计行程时间
            trip_distance = DistanceCalculator.haversine_distance(
                request.pickup_latitude, request.pickup_longitude,
                request.dropoff_latitude, request.dropoff_longitude
            )
            estimated_trip_time = DistanceCalculator.estimate_time(trip_distance)
            
            # 创建匹配结果
            match = MatchResult(
                match_id=f"match_{self.match_count}",
                taxi_id=best_taxi.taxi_id,
                request_id=request.request_id,
                pickup_distance=best_distance,
                estimated_pickup_time=estimated_pickup_time,
                estimated_trip_distance=trip_distance,
                estimated_trip_duration=estimated_trip_time,
                match_score=score,
                match_reason=reason,
                is_shared=request.is_shared,
                shared_requests=[request.request_id] if request.is_shared else [],
                timestamp=datetime.now()
            )
            
            matches.append(match)
            used_taxis.add(best_taxi.taxi_id)
            matched_requests.add(request.request_id)
            self.match_count += 1
        
        logger.info(f"贪心匹配完成: 成功匹配 {len(matches)} 对")
        return matches


class HungarianMatchingAlgorithm(BaseMatchingAlgorithm):
    """
    匈牙利算法匹配
    求解全局最优的 bipartite matching
    """
    
    def __init__(self, max_distance: float = 2000.0, max_wait_time: int = 300):
        """
        初始化匈牙利匹配算法
        """
        super().__init__("HungarianMatching", max_distance, max_wait_time)
    
    def match(self, available_taxis: List[Taxi], 
              pending_requests: List[RideRequest]) -> List[MatchResult]:
        """
        执行匈牙利匹配
        
        Args:
            available_taxis: 可用出租车列表
            pending_requests: 待处理请求列表
            
        Returns:
            匹配结果列表
        """
        if not available_taxis or not pending_requests:
            logger.warning(f"没有足够的出租车或请求进行匹配: taxis={len(available_taxis)}, requests={len(pending_requests)}")
            return []
        
        logger.info(f"开始匈牙利匹配: {len(available_taxis)} 辆出租车, {len(pending_requests)} 个请求")
        
        # 过滤可用出租车
        valid_taxis = [t for t in available_taxis if t.status == 'available']
        
        if not valid_taxis:
            return []
        
        # 构建成本矩阵（匈牙利算法最小化成本，这里我们使用 1 - 分数 作为成本）
        n = len(valid_taxis)
        m = len(pending_requests)
        size = max(n, m)
        
        # 初始化成本矩阵（填充一个大数表示不可行）
        INF = float('inf')
        cost_matrix = np.full((size, size), INF)
        
        # 记录匹配信息
        match_info = {}
        
        for i, taxi in enumerate(valid_taxis):
            for j, request in enumerate(pending_requests):
                # 检查容量
                if request.is_shared:
                    if taxi.passenger_count + request.passenger_count > taxi.max_passengers:
                        continue
                else:
                    if taxi.passenger_count > 0:
                        continue
                
                # 计算距离
                distance = DistanceCalculator.haversine_distance(
                    taxi.latitude, taxi.longitude,
                    request.pickup_latitude, request.pickup_longitude
                )
                
                if distance > self.max_distance:
                    continue
                
                # 计算分数
                score, reason = self.calculate_match_score(taxi, request)
                
                if score <= 0:
                    continue
                
                # 成本 = 1 - 分数（匈牙利算法最小化）
                cost = 1.0 - score
                
                if i < size and j < size:
                    cost_matrix[i, j] = cost
                    match_info[(i, j)] = {
                        'taxi': taxi,
                        'request': request,
                        'distance': distance,
                        'score': score,
                        'reason': reason
                    }
        
        # 执行匈牙利算法
        try:
            # 简化版匈牙利算法实现
            row_ind, col_ind = self._hungarian_algorithm(cost_matrix)
        except Exception as e:
            logger.error(f"匈牙利算法执行失败: {e}")
            # 回退到贪心算法
            greedy = GreedyMatchingAlgorithm(self.max_distance, self.max_wait_time)
            return greedy.match(available_taxis, pending_requests)
        
        # 构建匹配结果
        matches = []
        
        for i, j in zip(row_ind, col_ind):
            if i >= n or j >= m:
                continue
            
            if (i, j) not in match_info:
                continue
            
            info = match_info[(i, j)]
            taxi = info['taxi']
            request = info['request']
            
            # 估计接驾时间
            estimated_pickup_time = DistanceCalculator.estimate_time(info['distance'])
            
            # 估计行程时间
            trip_distance = DistanceCalculator.haversine_distance(
                request.pickup_latitude, request.pickup_longitude,
                request.dropoff_latitude, request.dropoff_longitude
            )
            estimated_trip_time = DistanceCalculator.estimate_time(trip_distance)
            
            match = MatchResult(
                match_id=f"match_{self.match_count}",
                taxi_id=taxi.taxi_id,
                request_id=request.request_id,
                pickup_distance=info['distance'],
                estimated_pickup_time=estimated_pickup_time,
                estimated_trip_distance=trip_distance,
                estimated_trip_duration=estimated_trip_time,
                match_score=info['score'],
                match_reason=info['reason'],
                is_shared=request.is_shared,
                shared_requests=[request.request_id] if request.is_shared else [],
                timestamp=datetime.now()
            )
            
            matches.append(match)
            self.match_count += 1
        
        logger.info(f"匈牙利匹配完成: 成功匹配 {len(matches)} 对")
        return matches
    
    def _hungarian_algorithm(self, cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        简化版匈牙利算法
        
        Args:
            cost_matrix: 成本矩阵
            
        Returns:
            (行索引, 列索引) 元组
        """
        n, m = cost_matrix.shape
        
        # 使用简化的贪心方法作为替代
        # 实际应用中应使用完整的匈牙利算法实现
        
        row_ind = []
        col_ind = []
        used_cols = set()
        
        for i in range(n):
            best_j = -1
            best_cost = float('inf')
            
            for j in range(m):
                if j in used_cols:
                    continue
                if cost_matrix[i, j] < best_cost:
                    best_cost = cost_matrix[i, j]
                    best_j = j
            
            if best_j >= 0 and best_cost < float('inf'):
                row_ind.append(i)
                col_ind.append(best_j)
                used_cols.add(best_j)
        
        return np.array(row_ind), np.array(col_ind)


class RideSharingMatcher(BaseMatchingAlgorithm):
    """
    拼车匹配算法
    支持多个乘客共享同一辆车
    """
    
    def __init__(self, max_distance: float = 2000.0, max_wait_time: int = 300,
                 max_detour_distance: float = 5000.0):
        """
        初始化拼车匹配算法
        
        Args:
            max_distance: 最大接驾距离
            max_wait_time: 最大等待时间
            max_detour_distance: 最大绕行距离
        """
        super().__init__("RideSharing", max_distance, max_wait_time)
        self.max_detour_distance = max_detour_distance
    
    def match(self, available_taxis: List[Taxi], 
              pending_requests: List[RideRequest]) -> List[MatchResult]:
        """
        执行拼车匹配
        
        Args:
            available_taxis: 可用出租车列表
            pending_requests: 待处理请求列表
            
        Returns:
            匹配结果列表
        """
        if not available_taxis or not pending_requests:
            return []
        
        logger.info(f"开始拼车匹配: {len(available_taxis)} 辆出租车, {len(pending_requests)} 个请求")
        
        # 分离拼车和非拼车请求
        shared_requests = [r for r in pending_requests if r.is_shared]
        non_shared_requests = [r for r in pending_requests if not r.is_shared]
        
        matches = []
        
        # 首先处理非拼车请求（使用匈牙利算法）
        if non_shared_requests:
            hungarian = HungarianMatchingAlgorithm(self.max_distance, self.max_wait_time)
            non_shared_matches = hungarian.match(available_taxis, non_shared_requests)
            matches.extend(non_shared_matches)
            
            # 移除已匹配的出租车和请求
            matched_taxi_ids = {m.taxi_id for m in non_shared_matches}
            available_taxis = [t for t in available_taxis if t.taxi_id not in matched_taxi_ids]
        
        # 处理拼车请求
        if shared_requests and available_taxis:
            shared_matches = self._match_shared_rides(available_taxis, shared_requests)
            matches.extend(shared_matches)
        
        logger.info(f"拼车匹配完成: 成功匹配 {len(matches)} 对")
        return matches
    
    def _match_shared_rides(self, taxis: List[Taxi], 
                             requests: List[RideRequest]) -> List[MatchResult]:
        """
        匹配拼车请求
        
        Args:
            taxis: 出租车列表
            requests: 拼车请求列表
            
        Returns:
            匹配结果列表
        """
        matches = []
        used_taxis = set()
        matched_requests = set()
        
        # 按优先级排序
        sorted_requests = sorted(
            requests,
            key=lambda r: (-r.priority, (datetime.now() - r.request_time).total_seconds()),
            reverse=True
        )
        
        for request in sorted_requests:
            if request.request_id in matched_requests:
                continue
            
            # 寻找可能的组合
            best_match = None
            best_score = -1
            
            for taxi in taxis:
                if taxi.taxi_id in used_taxis:
                    continue
                
                if taxi.status != 'available':
                    continue
                
                # 检查乘客容量
                if taxi.passenger_count + request.passenger_count > taxi.max_passengers:
                    continue
                
                # 检查接驾距离
                pickup_distance = DistanceCalculator.haversine_distance(
                    taxi.latitude, taxi.longitude,
                    request.pickup_latitude, request.pickup_longitude
                )
                
                if pickup_distance > self.max_distance:
                    continue
                
                # 计算匹配分数
                score, reason = self.calculate_match_score(taxi, request)
                
                if score > best_score:
                    best_score = score
                    best_match = (taxi, request, pickup_distance, score, reason)
            
            if best_match:
                taxi, request, distance, score, reason = best_match
                
                # 估计时间
                estimated_pickup_time = DistanceCalculator.estimate_time(distance)
                trip_distance = DistanceCalculator.haversine_distance(
                    request.pickup_latitude, request.pickup_longitude,
                    request.dropoff_latitude, request.dropoff_longitude
                )
                estimated_trip_time = DistanceCalculator.estimate_time(trip_distance)
                
                match = MatchResult(
                    match_id=f"shared_match_{self.match_count}",
                    taxi_id=taxi.taxi_id,
                    request_id=request.request_id,
                    pickup_distance=distance,
                    estimated_pickup_time=estimated_pickup_time,
                    estimated_trip_distance=trip_distance,
                    estimated_trip_duration=estimated_trip_time,
                    match_score=score,
                    match_reason=reason,
                    is_shared=True,
                    shared_requests=[request.request_id],
                    timestamp=datetime.now()
                )
                
                matches.append(match)
                used_taxis.add(taxi.taxi_id)
                matched_requests.add(request.request_id)
                self.match_count += 1
        
        return matches


class SupplyDemandAnalyzer:
    """
    供需分析器
    分析区域供需状态，研判运力缺口
    """
    
    def __init__(self, grid_size: int = 500):
        """
        初始化供需分析器
        
        Args:
            grid_size: 网格大小（米）
        """
        self.grid_size = grid_size
        self.supply_demand_history = defaultdict(list)
        logger.info(f"初始化供需分析器，网格大小: {grid_size}米")
    
    def analyze_grid(self, grid_id: str, taxis: List[Taxi], 
                     requests: List[RideRequest],
                     historical_requests: List[Dict[str, Any]] = None) -> GridSupplyDemand:
        """
        分析单个网格的供需状态
        
        Args:
            grid_id: 网格 ID
            taxis: 出租车列表
            requests: 待处理请求列表
            historical_requests: 历史请求数据
            
        Returns:
            网格供需状态
        """
        # 解析网格 ID 获取中心坐标
        # 假设 grid_id 格式为 "grid_lat_lon"
        try:
            parts = grid_id.replace('grid_', '').split('_')
            grid_lat = float(parts[0]) if len(parts) >= 1 else 0
            grid_lon = float(parts[1]) if len(parts) >= 2 else 0
        except:
            grid_lat, grid_lon = 0, 0
        
        # 统计供给
        available_taxis = [t for t in taxis if t.status == 'available']
        total_taxis = len(taxis)
        available_count = len(available_taxis)
        
        # 统计需求
        pending_count = len(requests)
        
        # 历史需求
        if historical_requests:
            # 统计最近一小时的请求
            one_hour_ago = datetime.now() - timedelta(hours=1)
            recent_requests = [
                r for r in historical_requests
                if r.get('timestamp', datetime.now()) >= one_hour_ago
            ]
            total_requests_last_hour = len(recent_requests)
        else:
            total_requests_last_hour = pending_count * 4  # 估算
        
        # 计算密度（假设网格面积为 grid_size^2 平方米）
        grid_area = (self.grid_size / 1000) ** 2  # 平方公里
        taxi_density = total_taxis / grid_area if grid_area > 0 else 0
        demand_density = pending_count / grid_area if grid_area > 0 else 0
        
        # 计算供需比
        if pending_count > 0:
            supply_demand_ratio = available_count / pending_count
        elif available_count > 0:
            supply_demand_ratio = float('inf')
        else:
            supply_demand_ratio = 1.0
        
        # 计算缺口
        gap_count = max(0, pending_count - available_count)
        
        # 估计平均等待时间
        if available_count > 0:
            avg_wait_time = 60 + (pending_count / available_count) * 30
        else:
            avg_wait_time = 600  # 10分钟
        
        # 确定状态
        if supply_demand_ratio >= 1.5:
            status = 'supply_exceed'
            urgency_score = 0.1
        elif supply_demand_ratio >= 1.0:
            status = 'balanced'
            urgency_score = 0.3
        elif supply_demand_ratio >= 0.5:
            status = 'demand_exceed'
            urgency_score = 0.6
        else:
            status = 'critical_shortage'
            urgency_score = 0.9
        
        # 考虑历史趋势
        history = self.supply_demand_history[grid_id]
        if len(history) >= 5:
            # 检查是否有恶化趋势
            recent_ratios = [h['supply_demand_ratio'] for h in history[-5:]]
            if len(recent_ratios) >= 2 and recent_ratios[-1] < recent_ratios[0]:
                # 供需比下降，增加紧急程度
                urgency_score = min(1.0, urgency_score + 0.2)
        
        # 保存历史
        self.supply_demand_history[grid_id].append({
            'timestamp': datetime.now(),
            'supply_demand_ratio': supply_demand_ratio,
            'available_taxis': available_count,
            'pending_requests': pending_count
        })
        
        # 限制历史长度
        if len(self.supply_demand_history[grid_id]) > 100:
            self.supply_demand_history[grid_id] = self.supply_demand_history[grid_id][-100:]
        
        return GridSupplyDemand(
            grid_id=grid_id,
            timestamp=datetime.now(),
            available_taxis=available_count,
            total_taxis=total_taxis,
            taxi_density=taxi_density,
            pending_requests=pending_count,
            total_requests_last_hour=total_requests_last_hour,
            demand_density=demand_density,
            supply_demand_ratio=supply_demand_ratio,
            gap_count=gap_count,
            avg_wait_time=avg_wait_time,
            status=status,
            urgency_score=urgency_score
        )
    
    def analyze_city(self, grid_data: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        分析整个城市的供需状态
        
        Args:
            grid_data: 网格数据字典
            
        Returns:
            城市级供需分析结果
        """
        grid_statuses = []
        
        for grid_id, data in grid_data.items():
            status = self.analyze_grid(
                grid_id,
                data.get('taxis', []),
                data.get('requests', []),
                data.get('historical_requests', [])
            )
            grid_statuses.append(status)
        
        # 统计城市级指标
        total_available = sum(s.available_taxis for s in grid_statuses)
        total_pending = sum(s.pending_requests for s in grid_statuses)
        total_gap = sum(s.gap_count for s in grid_statuses)
        
        # 状态分布
        status_distribution = defaultdict(int)
        for s in grid_statuses:
            status_distribution[s.status] += 1
        
        # 高紧急区域
        high_urgency_grids = [
            s.grid_id for s in grid_statuses 
            if s.urgency_score >= 0.7
        ]
        
        # 城市级状态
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
            'grid_details': [s.to_dict() for s in grid_statuses]
        }
    
    def predict_supply_demand(self, grid_id: str, horizon_minutes: int = 30) -> Dict[str, Any]:
        """
        预测未来供需状态
        
        Args:
            grid_id: 网格 ID
            horizon_minutes: 预测时间范围（分钟）
            
        Returns:
            预测结果
        """
        history = self.supply_demand_history.get(grid_id, [])
        
        if not history:
            return {
                'grid_id': grid_id,
                'prediction_time': (datetime.now() + timedelta(minutes=horizon_minutes)).isoformat(),
                'predicted_status': 'unknown',
                'confidence': 0.0
            }
        
        # 简单趋势预测
        if len(history) >= 5:
            recent = history[-5:]
            ratios = [h['supply_demand_ratio'] for h in recent]
            
            # 计算趋势
            x = np.arange(len(ratios))
            y = np.array(ratios)
            
            if len(x) > 1:
                # 线性回归
                slope, intercept = np.polyfit(x, y, 1)
                
                # 预测未来
                future_x = len(ratios) + (horizon_minutes / 15)  # 假设每15分钟一个数据点
                predicted_ratio = slope * future_x + intercept
            else:
                predicted_ratio = ratios[-1]
                slope = 0
        else:
            predicted_ratio = history[-1]['supply_demand_ratio'] if history else 1.0
            slope = 0
        
        # 确定预测状态
        if predicted_ratio >= 1.5:
            status = 'supply_exceed'
        elif predicted_ratio >= 1.0:
            status = 'balanced'
        elif predicted_ratio >= 0.5:
            status = 'demand_exceed'
        else:
            status = 'critical_shortage'
        
        # 计算置信度
        confidence = 0.6
        if len(history) >= 10:
            confidence += 0.2
        if abs(slope) < 0.1:  # 趋势稳定
            confidence += 0.1
        
        confidence = min(confidence, 0.95)
        
        return {
            'grid_id': grid_id,
            'prediction_time': (datetime.now() + timedelta(minutes=horizon_minutes)).isoformat(),
            'predicted_supply_demand_ratio': float(predicted_ratio),
            'predicted_status': status,
            'trend': 'increasing' if slope > 0 else 'decreasing' if slope < 0 else 'stable',
            'confidence': float(confidence),
            'historical_data_points': len(history)
        }


class MatchingEngine:
    """
    匹配引擎
    整合多种匹配算法和供需分析功能
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化匹配引擎
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 初始化算法
        self.algorithms = {
            'greedy': GreedyMatchingAlgorithm(
                max_distance=self.config.get('max_distance', 2000.0),
                max_wait_time=self.config.get('max_wait_time', 300)
            ),
            'hungarian': HungarianMatchingAlgorithm(
                max_distance=self.config.get('max_distance', 2000.0),
                max_wait_time=self.config.get('max_wait_time', 300)
            ),
            'ridesharing': RideSharingMatcher(
                max_distance=self.config.get('max_distance', 2000.0),
                max_wait_time=self.config.get('max_wait_time', 300),
                max_detour_distance=self.config.get('max_detour_distance', 5000.0)
            )
        }
        
        # 初始化供需分析器
        self.supply_demand_analyzer = SupplyDemandAnalyzer(
            grid_size=self.config.get('grid_size', 500)
        )
        
        # 匹配历史
        self.match_history = []
        
        logger.info("匹配引擎初始化完成")
    
    def execute_matching(self, taxis: List[Taxi], requests: List[RideRequest],
                         algorithm: str = 'hungarian') -> List[MatchResult]:
        """
        执行匹配
        
        Args:
            taxis: 出租车列表
            requests: 请求列表
            algorithm: 算法名称
            
        Returns:
            匹配结果列表
        """
        if algorithm not in self.algorithms:
            logger.warning(f"未知算法: {algorithm}，使用默认算法")
            algorithm = 'hungarian'
        
        matcher = self.algorithms[algorithm]
        matches = matcher.match(taxis, requests)
        
        # 记录历史
        for match in matches:
            self.match_history.append({
                'match_id': match.match_id,
                'taxi_id': match.taxi_id,
                'request_id': match.request_id,
                'timestamp': match.timestamp,
                'algorithm': algorithm
            })
        
        # 限制历史长度
        if len(self.match_history) > 10000:
            self.match_history = self.match_history[-10000:]
        
        return matches
    
    def analyze_supply_demand(self, grid_data: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        分析供需状态
        
        Args:
            grid_data: 网格数据
            
        Returns:
            供需分析结果
        """
        return self.supply_demand_analyzer.analyze_city(grid_data)
    
    def get_realtime_status(self) -> Dict[str, Any]:
        """
        获取实时状态
        
        Returns:
            实时状态信息
        """
        return {
            'timestamp': datetime.now().isoformat(),
            'matching_statistics': {
                'total_matches': len(self.match_history),
                'algorithms_used': list(self.algorithms.keys())
            },
            'configuration': self.config
        }


def create_matching_engine(config: Dict[str, Any] = None) -> MatchingEngine:
    """
    工厂函数：创建匹配引擎
    
    Args:
        config: 配置字典
        
    Returns:
        匹配引擎实例
    """
    return MatchingEngine(config)
