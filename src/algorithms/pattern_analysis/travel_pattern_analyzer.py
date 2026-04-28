"""
出行规律分析模块
分析出租车出行的时间规律、空间规律和模式识别
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging
from collections import defaultdict, Counter
from abc import ABC, abstractmethod
from enum import Enum

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PatternType(Enum):
    """模式类型枚举"""
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    SEASONAL = "seasonal"
    SPECIAL = "special"


class TimeSlotType(Enum):
    """时间段类型枚举"""
    MORNING_PEAK = "morning_peak"
    EVENING_PEAK = "evening_peak"
    MIDDAY = "midday"
    NIGHT = "night"
    OFF_PEAK = "off_peak"


@dataclass
class TimePattern:
    """
    时间模式类
    """
    pattern_id: str
    pattern_type: PatternType
    grid_id: str
    
    time_slots: Dict[str, Dict[str, Any]]
    peak_hours: List[Dict[str, Any]]
    off_peak_hours: List[Dict[str, Any]]
    
    demand_distribution: Dict[int, float]
    statistical_summary: Dict[str, float]
    
    period_start: datetime
    period_end: datetime
    
    is_anomalous: bool
    anomaly_score: float
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'pattern_id': self.pattern_id,
            'pattern_type': self.pattern_type.value,
            'grid_id': self.grid_id,
            'time_slots': self.time_slots,
            'peak_hours': self.peak_hours,
            'off_peak_hours': self.off_peak_hours,
            'demand_distribution': self.demand_distribution,
            'statistical_summary': self.statistical_summary,
            'period': {
                'start': self.period_start.isoformat(),
                'end': self.period_end.isoformat()
            },
            'anomaly': {
                'is_anomalous': self.is_anomalous,
                'score': self.anomaly_score
            }
        }


@dataclass
class SpatialPattern:
    """
    空间模式类
    """
    pattern_id: str
    grid_id: str
    
    hotspots: List[Dict[str, Any]]
    corridors: List[Dict[str, Any]]
    origin_destination_matrix: Dict[str, Dict[str, int]]
    
    spatial_clusters: List[Dict[str, Any]]
    accessibility_index: Dict[str, float]
    
    period_start: datetime
    period_end: datetime
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'pattern_id': self.pattern_id,
            'grid_id': self.grid_id,
            'hotspots': self.hotspots,
            'corridors': self.corridors,
            'origin_destination_matrix': self.origin_destination_matrix,
            'spatial_clusters': self.spatial_clusters,
            'accessibility_index': self.accessibility_index,
            'period': {
                'start': self.period_start.isoformat(),
                'end': self.period_end.isoformat()
            }
        }


@dataclass
class ODMatrix:
    """
    起讫点矩阵类
    """
    matrix_id: str
    period_start: datetime
    period_end: datetime
    time_resolution: str
    
    origins: List[str]
    destinations: List[str]
    matrix: Dict[str, Dict[str, int]]
    
    total_trips: int
    most_popular_routes: List[Dict[str, Any]]
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'matrix_id': self.matrix_id,
            'period': {
                'start': self.period_start.isoformat(),
                'end': self.period_end.isoformat()
            },
            'time_resolution': self.time_resolution,
            'origins': self.origins,
            'destinations': self.destinations,
            'matrix': self.matrix,
            'statistics': {
                'total_trips': self.total_trips,
                'most_popular_routes': self.most_popular_routes
            }
        }


class TimePatternAnalyzer:
    """
    时间模式分析器
    分析出行的时间规律，包括高峰时段、工作日/周末模式等
    """
    
    def __init__(self, time_interval: int = 60):
        """
        初始化时间模式分析器
        
        Args:
            time_interval: 时间间隔（分钟）
        """
        self.time_interval = time_interval
        self.pattern_history = defaultdict(list)
        logger.info(f"初始化时间模式分析器，时间间隔: {time_interval}分钟")
    
    def analyze_daily_pattern(self, data: List[Dict[str, Any]], 
                               grid_id: str = 'all') -> TimePattern:
        """
        分析日出行模式
        
        Args:
            data: 出行数据列表
            grid_id: 网格 ID
            
        Returns:
            时间模式对象
        """
        if not data:
            logger.warning("没有数据进行日模式分析")
            return self._create_empty_pattern(grid_id, PatternType.DAILY)
        
        logger.info(f"开始分析日出行模式，数据点数量: {len(data)}")
        
        # 按小时统计需求
        hourly_demand = defaultdict(float)
        hourly_counts = defaultdict(int)
        
        for record in data:
            timestamp = record.get('timestamp')
            if not timestamp:
                continue
            
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp)
            
            hour = timestamp.hour
            demand = record.get('demand', 1)
            
            hourly_demand[hour] += demand
            hourly_counts[hour] += 1
        
        # 计算每个小时的平均需求
        demand_distribution = {}
        for hour in range(24):
            if hourly_counts[hour] > 0:
                demand_distribution[hour] = hourly_demand[hour] / hourly_counts[hour]
            else:
                demand_distribution[hour] = 0
        
        # 识别高峰时段
        peak_hours, off_peak_hours = self._identify_peaks(demand_distribution)
        
        # 分类时间段
        time_slots = self._classify_time_slots(demand_distribution)
        
        # 统计摘要
        stats = self._calculate_statistics(list(demand_distribution.values()))
        
        # 检测异常
        anomaly_score, is_anomalous = self._detect_anomaly(
            demand_distribution, grid_id, PatternType.DAILY
        )
        
        # 确定时间段
        if data:
            timestamps = [
                r.get('timestamp', datetime.now()) if isinstance(r.get('timestamp'), datetime)
                else datetime.fromisoformat(r.get('timestamp'))
                for r in data if r.get('timestamp')
            ]
            period_start = min(timestamps) if timestamps else datetime.now()
            period_end = max(timestamps) if timestamps else datetime.now()
        else:
            period_start = period_end = datetime.now()
        
        # 创建模式对象
        pattern = TimePattern(
            pattern_id=f"daily_{grid_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            pattern_type=PatternType.DAILY,
            grid_id=grid_id,
            time_slots=time_slots,
            peak_hours=peak_hours,
            off_peak_hours=off_peak_hours,
            demand_distribution=demand_distribution,
            statistical_summary=stats,
            period_start=period_start,
            period_end=period_end,
            is_anomalous=is_anomalous,
            anomaly_score=anomaly_score
        )
        
        # 保存历史
        self.pattern_history[(grid_id, PatternType.DAILY)].append({
            'timestamp': datetime.now(),
            'demand_distribution': demand_distribution,
            'stats': stats
        })
        
        logger.info(f"日模式分析完成，发现 {len(peak_hours)} 个高峰时段")
        return pattern
    
    def analyze_weekly_pattern(self, data: List[Dict[str, Any]],
                                grid_id: str = 'all') -> TimePattern:
        """
        分析周出行模式
        
        Args:
            data: 出行数据列表
            grid_id: 网格 ID
            
        Returns:
            时间模式对象
        """
        if not data:
            logger.warning("没有数据进行周模式分析")
            return self._create_empty_pattern(grid_id, PatternType.WEEKLY)
        
        logger.info(f"开始分析周出行模式，数据点数量: {len(data)}")
        
        # 按星期几统计需求
        day_demand = defaultdict(float)
        day_counts = defaultdict(int)
        
        for record in data:
            timestamp = record.get('timestamp')
            if not timestamp:
                continue
            
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp)
            
            day_of_week = timestamp.weekday()  # 0=Monday, 6=Sunday
            demand = record.get('demand', 1)
            
            day_demand[day_of_week] += demand
            day_counts[day_of_week] += 1
        
        # 计算每天的平均需求
        demand_distribution = {}
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        for day_idx in range(7):
            if day_counts[day_idx] > 0:
                demand_distribution[day_idx] = day_demand[day_idx] / day_counts[day_idx]
            else:
                demand_distribution[day_idx] = 0
        
        # 识别高峰日
        peak_hours = []
        off_peak_hours = []
        
        for day_idx, demand in demand_distribution.items():
            day_info = {
                'day': day_names[day_idx],
                'day_index': day_idx,
                'demand': demand
            }
            
            # 工作日 vs 周末
            if day_idx < 5:  # 工作日
                if demand > np.mean(list(demand_distribution.values())) * 1.2:
                    day_info['type'] = 'peak_day'
                    peak_hours.append(day_info)
                else:
                    day_info['type'] = 'normal_day'
            else:  # 周末
                if demand > np.mean(list(demand_distribution.values())) * 0.8:
                    day_info['type'] = 'weekend_peak'
                    peak_hours.append(day_info)
                else:
                    day_info['type'] = 'weekend_off_peak'
                    off_peak_hours.append(day_info)
        
        # 统计摘要
        stats = self._calculate_statistics(list(demand_distribution.values()))
        
        # 检测异常
        anomaly_score, is_anomalous = self._detect_anomaly(
            demand_distribution, grid_id, PatternType.WEEKLY
        )
        
        # 确定时间段
        if data:
            timestamps = [
                r.get('timestamp', datetime.now()) if isinstance(r.get('timestamp'), datetime)
                else datetime.fromisoformat(r.get('timestamp'))
                for r in data if r.get('timestamp')
            ]
            period_start = min(timestamps) if timestamps else datetime.now()
            period_end = max(timestamps) if timestamps else datetime.now()
        else:
            period_start = period_end = datetime.now()
        
        pattern = TimePattern(
            pattern_id=f"weekly_{grid_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            pattern_type=PatternType.WEEKLY,
            grid_id=grid_id,
            time_slots={},
            peak_hours=peak_hours,
            off_peak_hours=off_peak_hours,
            demand_distribution=demand_distribution,
            statistical_summary=stats,
            period_start=period_start,
            period_end=period_end,
            is_anomalous=is_anomalous,
            anomaly_score=anomaly_score
        )
        
        self.pattern_history[(grid_id, PatternType.WEEKLY)].append({
            'timestamp': datetime.now(),
            'demand_distribution': demand_distribution,
            'stats': stats
        })
        
        logger.info(f"周模式分析完成")
        return pattern
    
    def _identify_peaks(self, demand_distribution: Dict[int, float]) -> Tuple[List[Dict], List[Dict]]:
        """
        识别高峰和非高峰时段
        
        Args:
            demand_distribution: 需求分布
            
        Returns:
            (高峰时段列表, 非高峰时段列表)
        """
        demands = list(demand_distribution.values())
        if not demands:
            return [], []
        
        mean_demand = np.mean(demands)
        std_demand = np.std(demands)
        
        peak_threshold = mean_demand + std_demand
        off_peak_threshold = mean_demand - std_demand * 0.5
        
        peak_hours = []
        off_peak_hours = []
        
        for hour, demand in demand_distribution.items():
            hour_info = {
                'hour': hour,
                'demand': demand,
                'deviation_from_mean': demand - mean_demand
            }
            
            if demand >= peak_threshold:
                # 确定高峰类型
                if 6 <= hour < 10:
                    hour_info['type'] = TimeSlotType.MORNING_PEAK.value
                elif 16 <= hour < 20:
                    hour_info['type'] = TimeSlotType.EVENING_PEAK.value
                else:
                    hour_info['type'] = 'other_peak'
                peak_hours.append(hour_info)
            elif demand <= off_peak_threshold:
                if 0 <= hour < 6:
                    hour_info['type'] = TimeSlotType.NIGHT.value
                else:
                    hour_info['type'] = TimeSlotType.OFF_PEAK.value
                off_peak_hours.append(hour_info)
        
        # 按需求排序
        peak_hours.sort(key=lambda x: x['demand'], reverse=True)
        off_peak_hours.sort(key=lambda x: x['demand'])
        
        return peak_hours, off_peak_hours
    
    def _classify_time_slots(self, demand_distribution: Dict[int, float]) -> Dict[str, Dict]:
        """
        分类时间段
        
        Args:
            demand_distribution: 需求分布
            
        Returns:
            时间段分类
        """
        time_slots = defaultdict(lambda: {'hours': [], 'avg_demand': 0.0, 'total_demand': 0.0})
        
        for hour, demand in demand_distribution.items():
            # 分类时间段
            if 6 <= hour < 10:
                slot = TimeSlotType.MORNING_PEAK.value
            elif 10 <= hour < 16:
                slot = TimeSlotType.MIDDAY.value
            elif 16 <= hour < 20:
                slot = TimeSlotType.EVENING_PEAK.value
            elif 20 <= hour < 24:
                slot = 'late_night'
            else:
                slot = TimeSlotType.NIGHT.value
            
            time_slots[slot]['hours'].append(hour)
            time_slots[slot]['total_demand'] += demand
        
        # 计算平均需求
        for slot, info in time_slots.items():
            if info['hours']:
                info['avg_demand'] = info['total_demand'] / len(info['hours'])
        
        return dict(time_slots)
    
    def _calculate_statistics(self, values: List[float]) -> Dict[str, float]:
        """
        计算统计摘要
        
        Args:
            values: 数值列表
            
        Returns:
            统计摘要
        """
        if not values:
            return {
                'mean': 0.0,
                'median': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'range': 0.0,
                'cv': 0.0
            }
        
        values = np.array(values)
        
        mean = np.mean(values)
        median = np.median(values)
        std = np.std(values)
        min_val = np.min(values)
        max_val = np.max(values)
        range_val = max_val - min_val
        cv = std / mean if mean > 0 else 0.0  # 变异系数
        
        return {
            'mean': float(mean),
            'median': float(median),
            'std': float(std),
            'min': float(min_val),
            'max': float(max_val),
            'range': float(range_val),
            'cv': float(cv)
        }
    
    def _detect_anomaly(self, demand_distribution: Dict[int, float],
                        grid_id: str, pattern_type: PatternType) -> Tuple[float, bool]:
        """
        检测异常模式
        
        Args:
            demand_distribution: 需求分布
            grid_id: 网格 ID
            pattern_type: 模式类型
            
        Returns:
            (异常分数, 是否异常)
        """
        history = self.pattern_history.get((grid_id, pattern_type), [])
        
        if len(history) < 3:
            return 0.0, False  # 历史数据不足，无法检测
        
        # 获取历史需求分布
        historical_demands = []
        for record in history:
            historical_demands.append(list(record['demand_distribution'].values()))
        
        # 计算历史均值和标准差
        historical_means = [np.mean(d) for d in historical_demands]
        historical_stds = [np.std(d) for d in historical_demands]
        
        # 当前统计
        current_demands = list(demand_distribution.values())
        current_mean = np.mean(current_demands)
        current_std = np.std(current_demands)
        
        # 计算异常分数
        mean_diff = abs(current_mean - np.mean(historical_means))
        std_diff = abs(current_std - np.mean(historical_stds))
        
        # 基于 Z-score
        if np.std(historical_means) > 0:
            mean_z = mean_diff / np.std(historical_means)
        else:
            mean_z = 0
        
        if np.std(historical_stds) > 0:
            std_z = std_diff / np.std(historical_stds)
        else:
            std_z = 0
        
        anomaly_score = (mean_z + std_z) / 2
        
        # 判断是否异常（阈值设为 2 个标准差）
        is_anomalous = anomaly_score > 2.0
        
        return float(anomaly_score), is_anomalous
    
    def _create_empty_pattern(self, grid_id: str, pattern_type: PatternType) -> TimePattern:
        """
        创建空的模式对象
        
        Args:
            grid_id: 网格 ID
            pattern_type: 模式类型
            
        Returns:
            空时间模式对象
        """
        return TimePattern(
            pattern_id=f"empty_{pattern_type.value}_{grid_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            pattern_type=pattern_type,
            grid_id=grid_id,
            time_slots={},
            peak_hours=[],
            off_peak_hours=[],
            demand_distribution={},
            statistical_summary={},
            period_start=datetime.now(),
            period_end=datetime.now(),
            is_anomalous=False,
            anomaly_score=0.0
        )


class SpatialPatternAnalyzer:
    """
    空间模式分析器
    分析出行的空间规律，包括热点区域、出行走廊等
    """
    
    def __init__(self, grid_size: int = 500):
        """
        初始化空间模式分析器
        
        Args:
            grid_size: 网格大小（米）
        """
        self.grid_size = grid_size
        logger.info(f"初始化空间模式分析器，网格大小: {grid_size}米")
    
    def analyze_hotspots(self, data: List[Dict[str, Any]],
                          top_k: int = 10) -> List[Dict[str, Any]]:
        """
        分析热点区域
        
        Args:
            data: 出行数据列表
            top_k: 返回前 K 个热点
            
        Returns:
            热点列表
        """
        if not data:
            logger.warning("没有数据进行热点分析")
            return []
        
        logger.info(f"开始分析热点区域，数据点数量: {len(data)}")
        
        # 按网格统计需求
        grid_demand = defaultdict(float)
        grid_locations = {}
        
        for record in data:
            grid_id = record.get('grid_id', 'unknown')
            lat = record.get('latitude', 0)
            lon = record.get('longitude', 0)
            demand = record.get('demand', 1)
            
            grid_demand[grid_id] += demand
            
            if grid_id not in grid_locations:
                grid_locations[grid_id] = {
                    'latitude': lat,
                    'longitude': lon
                }
        
        # 排序并取前 K 个
        sorted_grids = sorted(
            grid_demand.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        hotspots = []
        for i, (grid_id, total_demand) in enumerate(sorted_grids):
            location = grid_locations.get(grid_id, {'latitude': 0, 'longitude': 0})
            
            hotspot = {
                'hotspot_id': f"hotspot_{i+1}",
                'grid_id': grid_id,
                'location': location,
                'total_demand': total_demand,
                'rank': i + 1,
                'demand_density': total_demand / (self.grid_size / 1000) ** 2  # 每平方公里需求
            }
            hotspots.append(hotspot)
        
        logger.info(f"热点分析完成，发现 {len(hotspots)} 个热点区域")
        return hotspots
    
    def analyze_corridors(self, od_data: List[Dict[str, Any]],
                           top_k: int = 5) -> List[Dict[str, Any]]:
        """
        分析出行走廊
        
        Args:
            od_data: OD 数据列表
            top_k: 返回前 K 个走廊
            
        Returns:
            走廊列表
        """
        if not od_data:
            logger.warning("没有数据进行走廊分析")
            return []
        
        logger.info(f"开始分析出行走廊，OD 对数量: {len(od_data)}")
        
        # 统计 OD 对的频率
        corridor_counts = defaultdict(int)
        corridor_info = {}
        
        for record in od_data:
            origin = record.get('origin_grid', 'unknown')
            destination = record.get('destination_grid', 'unknown')
            
            if origin == destination:
                continue  # 跳过起讫点相同的
            
            corridor_key = f"{origin}->{destination}"
            corridor_counts[corridor_key] += 1
            
            if corridor_key not in corridor_info:
                corridor_info[corridor_key] = {
                    'origin': {
                        'grid_id': origin,
                        'latitude': record.get('origin_lat', 0),
                        'longitude': record.get('origin_lon', 0)
                    },
                    'destination': {
                        'grid_id': destination,
                        'latitude': record.get('destination_lat', 0),
                        'longitude': record.get('destination_lon', 0)
                    }
                }
        
        # 排序并取前 K 个
        sorted_corridors = sorted(
            corridor_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        corridors = []
        for i, (corridor_key, count) in enumerate(sorted_corridors):
            info = corridor_info.get(corridor_key, {})
            
            corridor = {
                'corridor_id': f"corridor_{i+1}",
                'corridor_key': corridor_key,
                'origin': info.get('origin', {}),
                'destination': info.get('destination', {}),
                'trip_count': count,
                'rank': i + 1
            }
            corridors.append(corridor)
        
        logger.info(f"走廊分析完成，发现 {len(corridors)} 个主要出行走廊")
        return corridors
    
    def build_od_matrix(self, od_data: List[Dict[str, Any]],
                        time_resolution: str = 'hourly') -> ODMatrix:
        """
        构建起讫点矩阵
        
        Args:
            od_data: OD 数据列表
            time_resolution: 时间分辨率
            
        Returns:
            OD 矩阵对象
        """
        if not od_data:
            logger.warning("没有数据构建 OD 矩阵")
            return self._create_empty_od_matrix()
        
        logger.info(f"开始构建 OD 矩阵，OD 对数量: {len(od_data)}")
        
        # 统计 OD 对
        od_matrix = defaultdict(lambda: defaultdict(int))
        origins = set()
        destinations = set()
        
        for record in od_data:
            origin = record.get('origin_grid', 'unknown')
            destination = record.get('destination_grid', 'unknown')
            
            od_matrix[origin][destination] += 1
            origins.add(origin)
            destinations.add(destination)
        
        # 转换为普通字典
        matrix_dict = {}
        for origin, dests in od_matrix.items():
            matrix_dict[origin] = dict(dests)
        
        # 统计总出行数
        total_trips = sum(
            sum(count for count in dests.values())
            for dests in od_matrix.values()
        )
        
        # 找出最热门的路线
        all_routes = []
        for origin, dests in od_matrix.items():
            for destination, count in dests.items():
                all_routes.append({
                    'origin': origin,
                    'destination': destination,
                    'count': count
                })
        
        all_routes.sort(key=lambda x: x['count'], reverse=True)
        most_popular = all_routes[:10]
        
        # 确定时间段
        if od_data:
            timestamps = []
            for r in od_data:
                ts = r.get('timestamp')
                if ts:
                    if isinstance(ts, str):
                        timestamps.append(datetime.fromisoformat(ts))
                    else:
                        timestamps.append(ts)
            
            period_start = min(timestamps) if timestamps else datetime.now()
            period_end = max(timestamps) if timestamps else datetime.now()
        else:
            period_start = period_end = datetime.now()
        
        od_matrix_obj = ODMatrix(
            matrix_id=f"od_matrix_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            period_start=period_start,
            period_end=period_end,
            time_resolution=time_resolution,
            origins=list(origins),
            destinations=list(destinations),
            matrix=matrix_dict,
            total_trips=total_trips,
            most_popular_routes=most_popular
        )
        
        logger.info(f"OD 矩阵构建完成，总出行数: {total_trips}")
        return od_matrix_obj
    
    def analyze_accessibility(self, data: List[Dict[str, Any]],
                               grid_id: str) -> Dict[str, float]:
        """
        分析区域可达性
        
        Args:
            data: 出行数据
            grid_id: 网格 ID
            
        Returns:
            可达性指标
        """
        if not data:
            return {
                'internal_accessibility': 0.0,
                'external_accessibility': 0.0,
                'overall_accessibility': 0.0
            }
        
        # 统计从该网格出发的出行
        outgoing_trips = [r for r in data if r.get('origin_grid') == grid_id]
        incoming_trips = [r for r in data if r.get('destination_grid') == grid_id]
        
        internal_trips = [
            r for r in data
            if r.get('origin_grid') == grid_id and r.get('destination_grid') == grid_id
        ]
        
        # 计算可达性指标
        total_trips = len(outgoing_trips) + len(incoming_trips)
        
        if total_trips == 0:
            return {
                'internal_accessibility': 0.0,
                'external_accessibility': 0.0,
                'overall_accessibility': 0.0
            }
        
        # 内部可达性
        internal_ratio = len(internal_trips) / max(1, len(outgoing_trips))
        
        # 外部可达性（连接的不同区域数量）
        connected_grids = set()
        for trip in outgoing_trips:
            dest = trip.get('destination_grid')
            if dest and dest != grid_id:
                connected_grids.add(dest)
        
        external_accessibility = len(connected_grids) / max(1, len(outgoing_trips))
        
        # 综合可达性
        overall = (internal_ratio + external_accessibility) / 2
        
        return {
            'internal_accessibility': float(internal_ratio),
            'external_accessibility': float(external_accessibility),
            'overall_accessibility': float(overall),
            'connected_grids_count': len(connected_grids),
            'outgoing_trips': len(outgoing_trips),
            'incoming_trips': len(incoming_trips)
        }
    
    def _create_empty_od_matrix(self) -> ODMatrix:
        """
        创建空的 OD 矩阵
        
        Returns:
            空 OD 矩阵对象
        """
        return ODMatrix(
            matrix_id=f"empty_od_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            period_start=datetime.now(),
            period_end=datetime.now(),
            time_resolution='hourly',
            origins=[],
            destinations=[],
            matrix={},
            total_trips=0,
            most_popular_routes=[]
        )


class PatternComparator:
    """
    模式比较器
    比较不同时间段或不同区域的出行模式
    """
    
    def __init__(self):
        """
        初始化模式比较器
        """
        logger.info("初始化模式比较器")
    
    def compare_patterns(self, pattern1: TimePattern, 
                         pattern2: TimePattern) -> Dict[str, Any]:
        """
        比较两个时间模式
        
        Args:
            pattern1: 第一个模式
            pattern2: 第二个模式
            
        Returns:
            比较结果
        """
        comparison = {
            'pattern1_id': pattern1.pattern_id,
            'pattern2_id': pattern2.pattern_id,
            'pattern1_type': pattern1.pattern_type.value,
            'pattern2_type': pattern2.pattern_type.value,
            'similarity_score': 0.0,
            'differences': {},
            'peak_changes': []
        }
        
        # 计算需求分布相似度
        dist1 = pattern1.demand_distribution
        dist2 = pattern2.demand_distribution
        
        if dist1 and dist2:
            # 获取所有键
            all_keys = set(dist1.keys()) | set(dist2.keys())
            
            # 计算余弦相似度
            vec1 = np.array([dist1.get(k, 0) for k in all_keys])
            vec2 = np.array([dist2.get(k, 0) for k in all_keys])
            
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 > 0 and norm2 > 0:
                similarity = np.dot(vec1, vec2) / (norm1 * norm2)
            else:
                similarity = 0.0
            
            comparison['similarity_score'] = float(similarity)
            
            # 找出差异较大的时段
            for key in all_keys:
                val1 = dist1.get(key, 0)
                val2 = dist2.get(key, 0)
                
                if max(val1, val2) > 0:
                    diff_pct = abs(val1 - val2) / max(val1, val2)
                    if diff_pct > 0.3:  # 差异超过 30%
                        comparison['differences'][str(key)] = {
                            'pattern1_value': val1,
                            'pattern2_value': val2,
                            'difference_percent': diff_pct * 100
                        }
        
        # 比较高峰时段
        peaks1 = {(p['hour'] if 'hour' in p else p.get('day_index')) for p in pattern1.peak_hours}
        peaks2 = {(p['hour'] if 'hour' in p else p.get('day_index')) for p in pattern2.peak_hours}
        
        comparison['peak_changes'] = {
            'new_peaks': list(peaks2 - peaks1),
            'lost_peaks': list(peaks1 - peaks2),
            'common_peaks': list(peaks1 & peaks2)
        }
        
        return comparison
    
    def detect_pattern_shift(self, historical_patterns: List[TimePattern],
                             current_pattern: TimePattern) -> Dict[str, Any]:
        """
        检测模式变化
        
        Args:
            historical_patterns: 历史模式列表
            current_pattern: 当前模式
            
        Returns:
            模式变化检测结果
        """
        if not historical_patterns:
            return {
                'has_shift': False,
                'shift_score': 0.0,
                'details': '没有历史模式进行比较'
            }
        
        # 计算与历史模式的平均相似度
        similarities = []
        for hist_pattern in historical_patterns[-5:]:  # 取最近 5 个
            comparison = self.compare_patterns(hist_pattern, current_pattern)
            similarities.append(comparison['similarity_score'])
        
        avg_similarity = np.mean(similarities) if similarities else 1.0
        std_similarity = np.std(similarities) if len(similarities) > 1 else 0.0
        
        # 检测是否有显著变化（相似度低于均值 - 2个标准差）
        threshold = avg_similarity - 2 * std_similarity if std_similarity > 0 else 0.7
        
        has_shift = avg_similarity < threshold
        
        return {
            'has_shift': has_shift,
            'shift_score': float(1.0 - avg_similarity),
            'avg_similarity': float(avg_similarity),
            'threshold': float(threshold),
            'comparison_count': len(similarities)
        }


class TravelPatternAnalyzer:
    """
    出行模式分析器主类
    整合时间模式、空间模式和模式比较功能
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化出行模式分析器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 初始化各分析器
        self.time_analyzer = TimePatternAnalyzer(
            time_interval=self.config.get('time_interval', 60)
        )
        
        self.spatial_analyzer = SpatialPatternAnalyzer(
            grid_size=self.config.get('grid_size', 500)
        )
        
        self.comparator = PatternComparator()
        
        logger.info("出行模式分析器初始化完成")
    
    def analyze_comprehensive(self, time_data: List[Dict[str, Any]],
                               spatial_data: List[Dict[str, Any]],
                               od_data: List[Dict[str, Any]],
                               grid_id: str = 'all') -> Dict[str, Any]:
        """
        综合分析出行模式
        
        Args:
            time_data: 时间序列数据
            spatial_data: 空间数据
            od_data: OD 数据
            grid_id: 网格 ID
            
        Returns:
            综合分析结果
        """
        logger.info(f"开始综合分析出行模式，网格: {grid_id}")
        
        result = {
            'analysis_time': datetime.now().isoformat(),
            'grid_id': grid_id,
            'time_patterns': {},
            'spatial_patterns': {},
            'od_matrix': None,
            'summary': {}
        }
        
        # 时间模式分析
        if time_data:
            result['time_patterns']['daily'] = self.time_analyzer.analyze_daily_pattern(
                time_data, grid_id
            ).to_dict()
            
            result['time_patterns']['weekly'] = self.time_analyzer.analyze_weekly_pattern(
                time_data, grid_id
            ).to_dict()
        
        # 空间模式分析
        if spatial_data:
            result['spatial_patterns']['hotspots'] = self.spatial_analyzer.analyze_hotspots(
                spatial_data
            )
        
        # OD 矩阵分析
        if od_data:
            od_matrix = self.spatial_analyzer.build_od_matrix(od_data)
            result['od_matrix'] = od_matrix.to_dict()
            
            # 出行走廊分析
            result['spatial_patterns']['corridors'] = self.spatial_analyzer.analyze_corridors(
                od_data
            )
        
        # 生成摘要
        result['summary'] = self._generate_summary(result)
        
        logger.info(f"综合分析完成")
        return result
    
    def _generate_summary(self, analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成分析摘要
        
        Args:
            analysis_result: 分析结果
            
        Returns:
            摘要信息
        """
        summary = {
            'key_insights': [],
            'recommendations': [],
            'statistics': {}
        }
        
        # 时间模式摘要
        time_patterns = analysis_result.get('time_patterns', {})
        
        if 'daily' in time_patterns:
            daily = time_patterns['daily']
            peak_hours = daily.get('peak_hours', [])
            
            if peak_hours:
                peak_info = peak_hours[0]
                summary['key_insights'].append(
                    f"早高峰时段: {peak_info.get('hour')}时，需求强度最高"
                )
            
            if daily.get('anomaly', {}).get('is_anomalous'):
                summary['key_insights'].append(
                    f"检测到异常模式，异常分数: {daily['anomaly']['score']:.2f}"
                )
        
        # 空间模式摘要
        spatial_patterns = analysis_result.get('spatial_patterns', {})
        
        hotspots = spatial_patterns.get('hotspots', [])
        if hotspots:
            top_hotspot = hotspots[0]
            summary['key_insights'].append(
                f"最热门区域: 网格 {top_hotspot['grid_id']}，总需求 {top_hotspot['total_demand']}"
            )
        
        corridors = spatial_patterns.get('corridors', [])
        if corridors:
            top_corridor = corridors[0]
            summary['key_insights'].append(
                f"最繁忙出行走廊: {top_corridor['corridor_key']}，出行次数 {top_corridor['trip_count']}"
            )
        
        # OD 矩阵摘要
        od_matrix = analysis_result.get('od_matrix')
        if od_matrix:
            summary['statistics']['total_trips'] = od_matrix.get('total_trips', 0)
            summary['statistics']['origin_count'] = len(od_matrix.get('origins', []))
            summary['statistics']['destination_count'] = len(od_matrix.get('destinations', []))
        
        # 生成建议
        if hotspots and len(hotspots) >= 3:
            summary['recommendations'].append(
                "建议在高峰时段增加热门区域的运力供给"
            )
        
        if corridors and len(corridors) >= 2:
            summary['recommendations'].append(
                "建议优化主要出行走廊的路线规划"
            )
        
        return summary
    
    def detect_anomalous_patterns(self, current_data: List[Dict[str, Any]],
                                   historical_data: List[List[Dict[str, Any]]],
                                   grid_id: str = 'all') -> Dict[str, Any]:
        """
        检测异常模式
        
        Args:
            current_data: 当前数据
            historical_data: 历史数据列表
            grid_id: 网格 ID
            
        Returns:
            异常检测结果
        """
        logger.info(f"开始检测异常模式，网格: {grid_id}")
        
        # 分析当前模式
        current_pattern = self.time_analyzer.analyze_daily_pattern(current_data, grid_id)
        
        # 分析历史模式
        historical_patterns = []
        for hist_data in historical_data:
            hist_pattern = self.time_analyzer.analyze_daily_pattern(hist_data, grid_id)
            historical_patterns.append(hist_pattern)
        
        # 检测变化
        shift_result = self.comparator.detect_pattern_shift(
            historical_patterns, current_pattern
        )
        
        result = {
            'grid_id': grid_id,
            'detection_time': datetime.now().isoformat(),
            'current_pattern': current_pattern.to_dict(),
            'shift_detection': shift_result,
            'anomaly_details': {}
        }
        
        # 如果检测到变化，比较详细差异
        if shift_result['has_shift'] and historical_patterns:
            latest_hist = historical_patterns[-1]
            comparison = self.comparator.compare_patterns(latest_hist, current_pattern)
            result['anomaly_details']['comparison_with_latest'] = comparison
        
        logger.info(f"异常检测完成，是否有变化: {shift_result['has_shift']}")
        return result


def create_pattern_analyzer(config: Dict[str, Any] = None) -> TravelPatternAnalyzer:
    """
    工厂函数：创建出行模式分析器
    
    Args:
        config: 配置字典
        
    Returns:
        出行模式分析器实例
    """
    return TravelPatternAnalyzer(config)
