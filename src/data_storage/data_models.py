"""
数据模型定义
定义出租车需求预测系统的核心数据模型
"""

import json
import hashlib
from datetime import datetime
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
import uuid


class OrderStatus(Enum):
    """订单状态枚举"""
    PENDING = "pending"
    ACCEPTED = "accepted"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    NO_SHOW = "no_show"


class WeatherCondition(Enum):
    """天气状况枚举"""
    SUNNY = "sunny"
    CLOUDY = "cloudy"
    RAINY = "rainy"
    HEAVY_RAIN = "heavy_rain"
    SNOWY = "snowy"
    HEAVY_SNOW = "heavy_snow"
    FOGGY = "foggy"
    WINDY = "windy"
    STORMY = "stormy"


class DemandLevel(Enum):
    """需求等级枚举"""
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"
    EXTREME = "extreme"


class SupplyDemandStatus(Enum):
    """供需状态枚举"""
    SUPPLY_EXCEED = "supply_exceed"
    BALANCED = "balanced"
    DEMAND_EXCEED = "demand_exceed"
    CRITICAL_SHORTAGE = "critical_shortage"


@dataclass
class GPSTrajectory:
    """
    GPS 轨迹数据模型
    存储出租车实时位置、速度、方向等信息
    """
    taxi_id: str
    timestamp: datetime
    latitude: float
    longitude: float
    speed: float
    direction: float
    altitude: float
    accuracy: float
    status: str
    passenger_count: int
    data_source: str = "gps_device"
    created_at: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            字典表示
        """
        data = asdict(self)
        # 转换 datetime 为 ISO 字符串
        data['timestamp'] = self.timestamp.isoformat() if self.timestamp else None
        data['created_at'] = self.created_at.isoformat() if self.created_at else None
        return data
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GPSTrajectory':
        """
        从字典创建对象
        
        Args:
            data: 字典数据
            
        Returns:
            GPSTrajectory 对象
        """
        # 解析 datetime
        if isinstance(data.get('timestamp'), str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        if isinstance(data.get('created_at'), str):
            data['created_at'] = datetime.fromisoformat(data['created_at'])
        
        return cls(**data)
    
    def get_grid_id(self, grid_size: int = 500) -> str:
        """
        获取所在网格 ID
        
        Args:
            grid_size: 网格大小（米）
            
        Returns:
            网格 ID
        """
        lat_step = grid_size / 111000  # 纬度每度约 111km
        lon_step = grid_size / (111000 * abs(self.latitude))  # 经度每度距离随纬度变化
        
        grid_lat = int(self.latitude / lat_step)
        grid_lon = int(self.longitude / lon_step)
        
        return f"grid_{grid_lat}_{grid_lon}"
    
    def calculate_hash(self) -> str:
        """
        计算数据哈希值
        
        Returns:
            哈希字符串
        """
        content = f"{self.taxi_id}_{self.timestamp.isoformat()}_{self.latitude}_{self.longitude}"
        return hashlib.md5(content.encode()).hexdigest()


@dataclass
class OrderData:
    """
    订单数据模型
    存储出租车运营订单信息
    """
    order_id: str
    taxi_id: str
    driver_id: str
    passenger_id: Optional[str]
    
    pickup_latitude: float
    pickup_longitude: float
    pickup_time: datetime
    
    dropoff_latitude: float
    dropoff_longitude: float
    dropoff_time: Optional[datetime]
    
    distance: float
    fare_amount: float
    tip_amount: float
    tolls_amount: float
    total_amount: float
    
    payment_type: str
    status: OrderStatus
    
    request_time: datetime
    accept_time: Optional[datetime]
    cancel_time: Optional[datetime]
    cancel_reason: Optional[str]
    
    passenger_count: int
    luggage_count: int
    is_shared: bool
    has_pets: bool
    
    data_source: str = "order_system"
    created_at: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            字典表示
        """
        data = asdict(self)
        # 转换枚举
        data['status'] = self.status.value
        # 转换 datetime
        data['pickup_time'] = self.pickup_time.isoformat() if self.pickup_time else None
        data['dropoff_time'] = self.dropoff_time.isoformat() if self.dropoff_time else None
        data['request_time'] = self.request_time.isoformat() if self.request_time else None
        data['accept_time'] = self.accept_time.isoformat() if self.accept_time else None
        data['cancel_time'] = self.cancel_time.isoformat() if self.cancel_time else None
        data['created_at'] = self.created_at.isoformat() if self.created_at else None
        return data
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'OrderData':
        """
        从字典创建对象
        
        Args:
            data: 字典数据
            
        Returns:
            OrderData 对象
        """
        # 解析枚举
        if isinstance(data.get('status'), str):
            data['status'] = OrderStatus(data['status'])
        
        # 解析 datetime
        datetime_fields = ['pickup_time', 'dropoff_time', 'request_time', 
                          'accept_time', 'cancel_time', 'created_at']
        for field_name in datetime_fields:
            if isinstance(data.get(field_name), str):
                data[field_name] = datetime.fromisoformat(data[field_name])
        
        return cls(**data)
    
    def get_trip_duration(self) -> Optional[int]:
        """
        获取行程时长（秒）
        
        Returns:
            行程时长，未完成则返回 None
        """
        if self.dropoff_time and self.pickup_time:
            return int((self.dropoff_time - self.pickup_time).total_seconds())
        return None
    
    def get_wait_time(self) -> Optional[int]:
        """
        获取等待时长（秒）
        
        Returns:
            等待时长
        """
        if self.accept_time and self.request_time:
            return int((self.accept_time - self.request_time).total_seconds())
        return None
    
    def get_average_speed(self) -> Optional[float]:
        """
        获取平均速度（km/h）
        
        Returns:
            平均速度
        """
        duration = self.get_trip_duration()
        if duration and self.distance > 0:
            # 距离是米，时间是秒，转换为 km/h
            return (self.distance / 1000) / (duration / 3600)
        return None
    
    def get_pickup_grid_id(self, grid_size: int = 500) -> str:
        """
        获取上车点网格 ID
        
        Args:
            grid_size: 网格大小
            
        Returns:
            网格 ID
        """
        lat_step = grid_size / 111000
        lon_step = grid_size / (111000 * abs(self.pickup_latitude))
        
        grid_lat = int(self.pickup_latitude / lat_step)
        grid_lon = int(self.pickup_longitude / lon_step)
        
        return f"pickup_grid_{grid_lat}_{grid_lon}"
    
    def get_dropoff_grid_id(self, grid_size: int = 500) -> str:
        """
        获取下车点网格 ID
        
        Args:
            grid_size: 网格大小
            
        Returns:
            网格 ID
        """
        lat_step = grid_size / 111000
        lon_step = grid_size / (111000 * abs(self.dropoff_latitude))
        
        grid_lat = int(self.dropoff_latitude / lat_step)
        grid_lon = int(self.dropoff_longitude / lon_step)
        
        return f"dropoff_grid_{grid_lat}_{grid_lon}"


@dataclass
class EnvironmentData:
    """
    时空环境数据模型
    存储城市空间环境信息，如 POI、道路网络、区域属性等
    """
    grid_id: str
    timestamp: datetime
    
    latitude: float
    longitude: float
    
    area_type: str
    population_density: float
    building_density: float
    
    poi_count: int
    poi_types: Dict[str, int]
    
    road_density: float
    intersection_count: int
    public_transit_stops: int
    
    commercial_area: bool
    residential_area: bool
    industrial_area: bool
    entertainment_area: bool
    transportation_hub: bool
    
    land_value: float
    development_level: str
    
    data_source: str = "gis_system"
    created_at: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            字典表示
        """
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat() if self.timestamp else None
        data['created_at'] = self.created_at.isoformat() if self.created_at else None
        return data
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnvironmentData':
        """
        从字典创建对象
        
        Args:
            data: 字典数据
            
        Returns:
            EnvironmentData 对象
        """
        if isinstance(data.get('timestamp'), str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        if isinstance(data.get('created_at'), str):
            data['created_at'] = datetime.fromisoformat(data['created_at'])
        
        return cls(**data)
    
    def get_area_complexity(self) -> float:
        """
        计算区域复杂度
        
        Returns:
            复杂度评分 (0-1)
        """
        complexity = 0.0
        
        # 基于 POI 多样性
        if self.poi_types:
            complexity += min(len(self.poi_types) / 10, 0.3)
        
        # 基于区域类型多样性
        area_types = [self.commercial_area, self.residential_area, 
                     self.industrial_area, self.entertainment_area,
                     self.transportation_hub]
        complexity += sum(area_types) * 0.1
        
        # 基于基础设施密度
        infrastructure_score = min(
            (self.road_density / 10 + self.intersection_count / 50 + 
             self.public_transit_stops / 20) / 3, 0.5
        )
        complexity += infrastructure_score
        
        return min(complexity, 1.0)


@dataclass
class WeatherData:
    """
    气象数据模型
    存储天气信息，包括温度、湿度、降水、风力等
    """
    grid_id: str
    timestamp: datetime
    
    temperature: float
    feels_like_temperature: float
    humidity: float
    pressure: float
    
    weather_condition: WeatherCondition
    precipitation: float
    precipitation_type: str
    
    wind_speed: float
    wind_direction: float
    wind_gust: float
    
    visibility: float
    uv_index: int
    cloud_cover: float
    
    sunrise_time: Optional[datetime]
    sunset_time: Optional[datetime]
    
    data_source: str = "weather_api"
    created_at: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            字典表示
        """
        data = asdict(self)
        data['weather_condition'] = self.weather_condition.value
        data['timestamp'] = self.timestamp.isoformat() if self.timestamp else None
        data['sunrise_time'] = self.sunrise_time.isoformat() if self.sunrise_time else None
        data['sunset_time'] = self.sunset_time.isoformat() if self.sunset_time else None
        data['created_at'] = self.created_at.isoformat() if self.created_at else None
        return data
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WeatherData':
        """
        从字典创建对象
        
        Args:
            data: 字典数据
            
        Returns:
            WeatherData 对象
        """
        if isinstance(data.get('weather_condition'), str):
            data['weather_condition'] = WeatherCondition(data['weather_condition'])
        
        datetime_fields = ['timestamp', 'sunrise_time', 'sunset_time', 'created_at']
        for field_name in datetime_fields:
            if isinstance(data.get(field_name), str):
                data[field_name] = datetime.fromisoformat(data[field_name])
        
        return cls(**data)
    
    def get_weather_impact_score(self) -> float:
        """
        计算天气对出行的影响评分
        
        Returns:
            影响评分 (0-1，越高表示影响越大)
        """
        impact = 0.0
        
        # 温度影响
        if self.temperature < 0 or self.temperature > 35:
            impact += 0.15
        elif self.temperature < 5 or self.temperature > 30:
            impact += 0.1
        
        # 天气状况影响
        condition_impacts = {
            WeatherCondition.SUNNY: 0.0,
            WeatherCondition.CLOUDY: 0.05,
            WeatherCondition.RAINY: 0.2,
            WeatherCondition.HEAVY_RAIN: 0.4,
            WeatherCondition.SNOWY: 0.3,
            WeatherCondition.HEAVY_SNOW: 0.5,
            WeatherCondition.FOGGY: 0.35,
            WeatherCondition.WINDY: 0.15,
            WeatherCondition.STORMY: 0.6
        }
        impact += condition_impacts.get(self.weather_condition, 0.1)
        
        # 降水影响
        if self.precipitation > 10:
            impact += 0.15
        elif self.precipitation > 5:
            impact += 0.1
        elif self.precipitation > 0:
            impact += 0.05
        
        # 风力影响
        if self.wind_speed > 20:
            impact += 0.15
        elif self.wind_speed > 10:
            impact += 0.1
        elif self.wind_speed > 5:
            impact += 0.05
        
        # 能见度影响
        if self.visibility < 1:
            impact += 0.2
        elif self.visibility < 3:
            impact += 0.1
        elif self.visibility < 5:
            impact += 0.05
        
        return min(impact, 1.0)
    
    def is_holiday_weather(self) -> bool:
        """
        判断是否为适合出行的天气
        
        Returns:
            是否适合出行
        """
        good_conditions = [WeatherCondition.SUNNY, WeatherCondition.CLOUDY]
        return (self.weather_condition in good_conditions and 
                self.temperature > 10 and 
                self.temperature < 30 and
                self.precipitation < 1)


@dataclass
class PublicOpinionData:
    """
    舆情数据模型
    存储社交媒体、新闻等舆情信息
    """
    source: str
    source_id: str
    timestamp: datetime
    
    content: str
    sentiment: float
    sentiment_label: str
    
    keywords: List[str]
    entities: List[Dict[str, Any]]
    
    location_mentions: List[Dict[str, Any]]
    time_mentions: List[str]
    
    author_id: str
    author_name: str
    author_location: Optional[str]
    
    engagement: Dict[str, int]
    
    is_event_related: bool
    event_type: Optional[str]
    event_severity: Optional[int]
    
    data_source: str = "social_media"
    created_at: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            字典表示
        """
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat() if self.timestamp else None
        data['created_at'] = self.created_at.isoformat() if self.created_at else None
        return data
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PublicOpinionData':
        """
        从字典创建对象
        
        Args:
            data: 字典数据
            
        Returns:
            PublicOpinionData 对象
        """
        if isinstance(data.get('timestamp'), str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        if isinstance(data.get('created_at'), str):
            data['created_at'] = datetime.fromisoformat(data['created_at'])
        
        return cls(**data)
    
    def get_engagement_score(self) -> float:
        """
        计算互动评分
        
        Returns:
            互动评分
        """
        if not self.engagement:
            return 0.0
        
        likes = self.engagement.get('likes', 0)
        shares = self.engagement.get('shares', 0)
        comments = self.engagement.get('comments', 0)
        views = self.engagement.get('views', 0)
        
        # 加权计算
        score = likes * 1 + shares * 5 + comments * 3 + views * 0.1
        return score
    
    def get_impact_score(self) -> float:
        """
        计算影响评分
        
        Returns:
            影响评分 (0-1)
        """
        score = 0.0
        
        # 情感极性影响
        if abs(self.sentiment) > 0.7:
            score += 0.3
        elif abs(self.sentiment) > 0.4:
            score += 0.15
        
        # 事件相关影响
        if self.is_event_related:
            score += 0.2
            if self.event_severity:
                score += min(self.event_severity / 10, 0.3)
        
        # 互动影响
        engagement_score = self.get_engagement_score()
        if engagement_score > 10000:
            score += 0.3
        elif engagement_score > 1000:
            score += 0.15
        elif engagement_score > 100:
            score += 0.05
        
        return min(score, 1.0)


@dataclass
class DemandPrediction:
    """
    需求预测结果模型
    存储不同时间尺度和空间尺度的需求预测结果
    """
    grid_id: str
    timestamp: datetime
    prediction_time: datetime
    
    prediction_horizon: int
    time_scale: str
    spatial_scale: str
    
    predicted_demand: float
    confidence_interval: Dict[str, float]
    demand_level: DemandLevel
    
    features_used: List[str]
    model_type: str
    model_version: str
    
    historical_demand: List[float]
    trend_component: float
    seasonal_component: float
    residual_component: float
    
    weather_factor: float
    holiday_factor: float
    event_factor: float
    
    data_source: str = "prediction_model"
    created_at: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            字典表示
        """
        data = asdict(self)
        data['demand_level'] = self.demand_level.value
        data['timestamp'] = self.timestamp.isoformat() if self.timestamp else None
        data['prediction_time'] = self.prediction_time.isoformat() if self.prediction_time else None
        data['created_at'] = self.created_at.isoformat() if self.created_at else None
        return data
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DemandPrediction':
        """
        从字典创建对象
        
        Args:
            data: 字典数据
            
        Returns:
            DemandPrediction 对象
        """
        if isinstance(data.get('demand_level'), str):
            data['demand_level'] = DemandLevel(data['demand_level'])
        
        datetime_fields = ['timestamp', 'prediction_time', 'created_at']
        for field_name in datetime_fields:
            if isinstance(data.get(field_name), str):
                data[field_name] = datetime.fromisoformat(data[field_name])
        
        return cls(**data)
    
    def get_prediction_accuracy_estimate(self) -> float:
        """
        估算预测准确度
        
        Returns:
            准确度估计 (0-1)
        """
        accuracy = 0.7  # 基础准确度
        
        # 预测时间越近，准确度越高
        if self.prediction_horizon <= 15:
            accuracy += 0.15
        elif self.prediction_horizon <= 30:
            accuracy += 0.1
        elif self.prediction_horizon <= 60:
            accuracy += 0.05
        
        # 置信区间越窄，准确度越高
        if 'lower' in self.confidence_interval and 'upper' in self.confidence_interval:
            ci_width = self.confidence_interval['upper'] - self.confidence_interval['lower']
            if self.predicted_demand > 0:
                ci_ratio = ci_width / self.predicted_demand
                if ci_ratio < 0.1:
                    accuracy += 0.1
                elif ci_ratio < 0.2:
                    accuracy += 0.05
        
        return min(accuracy, 0.95)


@dataclass
class SupplyDemandMatch:
    """
    供需匹配结果模型
    存储区域供需匹配状态和运力缺口信息
    """
    grid_id: str
    timestamp: datetime
    
    supply_count: int
    demand_count: int
    supply_demand_ratio: float
    
    status: SupplyDemandStatus
    gap_count: int
    gap_severity: str
    
    available_taxis: List[Dict[str, Any]]
    pending_requests: List[Dict[str, Any]]
    
    avg_wait_time: float
    avg_pickup_distance: float
    
    matching_suggestions: List[Dict[str, Any]]
    
    weather_impact: float
    time_impact: float
    event_impact: float
    
    data_source: str = "matching_algorithm"
    created_at: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            字典表示
        """
        data = asdict(self)
        data['status'] = self.status.value
        data['timestamp'] = self.timestamp.isoformat() if self.timestamp else None
        data['created_at'] = self.created_at.isoformat() if self.created_at else None
        return data
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SupplyDemandMatch':
        """
        从字典创建对象
        
        Args:
            data: 字典数据
            
        Returns:
            SupplyDemandMatch 对象
        """
        if isinstance(data.get('status'), str):
            data['status'] = SupplyDemandStatus(data['status'])
        
        datetime_fields = ['timestamp', 'created_at']
        for field_name in datetime_fields:
            if isinstance(data.get(field_name), str):
                data[field_name] = datetime.fromisoformat(data[field_name])
        
        return cls(**data)
    
    def get_urgency_score(self) -> float:
        """
        计算紧急程度评分
        
        Returns:
            紧急程度评分 (0-1)
        """
        urgency = 0.0
        
        # 供需比影响
        if self.supply_demand_ratio < 0.3:
            urgency += 0.4
        elif self.supply_demand_ratio < 0.5:
            urgency += 0.25
        elif self.supply_demand_ratio < 0.7:
            urgency += 0.1
        
        # 缺口数量影响
        if self.gap_count > 50:
            urgency += 0.3
        elif self.gap_count > 20:
            urgency += 0.15
        elif self.gap_count > 10:
            urgency += 0.05
        
        # 等待时间影响
        if self.avg_wait_time > 600:
            urgency += 0.2
        elif self.avg_wait_time > 300:
            urgency += 0.1
        elif self.avg_wait_time > 180:
            urgency += 0.05
        
        # 外部因素影响
        urgency += max(self.weather_impact, self.time_impact, self.event_impact) * 0.2
        
        return min(urgency, 1.0)


@dataclass
class TravelPattern:
    """
    出行规律模型
    存储分析得到的出行规律和模式
    """
    grid_id: str
    pattern_type: str
    time_scale: str
    
    timestamp: datetime
    period_start: datetime
    period_end: datetime
    
    pattern_features: Dict[str, Any]
    
    peak_hours: List[Dict[str, Any]]
    off_peak_hours: List[Dict[str, Any]]
    
    hotspots: List[Dict[str, Any]]
    corridors: List[Dict[str, Any]]
    
    origin_destination_matrix: Dict[str, Dict[str, int]]
    
    statistical_summary: Dict[str, float]
    
    anomaly_score: float
    is_anomalous: bool
    
    data_source: str = "pattern_analysis"
    created_at: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            字典表示
        """
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat() if self.timestamp else None
        data['period_start'] = self.period_start.isoformat() if self.period_start else None
        data['period_end'] = self.period_end.isoformat() if self.period_end else None
        data['created_at'] = self.created_at.isoformat() if self.created_at else None
        return data
    
    def to_json(self) -> str:
        """
        转换为 JSON 字符串
        
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TravelPattern':
        """
        从字典创建对象
        
        Args:
            data: 字典数据
            
        Returns:
            TravelPattern 对象
        """
        datetime_fields = ['timestamp', 'period_start', 'period_end', 'created_at']
        for field_name in datetime_fields:
            if isinstance(data.get(field_name), str):
                data[field_name] = datetime.fromisoformat(data[field_name])
        
        return cls(**data)
    
    def get_pattern_stability(self) -> float:
        """
        计算模式稳定性
        
        Returns:
            稳定性评分 (0-1)
        """
        if not self.statistical_summary:
            return 0.5
        
        # 基于方差和变异系数
        variance = self.statistical_summary.get('variance', 0)
        mean = self.statistical_summary.get('mean', 0)
        
        if mean == 0:
            return 0.5
        
        cv = variance / mean  # 变异系数
        
        # 变异系数越小，稳定性越高
        stability = max(0, 1 - min(cv, 1))
        
        return stability


# 数据模型注册中心
DATA_MODEL_REGISTRY = {
    'gps_trajectory': GPSTrajectory,
    'order_data': OrderData,
    'environment_data': EnvironmentData,
    'weather_data': WeatherData,
    'public_opinion': PublicOpinionData,
    'demand_prediction': DemandPrediction,
    'supply_demand_match': SupplyDemandMatch,
    'travel_pattern': TravelPattern,
}


def get_model_class(model_name: str) -> Any:
    """
    根据模型名称获取模型类
    
    Args:
        model_name: 模型名称
        
    Returns:
        模型类
    """
    return DATA_MODEL_REGISTRY.get(model_name)


def create_model(model_name: str, data: Dict[str, Any]) -> Any:
    """
    创建模型实例
    
    Args:
        model_name: 模型名称
        data: 数据字典
        
    Returns:
        模型实例
    """
    model_class = get_model_class(model_name)
    if model_class:
        return model_class.from_dict(data)
    return None
