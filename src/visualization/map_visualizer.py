"""
地图可视化模块
提供基于地图的出租车需求、运力分布、热点区域等可视化功能
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import math

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MapLayerType(Enum):
    """地图图层类型枚举"""
    DEMAND_HEATMAP = "demand_heatmap"
    SUPPLY_DENSITY = "supply_density"
    HOTSPOTS = "hotspots"
    TAXI_TRACKS = "taxi_tracks"
    OD_FLOWS = "od_flows"
    GAP_AREAS = "gap_areas"


class ColorScheme(Enum):
    """颜色方案枚举"""
    VIRIDIS = "viridis"
    PLASMA = "plasma"
    INFERNO = "inferno"
    MAGMA = "magma"
    CIVIDIS = "cividis"
    RDYLGN = "rdylgn"
    YLORRD = "ylorrd"
    BLUES = "blues"
    REDS = "reds"
    CUSTOM = "custom"


@dataclass
class MapLayer:
    """
    地图图层类
    """
    layer_id: str
    layer_type: MapLayerType
    name: str
    data: List[Dict[str, Any]]
    style: Dict[str, Any]
    visible: bool = True
    opacity: float = 0.7
    z_index: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'layer_id': self.layer_id,
            'layer_type': self.layer_type.value,
            'name': self.name,
            'data_count': len(self.data),
            'style': self.style,
            'visible': self.visible,
            'opacity': self.opacity,
            'z_index': self.z_index
        }


@dataclass
class MapViewState:
    """
    地图视图状态类
    """
    center_lat: float
    center_lon: float
    zoom: int
    bearing: float = 0.0
    pitch: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'center': [self.center_lon, self.center_lat],
            'zoom': self.zoom,
            'bearing': self.bearing,
            'pitch': self.pitch
        }


class HeatmapGenerator:
    """
    热力图生成器
    """
    
    def __init__(self, color_scheme: ColorScheme = ColorScheme.VIRIDIS):
        """
        初始化热力图生成器
        
        Args:
            color_scheme: 颜色方案
        """
        self.color_scheme = color_scheme
        self.color_palettes = self._init_color_palettes()
        logger.info(f"热力图生成器初始化，颜色方案: {color_scheme.value}")
    
    def _init_color_palettes(self) -> Dict[ColorScheme, List[str]]:
        """
        初始化颜色调色板
        
        Returns:
            颜色方案字典
        """
        return {
            ColorScheme.VIRIDIS: [
                '#440154', '#482878', '#3e4989', '#31688e',
                '#26828e', '#1f9e89', '#35b779', '#6ece58',
                '#b5de2b', '#fde725'
            ],
            ColorScheme.PLASMA: [
                '#0d0887', '#46039f', '#7201a8', '#9c179e',
                '#bd3786', '#d8576b', '#ed7953', '#fb9f3a',
                '#fdca26', '#f0f921'
            ],
            ColorScheme.RDYLGN: [
                '#d73027', '#fc8d59', '#fee08b', '#d9ef8b',
                '#91cf60', '#1a9850'
            ],
            ColorScheme.YLORRD: [
                '#ffffcc', '#ffeda0', '#fed976', '#feb24c',
                '#fd8d3c', '#fc4e2a', '#e31a1c', '#b10026'
            ],
            ColorScheme.REDS: [
                '#fff5f0', '#fee0d2', '#fcbba1', '#fc9272',
                '#fb6a4a', '#ef3b2c', '#cb181d', '#99000d'
            ],
            ColorScheme.BLUES: [
                '#f7fbff', '#deebf7', '#c6dbef', '#9ecae1',
                '#6baed6', '#4292c6', '#2171b5', '#08519c'
            ]
        }
    
    def generate_heatmap_data(self, points: List[Dict[str, Any]],
                               value_field: str = 'demand',
                               radius: int = 30,
                               intensity: float = 1.0) -> Dict[str, Any]:
        """
        生成热力图数据
        
        Args:
            points: 数据点列表
            value_field: 值字段名
            radius: 热力半径
            intensity: 强度系数
            
        Returns:
            热力图数据
        """
        if not points:
            return {
                'type': 'heatmap',
                'data': [],
                'radius': radius,
                'intensity': intensity
            }
        
        # 归一化值
        values = [p.get(value_field, 1) for p in points]
        max_value = max(values) if values else 1
        min_value = min(values) if values else 0
        
        # 准备热力图数据
        heatmap_points = []
        for point in points:
            value = point.get(value_field, 1)
            
            # 归一化到 0-1
            if max_value > min_value:
                normalized_value = (value - min_value) / (max_value - min_value)
            else:
                normalized_value = 0.5
            
            heatmap_point = {
                'lat': point.get('latitude', point.get('lat', 0)),
                'lon': point.get('longitude', point.get('lon', 0)),
                'value': value,
                'normalized_value': normalized_value * intensity,
                'weight': normalized_value
            }
            heatmap_points.append(heatmap_point)
        
        return {
            'type': 'heatmap',
            'data': heatmap_points,
            'radius': radius,
            'intensity': intensity,
            'max_value': max_value,
            'min_value': min_value,
            'color_scheme': self.color_scheme.value,
            'colors': self.color_palettes.get(self.color_scheme, [])
        }
    
    def generate_grid_heatmap(self, grid_data: Dict[str, Dict[str, Any]],
                               value_field: str = 'demand',
                               grid_size: int = 500) -> Dict[str, Any]:
        """
        生成网格热力图
        
        Args:
            grid_data: 网格数据
            value_field: 值字段名
            grid_size: 网格大小
            
        Returns:
            网格热力图数据
        """
        if not grid_data:
            return {
                'type': 'grid_heatmap',
                'data': [],
                'grid_size': grid_size
            }
        
        # 提取值并归一化
        values = [data.get(value_field, 0) for data in grid_data.values()]
        max_value = max(values) if values else 1
        min_value = min(values) if values else 0
        
        # 准备网格数据
        grid_features = []
        for grid_id, data in grid_data.items():
            value = data.get(value_field, 0)
            
            # 归一化
            if max_value > min_value:
                normalized_value = (value - min_value) / (max_value - min_value)
            else:
                normalized_value = 0.5
            
            # 获取颜色
            color_index = int(normalized_value * (len(self.color_palettes.get(self.color_scheme, [])) - 1))
            colors = self.color_palettes.get(self.color_scheme, ['#ffffff', '#000000'])
            color = colors[min(color_index, len(colors) - 1)]
            
            # 解析网格 ID 获取坐标
            # 假设 grid_id 格式为 "grid_lat_lon"
            try:
                parts = grid_id.replace('grid_', '').split('_')
                grid_lat = float(parts[0]) if len(parts) >= 1 else 0
                grid_lon = float(parts[1]) if len(parts) >= 2 else 0
            except:
                grid_lat = data.get('center_lat', 0)
                grid_lon = data.get('center_lon', 0)
            
            # 计算网格边界
            lat_step = grid_size / 111000
            lon_step = grid_size / (111000 * abs(math.cos(math.radians(grid_lat))))
            
            grid_feature = {
                'type': 'Feature',
                'properties': {
                    'grid_id': grid_id,
                    'value': value,
                    'normalized_value': normalized_value,
                    'color': color,
                    'opacity': 0.6 + normalized_value * 0.4
                },
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [[
                        [grid_lon - lon_step/2, grid_lat - lat_step/2],
                        [grid_lon + lon_step/2, grid_lat - lat_step/2],
                        [grid_lon + lon_step/2, grid_lat + lat_step/2],
                        [grid_lon - lon_step/2, grid_lat + lat_step/2],
                        [grid_lon - lon_step/2, grid_lat - lat_step/2]
                    ]]
                }
            }
            grid_features.append(grid_feature)
        
        return {
            'type': 'grid_heatmap',
            'data': {
                'type': 'FeatureCollection',
                'features': grid_features
            },
            'grid_size': grid_size,
            'max_value': max_value,
            'min_value': min_value,
            'color_scheme': self.color_scheme.value,
            'colors': self.color_palettes.get(self.color_scheme, [])
        }


class MarkerLayerGenerator:
    """
    标记图层生成器
    """
    
    def __init__(self):
        """
        初始化标记图层生成器
        """
        logger.info("标记图层生成器初始化")
    
    def generate_taxi_markers(self, taxis: List[Dict[str, Any]],
                               show_status: bool = True) -> Dict[str, Any]:
        """
        生成出租车标记
        
        Args:
            taxis: 出租车列表
            show_status: 是否显示状态
            
        Returns:
            标记图层数据
        """
        markers = []
        
        # 状态颜色映射
        status_colors = {
            'available': '#00ff00',
            'occupied': '#ff0000',
            'offline': '#808080',
            'pending': '#ffff00'
        }
        
        # 状态图标
        status_icons = {
            'available': 'taxi-available',
            'occupied': 'taxi-occupied',
            'offline': 'taxi-offline',
            'pending': 'taxi-pending'
        }
        
        for taxi in taxis:
            status = taxi.get('status', 'unknown')
            
            marker = {
                'type': 'Feature',
                'properties': {
                    'id': taxi.get('taxi_id', ''),
                    'type': 'taxi',
                    'status': status,
                    'color': status_colors.get(status, '#808080'),
                    'icon': status_icons.get(status, 'taxi-unknown'),
                    'driver_id': taxi.get('driver_id', ''),
                    'passenger_count': taxi.get('passenger_count', 0),
                    'max_passengers': taxi.get('max_passengers', 4),
                    'speed': taxi.get('speed', 0),
                    'direction': taxi.get('direction', 0),
                    'timestamp': taxi.get('timestamp', datetime.now()).isoformat() if isinstance(taxi.get('timestamp'), datetime) else taxi.get('timestamp')
                },
                'geometry': {
                    'type': 'Point',
                    'coordinates': [
                        taxi.get('longitude', taxi.get('lon', 0)),
                        taxi.get('latitude', taxi.get('lat', 0))
                    ]
                }
            }
            markers.append(marker)
        
        # 统计
        status_counts = {}
        for taxi in taxis:
            status = taxi.get('status', 'unknown')
            status_counts[status] = status_counts.get(status, 0) + 1
        
        return {
            'type': 'marker_layer',
            'layer_type': 'taxis',
            'data': {
                'type': 'FeatureCollection',
                'features': markers
            },
            'statistics': {
                'total_count': len(markers),
                'status_counts': status_counts
            },
            'style': {
                'show_status': show_status,
                'status_colors': status_colors
            }
        }
    
    def generate_hotspot_markers(self, hotspots: List[Dict[str, Any]],
                                  max_radius: int = 100) -> Dict[str, Any]:
        """
        生成热点标记
        
        Args:
            hotspots: 热点列表
            max_radius: 最大半径
            
        Returns:
            标记图层数据
        """
        if not hotspots:
            return {
                'type': 'marker_layer',
                'layer_type': 'hotspots',
                'data': {'type': 'FeatureCollection', 'features': []},
                'statistics': {'total_count': 0}
            }
        
        # 归一化需求值
        demands = [h.get('total_demand', h.get('demand', 1)) for h in hotspots]
        max_demand = max(demands) if demands else 1
        min_demand = min(demands) if demands else 0
        
        markers = []
        
        for hotspot in hotspots:
            demand = hotspot.get('total_demand', hotspot.get('demand', 1))
            
            # 归一化
            if max_demand > min_demand:
                normalized = (demand - min_demand) / (max_demand - min_demand)
            else:
                normalized = 0.5
            
            # 计算半径
            radius = int(20 + normalized * (max_radius - 20))
            
            # 颜色（从黄色到红色）
            colors = ['#ffffb2', '#fecc5c', '#fd8d3c', '#f03b20', '#bd0026']
            color_index = int(normalized * (len(colors) - 1))
            color = colors[min(color_index, len(colors) - 1)]
            
            marker = {
                'type': 'Feature',
                'properties': {
                    'id': hotspot.get('hotspot_id', hotspot.get('grid_id', '')),
                    'type': 'hotspot',
                    'rank': hotspot.get('rank', 0),
                    'demand': demand,
                    'normalized_demand': normalized,
                    'radius': radius,
                    'color': color,
                    'trips': hotspot.get('trips', 0),
                    'grid_id': hotspot.get('grid_id', '')
                },
                'geometry': {
                    'type': 'Point',
                    'coordinates': [
                        hotspot.get('location', {}).get('longitude', hotspot.get('longitude', 0)),
                        hotspot.get('location', {}).get('latitude', hotspot.get('latitude', 0))
                    ]
                }
            }
            markers.append(marker)
        
        return {
            'type': 'marker_layer',
            'layer_type': 'hotspots',
            'data': {
                'type': 'FeatureCollection',
                'features': markers
            },
            'statistics': {
                'total_count': len(markers),
                'max_demand': max_demand,
                'min_demand': min_demand
            },
            'style': {
                'max_radius': max_radius,
                'colors': colors
            }
        }
    
    def generate_gap_areas(self, gap_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        生成运力缺口区域
        
        Args:
            gap_data: 缺口数据列表
            
        Returns:
            图层数据
        """
        if not gap_data:
            return {
                'type': 'polygon_layer',
                'layer_type': 'gap_areas',
                'data': {'type': 'FeatureCollection', 'features': []},
                'statistics': {'total_count': 0}
            }
        
        # 归一化缺口值
        gaps = [g.get('gap_count', g.get('gap', 0)) for g in gap_data]
        max_gap = max(gaps) if gaps else 1
        min_gap = min(gaps) if gaps else 0
        
        features = []
        
        for gap in gap_data:
            gap_count = gap.get('gap_count', gap.get('gap', 0))
            urgency = gap.get('urgency_score', gap.get('urgency', 0.5))
            
            # 归一化
            if max_gap > min_gap:
                normalized = (gap_count - min_gap) / (max_gap - min_gap)
            else:
                normalized = 0.5
            
            # 颜色（根据紧急程度）
            if urgency >= 0.8:
                color = '#d73027'  # 深红色
                fill_opacity = 0.6
            elif urgency >= 0.6:
                color = '#fc8d59'  # 橙色
                fill_opacity = 0.5
            elif urgency >= 0.4:
                color = '#fee08b'  # 黄色
                fill_opacity = 0.4
            else:
                color = '#d9ef8b'  # 绿色
                fill_opacity = 0.3
            
            # 构建多边形
            # 假设数据包含边界坐标或中心坐标和半径
            center_lat = gap.get('center_lat', gap.get('latitude', 0))
            center_lon = gap.get('center_lon', gap.get('longitude', 0))
            
            # 简单的方形区域
            grid_size = gap.get('grid_size', 500)
            lat_step = grid_size / 111000
            lon_step = grid_size / (111000 * abs(math.cos(math.radians(center_lat))))
            
            feature = {
                'type': 'Feature',
                'properties': {
                    'id': gap.get('grid_id', gap.get('id', '')),
                    'type': 'gap_area',
                    'gap_count': gap_count,
                    'urgency_score': urgency,
                    'normalized_gap': normalized,
                    'supply_demand_ratio': gap.get('supply_demand_ratio', 1.0),
                    'color': color,
                    'fill_opacity': fill_opacity,
                    'status': gap.get('status', 'unknown')
                },
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [[
                        [center_lon - lon_step/2, center_lat - lat_step/2],
                        [center_lon + lon_step/2, center_lat - lat_step/2],
                        [center_lon + lon_step/2, center_lat + lat_step/2],
                        [center_lon - lon_step/2, center_lat + lat_step/2],
                        [center_lon - lon_step/2, center_lat - lat_step/2]
                    ]]
                }
            }
            features.append(feature)
        
        return {
            'type': 'polygon_layer',
            'layer_type': 'gap_areas',
            'data': {
                'type': 'FeatureCollection',
                'features': features
            },
            'statistics': {
                'total_count': len(features),
                'total_gap': sum(gaps),
                'max_gap': max_gap,
                'min_gap': min_gap
            }
        }


class FlowMapGenerator:
    """
    流地图生成器
    用于可视化 OD 出行流
    """
    
    def __init__(self):
        """
        初始化流地图生成器
        """
        logger.info("流地图生成器初始化")
    
    def generate_od_flows(self, od_matrix: Dict[str, Any],
                           min_flow: int = 1,
                           max_lines: int = 100) -> Dict[str, Any]:
        """
        生成 OD 流
        
        Args:
            od_matrix: OD 矩阵数据
            min_flow: 最小流量阈值
            max_lines: 最大线条数
            
        Returns:
            流地图数据
        """
        matrix = od_matrix.get('matrix', {})
        if not matrix:
            return {
                'type': 'flow_layer',
                'layer_type': 'od_flows',
                'data': [],
                'statistics': {'total_count': 0}
            }
        
        # 提取所有 OD 对
        od_pairs = []
        for origin, destinations in matrix.items():
            for destination, count in destinations.items():
                if origin != destination and count >= min_flow:
                    od_pairs.append({
                        'origin': origin,
                        'destination': destination,
                        'count': count
                    })
        
        # 按流量排序
        od_pairs.sort(key=lambda x: x['count'], reverse=True)
        od_pairs = od_pairs[:max_lines]
        
        if not od_pairs:
            return {
                'type': 'flow_layer',
                'layer_type': 'od_flows',
                'data': [],
                'statistics': {'total_count': 0}
            }
        
        # 归一化流量
        max_count = max(p['count'] for p in od_pairs)
        min_count = min(p['count'] for p in od_pairs)
        
        # 假设 OD 矩阵包含坐标信息
        # 或者需要从其他地方获取
        # 这里使用简化的坐标生成
        
        flows = []
        colors = ['#3182bd', '#6baed6', '#9ecae1', '#c6dbef', '#e6550d', '#fd8d3c']
        
        for pair in od_pairs:
            count = pair['count']
            
            # 归一化
            if max_count > min_count:
                normalized = (count - min_count) / (max_count - min_count)
            else:
                normalized = 0.5
            
            # 线条宽度
            line_width = 1 + normalized * 9
            
            # 颜色
            color_index = int(normalized * (len(colors) - 1))
            color = colors[min(color_index, len(colors) - 1)]
            
            # 简化的坐标（实际应从网格数据获取）
            # 这里使用随机偏移模拟
            import random
            origin_lat = 39.9 + random.random() * 0.1
            origin_lon = 116.4 + random.random() * 0.1
            dest_lat = 39.9 + random.random() * 0.1
            dest_lon = 116.4 + random.random() * 0.1
            
            flow = {
                'type': 'Feature',
                'properties': {
                    'origin': pair['origin'],
                    'destination': pair['destination'],
                    'flow_count': count,
                    'normalized_flow': normalized,
                    'line_width': line_width,
                    'color': color,
                    'opacity': 0.3 + normalized * 0.5
                },
                'geometry': {
                    'type': 'LineString',
                    'coordinates': [
                        [origin_lon, origin_lat],
                        [(origin_lon + dest_lon) / 2 + random.random() * 0.02 - 0.01,
                         (origin_lat + dest_lat) / 2 + random.random() * 0.02 - 0.01],
                        [dest_lon, dest_lat]
                    ]
                }
            }
            flows.append(flow)
        
        return {
            'type': 'flow_layer',
            'layer_type': 'od_flows',
            'data': {
                'type': 'FeatureCollection',
                'features': flows
            },
            'statistics': {
                'total_count': len(flows),
                'max_flow': max_count,
                'min_flow': min_count,
                'total_flow': sum(p['count'] for p in od_pairs)
            },
            'style': {
                'colors': colors,
                'min_line_width': 1,
                'max_line_width': 10
            }
        }


class MapVisualizer:
    """
    地图可视化器主类
    整合各种地图可视化功能
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化地图可视化器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 默认视图状态
        self.default_view = MapViewState(
            center_lat=self.config.get('center_lat', 39.9042),
            center_lon=self.config.get('center_lon', 116.4074),
            zoom=self.config.get('default_zoom', 12)
        )
        
        # 初始化生成器
        self.heatmap_generator = HeatmapGenerator(
            color_scheme=ColorScheme(self.config.get('color_scheme', 'viridis'))
        )
        self.marker_generator = MarkerLayerGenerator()
        self.flow_generator = FlowMapGenerator()
        
        # 图层管理
        self.layers: Dict[str, MapLayer] = {}
        self.layer_order: List[str] = []
        
        logger.info("地图可视化器初始化完成")
    
    def add_demand_heatmap(self, demand_data: List[Dict[str, Any]],
                            layer_id: str = 'demand_heatmap',
                            name: str = '需求热力图') -> MapLayer:
        """
        添加需求热力图
        
        Args:
            demand_data: 需求数据
            layer_id: 图层 ID
            name: 图层名称
            
        Returns:
            地图图层
        """
        logger.info(f"添加需求热力图: {layer_id}")
        
        heatmap_data = self.heatmap_generator.generate_heatmap_data(
            demand_data,
            value_field='demand',
            radius=self.config.get('heatmap_radius', 30)
        )
        
        layer = MapLayer(
            layer_id=layer_id,
            layer_type=MapLayerType.DEMAND_HEATMAP,
            name=name,
            data=[heatmap_data],
            style={
                'radius': heatmap_data.get('radius', 30),
                'colors': heatmap_data.get('colors', []),
                'color_scheme': heatmap_data.get('color_scheme', 'viridis')
            },
            z_index=10
        )
        
        self.layers[layer_id] = layer
        self.layer_order.append(layer_id)
        
        return layer
    
    def add_supply_density_layer(self, supply_data: List[Dict[str, Any]],
                                  layer_id: str = 'supply_density',
                                  name: str = '运力密度图') -> MapLayer:
        """
        添加运力密度图层
        
        Args:
            supply_data: 运力数据
            layer_id: 图层 ID
            name: 图层名称
            
        Returns:
            地图图层
        """
        logger.info(f"添加运力密度图: {layer_id}")
        
        # 临时切换颜色方案
        original_scheme = self.heatmap_generator.color_scheme
        self.heatmap_generator.color_scheme = ColorScheme.BLUES
        
        heatmap_data = self.heatmap_generator.generate_heatmap_data(
            supply_data,
            value_field='count',
            radius=self.config.get('heatmap_radius', 30)
        )
        
        # 恢复颜色方案
        self.heatmap_generator.color_scheme = original_scheme
        
        layer = MapLayer(
            layer_id=layer_id,
            layer_type=MapLayerType.SUPPLY_DENSITY,
            name=name,
            data=[heatmap_data],
            style={
                'radius': heatmap_data.get('radius', 30),
                'colors': heatmap_data.get('colors', [])
            },
            z_index=9
        )
        
        self.layers[layer_id] = layer
        self.layer_order.append(layer_id)
        
        return layer
    
    def add_taxi_tracks_layer(self, taxis: List[Dict[str, Any]],
                               layer_id: str = 'taxi_tracks',
                               name: str = '出租车实时位置') -> MapLayer:
        """
        添加出租车轨迹图层
        
        Args:
            taxis: 出租车数据
            layer_id: 图层 ID
            name: 图层名称
            
        Returns:
            地图图层
        """
        logger.info(f"添加出租车位置图层: {layer_id}")
        
        marker_data = self.marker_generator.generate_taxi_markers(taxis)
        
        layer = MapLayer(
            layer_id=layer_id,
            layer_type=MapLayerType.TAXI_TRACKS,
            name=name,
            data=[marker_data],
            style=marker_data.get('style', {}),
            z_index=20
        )
        
        self.layers[layer_id] = layer
        self.layer_order.append(layer_id)
        
        return layer
    
    def add_hotspots_layer(self, hotspots: List[Dict[str, Any]],
                            layer_id: str = 'hotspots',
                            name: str = '热点区域') -> MapLayer:
        """
        添加热点区域图层
        
        Args:
            hotspots: 热点数据
            layer_id: 图层 ID
            name: 图层名称
            
        Returns:
            地图图层
        """
        logger.info(f"添加热点区域图层: {layer_id}")
        
        marker_data = self.marker_generator.generate_hotspot_markers(hotspots)
        
        layer = MapLayer(
            layer_id=layer_id,
            layer_type=MapLayerType.HOTSPOTS,
            name=name,
            data=[marker_data],
            style=marker_data.get('style', {}),
            z_index=15
        )
        
        self.layers[layer_id] = layer
        self.layer_order.append(layer_id)
        
        return layer
    
    def add_gap_areas_layer(self, gap_data: List[Dict[str, Any]],
                             layer_id: str = 'gap_areas',
                             name: str = '运力缺口区域') -> MapLayer:
        """
        添加运力缺口区域图层
        
        Args:
            gap_data: 缺口数据
            layer_id: 图层 ID
            name: 图层名称
            
        Returns:
            地图图层
        """
        logger.info(f"添加运力缺口区域图层: {layer_id}")
        
        gap_layer_data = self.marker_generator.generate_gap_areas(gap_data)
        
        layer = MapLayer(
            layer_id=layer_id,
            layer_type=MapLayerType.GAP_AREAS,
            name=name,
            data=[gap_layer_data],
            style={},
            z_index=5
        )
        
        self.layers[layer_id] = layer
        self.layer_order.append(layer_id)
        
        return layer
    
    def add_od_flows_layer(self, od_matrix: Dict[str, Any],
                            layer_id: str = 'od_flows',
                            name: str = 'OD 出行流') -> MapLayer:
        """
        添加 OD 出行流图层
        
        Args:
            od_matrix: OD 矩阵数据
            layer_id: 图层 ID
            name: 图层名称
            
        Returns:
            地图图层
        """
        logger.info(f"添加 OD 出行流图层: {layer_id}")
        
        flow_data = self.flow_generator.generate_od_flows(od_matrix)
        
        layer = MapLayer(
            layer_id=layer_id,
            layer_type=MapLayerType.OD_FLOWS,
            name=name,
            data=[flow_data],
            style=flow_data.get('style', {}),
            z_index=8
        )
        
        self.layers[layer_id] = layer
        self.layer_order.append(layer_id)
        
        return layer
    
    def remove_layer(self, layer_id: str) -> bool:
        """
        移除图层
        
        Args:
            layer_id: 图层 ID
            
        Returns:
            是否成功移除
        """
        if layer_id in self.layers:
            del self.layers[layer_id]
            if layer_id in self.layer_order:
                self.layer_order.remove(layer_id)
            logger.info(f"移除图层: {layer_id}")
            return True
        return False
    
    def toggle_layer_visibility(self, layer_id: str) -> Optional[bool]:
        """
        切换图层可见性
        
        Args:
            layer_id: 图层 ID
            
        Returns:
            新的可见性状态
        """
        if layer_id in self.layers:
            self.layers[layer_id].visible = not self.layers[layer_id].visible
            logger.info(f"切换图层可见性: {layer_id} -> {self.layers[layer_id].visible}")
            return self.layers[layer_id].visible
        return None
    
    def generate_map_config(self) -> Dict[str, Any]:
        """
        生成地图配置
        
        Returns:
            地图配置字典
        """
        config = {
            'map_provider': self.config.get('map_provider', 'openstreetmap'),
            'view_state': self.default_view.to_dict(),
            'layers': [],
            'generated_at': datetime.now().isoformat()
        }
        
        # 按顺序添加图层
        for layer_id in self.layer_order:
            if layer_id in self.layers:
                layer = self.layers[layer_id]
                config['layers'].append({
                    'id': layer.layer_id,
                    'type': layer.layer_type.value,
                    'name': layer.name,
                    'visible': layer.visible,
                    'opacity': layer.opacity,
                    'z_index': layer.z_index,
                    'style': layer.style,
                    'data_count': len(layer.data)
                })
        
        return config
    
    def export_to_geojson(self, layer_id: str = None) -> Dict[str, Any]:
        """
        导出为 GeoJSON
        
        Args:
            layer_id: 图层 ID（None 表示所有图层）
            
        Returns:
            GeoJSON 数据
        """
        if layer_id:
            if layer_id not in self.layers:
                return {'type': 'FeatureCollection', 'features': []}
            
            layer = self.layers[layer_id]
            features = []
            for data_item in layer.data:
                if 'data' in data_item and 'features' in data_item['data']:
                    features.extend(data_item['data']['features'])
            
            return {
                'type': 'FeatureCollection',
                'features': features,
                'layer_info': layer.to_dict()
            }
        else:
            # 合并所有图层
            all_features = []
            for layer_id in self.layer_order:
                if layer_id in self.layers and self.layers[layer_id].visible:
                    layer = self.layers[layer_id]
                    for data_item in layer.data:
                        if 'data' in data_item and 'features' in data_item['data']:
                            all_features.extend(data_item['data']['features'])
            
            return {
                'type': 'FeatureCollection',
                'features': all_features,
                'layer_count': len(self.layers),
                'generated_at': datetime.now().isoformat()
            }


def create_map_visualizer(config: Dict[str, Any] = None) -> MapVisualizer:
    """
    工厂函数：创建地图可视化器
    
    Args:
        config: 配置字典
        
    Returns:
        地图可视化器实例
    """
    return MapVisualizer(config)
