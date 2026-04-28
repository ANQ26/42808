"""
时空聚类算法
用于挖掘出租车需求的时空分布模式
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging
from collections import defaultdict

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class Cluster:
    """
    聚类结果类
    """
    cluster_id: str
    center_lat: float
    center_lon: float
    radius: float
    point_count: int
    time_window_start: datetime
    time_window_end: datetime
    density: float
    demand_intensity: float
    points: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'cluster_id': self.cluster_id,
            'center': (self.center_lat, self.center_lon),
            'radius': self.radius,
            'point_count': self.point_count,
            'time_window': {
                'start': self.time_window_start.isoformat(),
                'end': self.time_window_end.isoformat()
            },
            'density': self.density,
            'demand_intensity': self.demand_intensity,
            'metadata': self.metadata
        }


class DBSCANClusterer:
    """
    DBSCAN 时空聚类算法
    用于发现高密度的出租车需求区域
    """
    
    def __init__(self, eps: float = 0.001, min_samples: int = 10, 
                 time_eps: float = 300.0, grid_size: int = 500):
        """
        初始化 DBSCAN 聚类器
        
        Args:
            eps: 空间距离阈值（经纬度单位）
            min_samples: 核心点所需的最小样本数
            time_eps: 时间距离阈值（秒）
            grid_size: 网格大小（米）
        """
        self.eps = eps
        self.min_samples = min_samples
        self.time_eps = time_eps
        self.grid_size = grid_size
        logger.info(f"DBSCAN 聚类器初始化: eps={eps}, min_samples={min_samples}, time_eps={time_eps}s")
    
    def cluster(self, points: List[Dict[str, Any]]) -> List[Cluster]:
        """
        执行时空聚类
        
        Args:
            points: 数据点列表，每个点应包含 latitude, longitude, timestamp, demand 等字段
            
        Returns:
            聚类结果列表
        """
        if not points:
            logger.warning("没有数据点进行聚类")
            return []
        
        logger.info(f"开始对 {len(points)} 个点进行聚类")
        
        # 转换为 numpy 数组
        coordinates = np.array([[p['latitude'], p['longitude']] for p in points])
        timestamps = np.array([p['timestamp'].timestamp() for p in points])
        
        # 初始化标签 (-1 表示噪声)
        labels = np.full(len(points), -1)
        cluster_id = 0
        visited = np.zeros(len(points), dtype=bool)
        
        # 遍历所有点
        for i in range(len(points)):
            if visited[i]:
                continue
            
            visited[i] = True
            
            # 查找邻域内的点
            neighbors = self._find_neighbors(i, coordinates, timestamps)
            
            if len(neighbors) < self.min_samples:
                labels[i] = -1  # 标记为噪声
            else:
                # 扩展聚类
                self._expand_cluster(i, neighbors, cluster_id, labels, visited, coordinates, timestamps)
                cluster_id += 1
        
        # 生成聚类结果
        clusters = self._generate_clusters(points, labels, cluster_id)
        
        logger.info(f"聚类完成，发现 {len(clusters)} 个聚类")
        return clusters
    
    def _find_neighbors(self, point_idx: int, coordinates: np.ndarray, 
                        timestamps: np.ndarray) -> List[int]:
        """
        查找邻域内的点
        
        Args:
            point_idx: 中心点索引
            coordinates: 坐标数组
            timestamps: 时间戳数组
            
        Returns:
            邻域点索引列表
        """
        # 计算空间距离
        spatial_distances = np.sqrt(
            np.sum((coordinates - coordinates[point_idx]) ** 2, axis=1)
        )
        
        # 计算时间距离
        time_distances = np.abs(timestamps - timestamps[point_idx])
        
        # 找出同时满足空间和时间阈值的点
        neighbors = np.where(
            (spatial_distances <= self.eps) & 
            (time_distances <= self.time_eps)
        )[0].tolist()
        
        return neighbors
    
    def _expand_cluster(self, point_idx: int, neighbors: List[int], cluster_id: int,
                        labels: np.ndarray, visited: np.ndarray, coordinates: np.ndarray,
                        timestamps: np.ndarray) -> None:
        """
        扩展聚类
        
        Args:
            point_idx: 起始点索引
            neighbors: 初始邻域点
            cluster_id: 聚类 ID
            labels: 标签数组
            visited: 访问标记数组
            coordinates: 坐标数组
            timestamps: 时间戳数组
        """
        # 标记当前点
        labels[point_idx] = cluster_id
        
        # 使用队列处理邻域点
        queue = neighbors.copy()
        
        while queue:
            current_idx = queue.pop(0)
            
            if not visited[current_idx]:
                visited[current_idx] = True
                
                # 查找当前点的邻域
                current_neighbors = self._find_neighbors(current_idx, coordinates, timestamps)
                
                if len(current_neighbors) >= self.min_samples:
                    # 扩展队列
                    for neighbor_idx in current_neighbors:
                        if not visited[neighbor_idx] and labels[neighbor_idx] == -1:
                            queue.append(neighbor_idx)
            
            # 标记为当前聚类
            if labels[current_idx] == -1:
                labels[current_idx] = cluster_id
    
    def _generate_clusters(self, points: List[Dict[str, Any]], 
                           labels: np.ndarray, cluster_count: int) -> List[Cluster]:
        """
        生成聚类结果对象
        
        Args:
            points: 原始数据点
            labels: 聚类标签
            cluster_count: 聚类数量
            
        Returns:
            聚类对象列表
        """
        clusters = []
        
        for cluster_id in range(cluster_count):
            # 获取当前聚类的点
            cluster_indices = np.where(labels == cluster_id)[0]
            cluster_points = [points[i] for i in cluster_indices]
            
            if not cluster_points:
                continue
            
            # 计算聚类中心
            lats = [p['latitude'] for p in cluster_points]
            lons = [p['longitude'] for p in cluster_points]
            center_lat = np.mean(lats)
            center_lon = np.mean(lons)
            
            # 计算半径（到中心的最大距离）
            distances = np.sqrt(
                (np.array(lats) - center_lat) ** 2 + 
                (np.array(lons) - center_lon) ** 2
            )
            radius = float(np.max(distances))
            
            # 计算时间窗口
            times = [p['timestamp'] for p in cluster_points]
            time_window_start = min(times)
            time_window_end = max(times)
            
            # 计算密度
            area = np.pi * (radius * 111000) ** 2  # 转换为平方米
            density = len(cluster_points) / area if area > 0 else 0
            
            # 计算需求强度
            demands = [p.get('demand', 1) for p in cluster_points]
            demand_intensity = float(np.sum(demands))
            
            # 创建聚类对象
            cluster = Cluster(
                cluster_id=f"cluster_{cluster_id}",
                center_lat=center_lat,
                center_lon=center_lon,
                radius=radius,
                point_count=len(cluster_points),
                time_window_start=time_window_start,
                time_window_end=time_window_end,
                density=density,
                demand_intensity=demand_intensity,
                points=cluster_points,
                metadata={
                    'algorithm': 'DBSCAN',
                    'eps': self.eps,
                    'min_samples': self.min_samples,
                    'time_eps': self.time_eps
                }
            )
            
            clusters.append(cluster)
        
        # 按需求强度排序
        clusters.sort(key=lambda x: x.demand_intensity, reverse=True)
        
        return clusters


class GridBasedClusterer:
    """
    基于网格的时空聚类算法
    适用于大规模数据的快速聚类
    """
    
    def __init__(self, grid_size: int = 500, time_window: int = 300,
                 min_density: float = 0.0001):
        """
        初始化基于网格的聚类器
        
        Args:
            grid_size: 网格大小（米）
            time_window: 时间窗口（秒）
            min_density: 最小密度阈值
        """
        self.grid_size = grid_size
        self.time_window = time_window
        self.min_density = min_density
        logger.info(f"基于网格的聚类器初始化: grid_size={grid_size}m, time_window={time_window}s")
    
    def cluster(self, points: List[Dict[str, Any]]) -> List[Cluster]:
        """
        执行基于网格的聚类
        
        Args:
            points: 数据点列表
            
        Returns:
            聚类结果列表
        """
        if not points:
            logger.warning("没有数据点进行聚类")
            return []
        
        logger.info(f"开始对 {len(points)} 个点进行网格聚类")
        
        # 1. 将点分配到网格
        grid_cells = self._assign_to_grids(points)
        
        # 2. 计算每个网格的密度
        dense_cells = self._find_dense_cells(grid_cells)
        
        # 3. 合并相邻的高密度网格
        clusters = self._merge_adjacent_cells(dense_cells, grid_cells, points)
        
        logger.info(f"网格聚类完成，发现 {len(clusters)} 个聚类")
        return clusters
    
    def _assign_to_grids(self, points: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        将点分配到网格
        
        Args:
            points: 数据点列表
            
        Returns:
            网格到点的映射
        """
        grid_cells = defaultdict(list)
        
        for point in points:
            # 计算网格 ID
            grid_id = self._calculate_grid_id(point['latitude'], point['longitude'])
            
            # 计算时间槽
            time_slot = self._calculate_time_slot(point['timestamp'])
            
            # 时空网格 ID
            spatio_temporal_id = f"{grid_id}_{time_slot}"
            
            grid_cells[spatio_temporal_id].append(point)
        
        return dict(grid_cells)
    
    def _calculate_grid_id(self, latitude: float, longitude: float) -> str:
        """
        计算网格 ID
        
        Args:
            latitude: 纬度
            longitude: 经度
            
        Returns:
            网格 ID
        """
        # 纬度每度约 111km
        lat_step = self.grid_size / 111000
        # 经度每度距离随纬度变化
        lon_step = self.grid_size / (111000 * np.cos(np.radians(latitude)))
        
        grid_lat = int(latitude / lat_step)
        grid_lon = int(longitude / lon_step)
        
        return f"{grid_lat}_{grid_lon}"
    
    def _calculate_time_slot(self, timestamp: datetime) -> int:
        """
        计算时间槽
        
        Args:
            timestamp: 时间戳
            
        Returns:
            时间槽索引
        """
        # 从午夜开始的秒数
        seconds_since_midnight = timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second
        # 计算时间槽
        return seconds_since_midnight // self.time_window
    
    def _find_dense_cells(self, grid_cells: Dict[str, List[Dict[str, Any]]]) -> List[str]:
        """
        找出高密度网格
        
        Args:
            grid_cells: 网格数据
            
        Returns:
            高密度网格 ID 列表
        """
        dense_cells = []
        
        for cell_id, cell_points in grid_cells.items():
            # 计算密度（点数量/网格面积）
            cell_area = (self.grid_size / 1000) ** 2  # 平方公里
            density = len(cell_points) / cell_area
            
            if density >= self.min_density:
                dense_cells.append(cell_id)
        
        return dense_cells
    
    def _merge_adjacent_cells(self, dense_cells: List[str], 
                               grid_cells: Dict[str, List[Dict[str, Any]]],
                               original_points: List[Dict[str, Any]]) -> List[Cluster]:
        """
        合并相邻的高密度网格
        
        Args:
            dense_cells: 高密度网格列表
            grid_cells: 网格数据
            original_points: 原始数据点
            
        Returns:
            聚类结果列表
        """
        if not dense_cells:
            return []
        
        # 构建邻接图
        visited = set()
        clusters = []
        cluster_id = 0
        
        for cell_id in dense_cells:
            if cell_id in visited:
                continue
            
            # BFS 查找所有相邻的高密度网格
            queue = [cell_id]
            visited.add(cell_id)
            component_cells = []
            
            while queue:
                current = queue.pop(0)
                component_cells.append(current)
                
                # 查找相邻网格
                neighbors = self._find_adjacent_cells(current, dense_cells)
                for neighbor in neighbors:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            
            # 合并这些网格的点
            cluster_points = []
            for comp_cell in component_cells:
                cluster_points.extend(grid_cells.get(comp_cell, []))
            
            if cluster_points:
                # 创建聚类对象
                cluster = self._create_cluster_from_points(
                    cluster_points, cluster_id, component_cells
                )
                clusters.append(cluster)
                cluster_id += 1
        
        # 按需求强度排序
        clusters.sort(key=lambda x: x.demand_intensity, reverse=True)
        
        return clusters
    
    def _find_adjacent_cells(self, cell_id: str, dense_cells: List[str]) -> List[str]:
        """
        查找相邻的网格
        
        Args:
            cell_id: 网格 ID
            dense_cells: 高密度网格列表
            
        Returns:
            相邻网格列表
        """
        # 解析网格 ID
        parts = cell_id.split('_')
        if len(parts) < 3:
            return []
        
        grid_lat = int(parts[0])
        grid_lon = int(parts[1])
        time_slot = int(parts[2])
        
        # 8 个空间方向 + 时间相邻
        neighbors = []
        for dl in [-1, 0, 1]:
            for dlo in [-1, 0, 1]:
                for dt in [-1, 0, 1]:
                    if dl == 0 and dlo == 0 and dt == 0:
                        continue  # 跳过自身
                    
                    neighbor_id = f"{grid_lat + dl}_{grid_lon + dlo}_{time_slot + dt}"
                    if neighbor_id in dense_cells:
                        neighbors.append(neighbor_id)
        
        return neighbors
    
    def _create_cluster_from_points(self, points: List[Dict[str, Any]], 
                                     cluster_id: int, cells: List[str]) -> Cluster:
        """
        从点列表创建聚类对象
        
        Args:
            points: 点列表
            cluster_id: 聚类 ID
            cells: 包含的网格
            
        Returns:
            聚类对象
        """
        # 计算聚类中心
        lats = [p['latitude'] for p in points]
        lons = [p['longitude'] for p in points]
        center_lat = float(np.mean(lats))
        center_lon = float(np.mean(lons))
        
        # 计算半径
        distances = np.sqrt(
            (np.array(lats) - center_lat) ** 2 + 
            (np.array(lons) - center_lon) ** 2
        )
        radius = float(np.max(distances))
        
        # 计算时间窗口
        times = [p['timestamp'] for p in points]
        time_window_start = min(times)
        time_window_end = max(times)
        
        # 计算密度
        area = np.pi * (radius * 111000) ** 2  # 平方米
        density = len(points) / area if area > 0 else 0
        
        # 计算需求强度
        demands = [p.get('demand', 1) for p in points]
        demand_intensity = float(np.sum(demands))
        
        return Cluster(
            cluster_id=f"grid_cluster_{cluster_id}",
            center_lat=center_lat,
            center_lon=center_lon,
            radius=radius,
            point_count=len(points),
            time_window_start=time_window_start,
            time_window_end=time_window_end,
            density=density,
            demand_intensity=demand_intensity,
            points=points,
            metadata={
                'algorithm': 'GridBased',
                'grid_size': self.grid_size,
                'time_window': self.time_window,
                'cells': cells
            }
        )


class HotspotDetector:
    """
    热点检测器
    用于识别出租车需求热点区域
    """
    
    def __init__(self, clustering_algorithm: str = 'DBSCAN', **kwargs):
        """
        初始化热点检测器
        
        Args:
            clustering_algorithm: 聚类算法名称 ('DBSCAN' 或 'GridBased')
            **kwargs: 算法参数
        """
        self.algorithm_name = clustering_algorithm
        
        if clustering_algorithm == 'DBSCAN':
            self.clusterer = DBSCANClusterer(**kwargs)
        elif clustering_algorithm == 'GridBased':
            self.clusterer = GridBasedClusterer(**kwargs)
        else:
            raise ValueError(f"不支持的聚类算法: {clustering_algorithm}")
        
        logger.info(f"热点检测器初始化，使用算法: {clustering_algorithm}")
    
    def detect_hotspots(self, points: List[Dict[str, Any]], 
                        top_k: int = 10) -> List[Dict[str, Any]]:
        """
        检测热点区域
        
        Args:
            points: 数据点列表
            top_k: 返回前 K 个热点
            
        Returns:
            热点列表
        """
        logger.info(f"开始检测热点区域，数据点数量: {len(points)}")
        
        # 执行聚类
        clusters = self.clusterer.cluster(points)
        
        if not clusters:
            logger.warning("未检测到热点区域")
            return []
        
        # 转换为热点格式
        hotspots = []
        for cluster in clusters[:top_k]:
            hotspot = {
                'hotspot_id': cluster.cluster_id,
                'center': {
                    'latitude': cluster.center_lat,
                    'longitude': cluster.center_lon
                },
                'radius_meters': cluster.radius * 111000,  # 转换为米
                'point_count': cluster.point_count,
                'time_window': {
                    'start': cluster.time_window_start.isoformat(),
                    'end': cluster.time_window_end.isoformat()
                },
                'density': cluster.density,
                'demand_intensity': cluster.demand_intensity,
                'metadata': cluster.metadata
            }
            hotspots.append(hotspot)
        
        logger.info(f"检测到 {len(hotspots)} 个热点区域")
        return hotspots
    
    def analyze_hotspot_evolution(self, time_series_points: Dict[datetime, List[Dict[str, Any]]],
                                   top_k: int = 5) -> Dict[str, Any]:
        """
        分析热点区域的演化
        
        Args:
            time_series_points: 按时间分组的数据点
            top_k: 每个时间片的热点数量
            
        Returns:
            热点演化分析结果
        """
        logger.info(f"开始分析热点演化，时间片数量: {len(time_series_points)}")
        
        # 按时间排序
        sorted_times = sorted(time_series_points.keys())
        
        # 检测每个时间片的热点
        time_slice_hotspots = {}
        for time_point in sorted_times:
            points = time_series_points[time_point]
            hotspots = self.detect_hotspots(points, top_k)
            time_slice_hotspots[time_point] = hotspots
        
        # 分析热点演化
        evolution_analysis = {
            'time_slices': [t.isoformat() for t in sorted_times],
            'hotspot_sequences': [],
            'emerging_hotspots': [],
            'fading_hotspots': [],
            'stable_hotspots': []
        }
        
        # 构建热点序列
        for i, time_point in enumerate(sorted_times):
            hotspots = time_slice_hotspots[time_point]
            for hotspot in hotspots:
                evolution_analysis['hotspot_sequences'].append({
                    'time_index': i,
                    'time': time_point.isoformat(),
                    'hotspot': hotspot
                })
        
        # 简单的稳定性分析
        if len(sorted_times) >= 2:
            first_hotspots = time_slice_hotspots[sorted_times[0]]
            last_hotspots = time_slice_hotspots[sorted_times[-1]]
            
            # 计算相似度
            first_centers = [(h['center']['latitude'], h['center']['longitude']) for h in first_hotspots]
            last_centers = [(h['center']['latitude'], h['center']['longitude']) for h in last_hotspots]
            
            for i, first_center in enumerate(first_centers):
                is_stable = False
                for last_center in last_centers:
                    distance = np.sqrt(
                        (first_center[0] - last_center[0]) ** 2 +
                        (first_center[1] - last_center[1]) ** 2
                    )
                    if distance < 0.002:  # 约 200 米
                        is_stable = True
                        break
                
                if is_stable:
                    evolution_analysis['stable_hotspots'].append(first_hotspots[i])
        
        logger.info(f"热点演化分析完成")
        return evolution_analysis


def create_clusterer(algorithm: str = 'DBSCAN', **kwargs) -> Any:
    """
    工厂函数：创建聚类器
    
    Args:
        algorithm: 算法名称
        **kwargs: 算法参数
        
    Returns:
        聚类器实例
    """
    if algorithm == 'DBSCAN':
        return DBSCANClusterer(**kwargs)
    elif algorithm == 'GridBased':
        return GridBasedClusterer(**kwargs)
    elif algorithm == 'Hotspot':
        return HotspotDetector(**kwargs)
    else:
        raise ValueError(f"不支持的算法: {algorithm}")
