# 出租车需求预测系统

基于 Hadoop 大数据架构的出租车需求预测系统，实现海量多源异构数据的分布式存储与智能分析。

## 系统概述

本系统以 Hadoop 大数据架构为底层支撑，依托 HDFS 设计了完整的出租车需求预测体系，实现：

- **海量数据存储**：GPS 轨迹、运营订单、时空环境、气象舆情等多源异构数据的分布式可靠存储
- **核心算法能力**：时空需求挖掘、多尺度客流预测、区域供需匹配、运力缺口研判、出行规律分析
- **多维度预测**：不同时段、城市网格及重点片区的短期实时需求与中长期趋势预测
- **影响因子分析**：结合天气变化、节假日及突发活动等影响因子量化出行波动
- **运营支撑**：车辆智能导流、排班优化与运力合理调配
- **可视化展示**：多维度数据查询与自动化报表输出

## 系统架构

### 整体架构

系统采用分层架构设计，从下到上分为四层：

```
┌─────────────────────────────────────────────────────────────┐
│                      应用层 (Application Layer)                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │ 地图可视化   │  │ 图表可视化   │  │ 报表系统/监控仪表盘  │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
├─────────────────────────────────────────────────────────────┤
│                      服务层 (Service Layer)                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │ 需求预测 API │  │ 供需匹配 API │  │ 数据查询/报表 API   │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
├─────────────────────────────────────────────────────────────┤
│                      计算层 (Computing Layer)                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │ 时空需求挖掘 │  │ 客流预测模型 │  │ 供需匹配/运力分析   │ │
│  │ DBSCAN聚类  │  │ LSTM/ARIMA  │  │ 匈牙利算法/贪心匹配  │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              出行规律分析 (Pattern Analysis)          │    │
│  │      时间模式分析 | 空间模式分析 | 模式比较检测        │    │
│  └─────────────────────────────────────────────────────┘    │
├─────────────────────────────────────────────────────────────┤
│                      数据层 (Data Layer)                     │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              HDFS 分布式存储系统                       │    │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ │    │
│  │  │原始数据  │ │处理数据  │ │特征数据  │ │模型数据  │ │    │
│  │  └─────────┘ └─────────┘ └─────────┘ └─────────┘ │    │
│  └─────────────────────────────────────────────────────┘    │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌──────┐│
│  │GPS轨迹  │ │订单数据  │ │环境数据  │ │气象数据  │ │舆情  ││
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘ └──────┘│
├─────────────────────────────────────────────────────────────┤
│                    基础设施层 (Infrastructure)                │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────────┐ │
│  │  HDFS   │ │  YARN   │ │MapReduce│ │  Spark/MLlib    │ │
│  └─────────┘ └─────────┘ └─────────┘ └─────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### 技术栈

| 层级 | 技术组件 | 用途 |
|------|----------|------|
| 基础设施 | Hadoop HDFS | 分布式文件存储 |
| 基础设施 | Hadoop YARN | 资源管理与调度 |
| 基础设施 | Hadoop MapReduce | 批处理计算 |
| 基础设施 | Spark | 内存计算与机器学习 |
| 数据存储 | Parquet/ORC | 列式存储格式 |
| 数据存储 | Avro/JSON/CSV | 数据序列化格式 |
| 算法模型 | 自研算法库 | 聚类、预测、匹配等核心算法 |
| 服务层 | RESTful API | 接口服务 |
| 可视化 | OpenStreetMap/Leaflet | 地图可视化 |
| 可视化 | Chart.js/ECharts | 图表可视化 |

## 项目结构

```
42808/
├── config/                          # 配置文件目录
│   └── hadoop_config.yaml          # Hadoop 集群配置
├── src/                             # 源代码目录
│   ├── algorithms/                  # 算法模块
│   │   ├── demand_prediction/       # 需求预测算法
│   │   │   └── demand_predictor.py  # 多尺度需求预测器
│   │   ├── pattern_analysis/        # 出行规律分析
│   │   │   └── travel_pattern_analyzer.py
│   │   ├── spatial_mining/          # 时空挖掘算法
│   │   │   └── spatial_clustering.py # DBSCAN/网格聚类
│   │   └── supply_demand_matching/  # 供需匹配算法
│   │       └── matching_engine.py   # 匹配引擎
│   ├── data_storage/                # 数据存储模块
│   │   ├── data_models.py           # 数据模型定义
│   │   └── hdfs_manager.py          # HDFS 管理器
│   ├── services/                    # 服务层
│   │   └── api_service.py           # API 服务
│   └── visualization/               # 可视化模块
│       ├── chart_visualizer.py      # 图表可视化
│       └── map_visualizer.py        # 地图可视化
├── docs/                            # 文档目录
├── tests/                           # 测试目录
├── LICENSE
└── README.md
```

## 数据层设计

### HDFS 存储架构

系统采用分层数据存储策略，在 HDFS 上组织如下目录结构：

```
/user/taxi_prediction/
├── raw/                             # 原始数据层
│   ├── gps_trajectory/             # GPS 轨迹数据
│   ├── order_data/                  # 订单数据
│   ├── environment_data/            # 时空环境数据
│   ├── weather_data/                # 气象数据
│   └── public_opinion/              # 舆情数据
├── processed/                       # 处理后数据层
│   ├── gps_trajectory/
│   ├── order_data/
│   ├── environment_data/
│   ├── weather_data/
│   ├── public_opinion/
│   ├── feature_data/                # 特征工程数据
│   └── prediction_results/          # 预测结果
└── models/                          # 模型存储层
    ├── demand_prediction/           # 需求预测模型
    ├── supply_demand_matching/      # 供需匹配模型
    └── pattern_analysis/            # 模式分析模型
```

### 数据模型定义

系统定义了 8 个核心数据模型：

| 模型类 | 用途 | 关键字段 |
|--------|------|----------|
| `GPSTrajectory` | GPS 轨迹数据 | taxi_id, timestamp, latitude, longitude, speed, direction, status |
| `OrderData` | 运营订单数据 | order_id, taxi_id, pickup_location, dropoff_location, fare_amount, status |
| `EnvironmentData` | 时空环境数据 | grid_id, population_density, poi_count, road_density, area_type |
| `WeatherData` | 气象数据 | temperature, humidity, weather_condition, precipitation, wind_speed |
| `PublicOpinionData` | 舆情数据 | source, content, sentiment, keywords, engagement |
| `DemandPrediction` | 需求预测结果 | predicted_demand, confidence_interval, model_type, trend_component |
| `SupplyDemandMatch` | 供需匹配结果 | supply_count, demand_count, gap_count, status, urgency_score |
| `TravelPattern` | 出行规律 | peak_hours, hotspots, corridors, anomaly_score |

### HDFS 管理器

`HDFSManager` 类提供完整的 HDFS 操作能力：

- **多格式支持**：CSV、JSON、Parquet、Avro
- **数据压缩**：Snappy、Gzip 压缩算法
- **时间范围过滤**：按时间窗口读取数据
- **文件管理**：创建、删除、复制、状态查询
- **模拟客户端**：开发测试环境无需真实 HDFS 集群

## 计算层设计

### 时空需求挖掘

**算法模块**：`src/algorithms/spatial_mining/spatial_clustering.py`

提供两种聚类算法：

#### 1. DBSCAN 时空聚类
- **特点**：基于密度的聚类，能发现任意形状的聚类
- **参数**：
  - `eps`：空间距离阈值（经纬度单位）
  - `min_samples`：核心点最小样本数
  - `time_eps`：时间距离阈值（秒）

#### 2. 基于网格的聚类
- **特点**：高效处理大规模数据，适合实时场景
- **参数**：
  - `grid_size`：网格大小（米）
  - `time_window`：时间窗口（秒）
  - `min_density`：最小密度阈值

#### 3. 热点检测器
- 检测热点区域
- 分析热点演化趋势
- 识别新兴热点和衰退热点

### 多尺度需求预测

**算法模块**：`src/algorithms/demand_prediction/demand_predictor.py`

提供多层次预测能力：

#### 预测模型

| 模型 | 适用场景 | 时间范围 |
|------|----------|----------|
| `MovingAveragePredictor` | 短期实时预测 | 15-60 分钟 |
| `ARIMAPredictor` | 中长期趋势预测 | 24 小时-7 天 |
| `HybridPredictor` | 混合预测（加权组合） | 全范围 |
| `MultiScalePredictor` | 多尺度预测器 | 全范围 |

#### 预测层次

1. **短期预测**（15-60 分钟）
   - 基于移动平均和指数平滑
   - 实时响应突发变化
   - 置信区间估计

2. **中期预测**（24 小时）
   - 基于 ARIMA 时间序列模型
   - 考虑日内模式
   - 天气/节假日因子

3. **长期预测**（7 天）
   - 基于季节性 ARIMA
   - 周模式分析
   - 趋势预测

### 供需匹配引擎

**算法模块**：`src/algorithms/supply_demand_matching/matching_engine.py`

#### 匹配算法

| 算法 | 特点 | 适用场景 |
|------|------|----------|
| `GreedyMatchingAlgorithm` | 简单高效，为每个请求找最近车辆 | 实时匹配 |
| `HungarianMatchingAlgorithm` | 全局最优，最小化总距离 | 批量匹配 |
| `RideSharingMatcher` | 支持拼车，最大化资源利用率 | 拼车场景 |

#### 供需分析能力

- **实时状态监控**：可用车辆数、待处理请求数
- **供需比计算**：供给/需求比率
- **运力缺口研判**：缺口数量、紧急程度分级
- **预测预警**：未来供需状态预测

### 出行规律分析

**算法模块**：`src/algorithms/pattern_analysis/travel_pattern_analyzer.py`

#### 时间模式分析

- **日模式**：24 小时需求分布、高峰时段识别
- **周模式**：工作日/周末差异分析
- **异常检测**：与历史模式比较，识别异常事件

#### 空间模式分析

- **热点识别**：高密度需求区域
- **走廊发现**：主要出行路线
- **OD 矩阵**：起讫点流量分析
- **可达性评估**：区域连通性分析

#### 模式比较

- 不同时间段模式比较
- 不同区域模式比较
- 模式变化检测

## 服务层设计

### API 服务架构

**模块位置**：`src/services/api_service.py`

#### 服务组件

| 服务类 | 功能 | 主要接口 |
|--------|------|----------|
| `DemandPredictionAPI` | 需求预测 | `predict_demand()`, `predict_multi_horizon()` |
| `SupplyDemandAPI` | 供需匹配 | `match_taxis_and_requests()`, `analyze_supply_demand()` |
| `DataQueryAPI` | 数据查询 | `query_historical_data()`, `get_file_status()`, `list_files()` |
| `ReportAPI` | 报表服务 | `generate_daily_report()`, `generate_weekly_report()`, `export_report()` |

#### API 响应格式

所有 API 返回统一的响应格式：

```json
{
  "success": true,
  "data": {
    // 具体数据内容
  },
  "message": "操作成功",
  "timestamp": "2024-01-01T12:00:00",
  "request_id": "req_abc123def456"
}
```

## 可视化层设计

### 地图可视化

**模块位置**：`src/visualization/map_visualizer.py`

#### 支持的图层类型

| 图层类型 | 说明 | 用途 |
|----------|------|------|
| `DEMAND_HEATMAP` | 需求热力图 | 展示需求强度分布 |
| `SUPPLY_DENSITY` | 运力密度图 | 展示出租车分布密度 |
| `TAXI_TRACKS` | 出租车实时位置 | 实时监控车辆位置 |
| `HOTSPOTS` | 热点区域 | 高亮需求热点 |
| `GAP_AREAS` | 运力缺口区域 | 标识运力不足区域 |
| `OD_FLOWS` | OD 出行流 | 展示起讫点流量 |

#### 地图配置

```python
{
  'map_provider': 'openstreetmap',
  'view_state': {
    'center': [116.4074, 39.9042],  # 北京
    'zoom': 12,
    'bearing': 0,
    'pitch': 0
  },
  'layers': [...]
}
```

### 图表可视化

**模块位置**：`src/visualization/chart_visualizer.py`

#### 支持的图表类型

| 图表类型 | 类名 | 用途 |
|----------|------|------|
| 折线图/面积图 | `LINE`, `AREA` | 时间序列趋势分析 |
| 柱状图 | `BAR`, `HORIZONTAL_BAR` | 分类数据对比 |
| 饼图/环形图 | `PIE`, `DONUT` | 占比分析 |
| 散点图 | `SCATTER` | 相关性分析 |
| 直方图 | `HISTOGRAM` | 数据分布分析 |
| 箱线图 | `BOXPLOT` | 分布统计 |
| 热力图 | `HEATMAP` | 二维数据可视化 |
| 仪表盘 | `GAUGE` | KPI 指标展示 |
| KPI 卡片 | - | 关键指标概览 |

#### 图表生成器

| 生成器 | 功能 |
|--------|------|
| `TimeSeriesChartGenerator` | 时间序列图表 |
| `DistributionChartGenerator` | 分布图（直方图、箱线图） |
| `ComparisonChartGenerator` | 对比图（柱状图、饼图） |
| `KPIChartGenerator` | KPI 仪表板和卡片 |

## 配置说明

### Hadoop 集群配置

配置文件位置：`config/hadoop_config.yaml`

#### 核心配置项

```yaml
# HDFS 配置
hadoop:
  hdfs:
    namenode:
      host: "localhost"
      port: 9000
    replication_factor: 3
    block_size: 134217728  # 128MB

# YARN 配置
  yarn:
    resourcemanager:
      host: "localhost"
    scheduler:
      minimum_allocation_mb: 1024
      maximum_allocation_mb: 8192

# Spark 配置
performance:
  spark:
    master: "yarn"
    deploy_mode: "cluster"
    driver_memory: "4g"
    executor_memory: "8g"
    executor_cores: 4
    num_executors: 10
```

#### 数据存储路径

```yaml
data_storage:
  hdfs_paths:
    raw:
      gps_trajectory: "/user/taxi_prediction/raw/gps_trajectory"
      order_data: "/user/taxi_prediction/raw/order_data"
      # ...
    processed:
      feature_data: "/user/taxi_prediction/processed/feature_data"
      prediction_results: "/user/taxi_prediction/processed/prediction_results"
    models:
      demand_prediction: "/user/taxi_prediction/models/demand_prediction"
```

#### 算法参数

```yaml
algorithms:
  spatial_mining:
    clustering_algorithm: "DBSCAN"
    grid_size: 500
    time_window: 300
    min_samples: 10
    
  demand_prediction:
    short_term:
      horizon: 60
      model_type: "LSTM"
    medium_term:
      horizon: 1440
      model_type: "Prophet"
    long_term:
      horizon: 10080
      model_type: "ARIMA"
      
  supply_demand_matching:
    max_distance: 2000
    max_wait_time: 300
```

## 使用示例

### 1. 需求预测示例

```python
from src.services.api_service import get_api_manager

# 获取 API 管理器
api_manager = get_api_manager()
prediction_api = api_manager.get_service('demand_prediction')

# 准备数据
current_data = {
    'grid_id': 'grid_100_200',
    'demand': 45,
    'timestamp': datetime.now(),
    'temperature': 25,
    'is_weekend': False
}

# 单时间范围预测
result = prediction_api.predict_demand(
    grid_id='grid_100_200',
    current_data=current_data,
    horizon='60min'
)

print(f"预测需求量: {result.data['predicted_demand']}")
print(f"置信度: {result.data['confidence']}")

# 多时间范围预测
multi_result = prediction_api.predict_multi_horizon(
    grid_id='grid_100_200',
    current_data=current_data,
    horizons=['15min', '30min', '60min', '24h']
)
```

### 2. 供需匹配示例

```python
from src.services.api_service import get_api_manager

api_manager = get_api_manager()
supply_api = api_manager.get_service('supply_demand')

# 准备出租车数据
taxis = [
    {
        'taxi_id': 'taxi_001',
        'latitude': 39.9042,
        'longitude': 116.4074,
        'status': 'available',
        'passenger_count': 0
    },
    # ... 更多出租车
]

# 准备请求数据
requests = [
    {
        'request_id': 'req_001',
        'pickup_latitude': 39.9050,
        'pickup_longitude': 116.4080,
        'dropoff_latitude': 39.9100,
        'dropoff_longitude': 116.4100,
        'passenger_count': 2,
        'priority': 5
    },
    # ... 更多请求
]

# 执行匹配
result = supply_api.match_taxis_and_requests(
    taxis=taxis,
    requests=requests,
    algorithm='hungarian'
)

print(f"成功匹配: {result.data['matched_count']} 对")
print(f"未匹配车辆: {result.data['unmatched_taxis']}")
```

### 3. 地图可视化示例

```python
from src.visualization.map_visualizer import create_map_visualizer

# 创建地图可视化器
map_viz = create_map_visualizer({
    'center_lat': 39.9042,
    'center_lon': 116.4074,
    'default_zoom': 12
})

# 添加需求热力图
demand_data = [
    {'latitude': 39.9042, 'longitude': 116.4074, 'demand': 100},
    {'latitude': 39.9050, 'longitude': 116.4080, 'demand': 85},
    # ... 更多数据
]
map_viz.add_demand_heatmap(demand_data)

# 添加出租车位置
taxi_data = [
    {'taxi_id': 'taxi_001', 'latitude': 39.9045, 'longitude': 116.4075, 'status': 'available'},
    # ... 更多数据
]
map_viz.add_taxi_tracks_layer(taxi_data)

# 生成地图配置
map_config = map_viz.generate_map_config()
print(json.dumps(map_config, indent=2))
```

### 4. 图表可视化示例

```python
from src.visualization.chart_visualizer import create_chart_visualizer

# 创建图表可视化器
chart_viz = create_chart_visualizer()

# 准备时间序列数据
time_data = [
    {'timestamp': datetime(2024, 1, 1, 8, 0), 'demand': 50},
    {'timestamp': datetime(2024, 1, 1, 9, 0), 'demand': 80},
    {'timestamp': datetime(2024, 1, 1, 10, 0), 'demand': 65},
    # ... 更多数据
]

# 生成需求趋势图
chart = chart_viz.create_demand_trend_chart(time_data, chart_type='line')
print(chart_viz.export_chart_config(chart, format='json'))

# 生成 KPI 仪表板
kpi_data = {
    '今日总订单': {
        'value': 12500,
        'change': 12.5,
        'change_type': 'percentage'
    },
    '平均等待时间': {
        'value': 4.5,
        'change': -8.3,
        'change_type': 'percentage'
    },
    '供需比': {
        'value': 1.2,
        'change': 5.2,
        'change_type': 'percentage'
    }
}

dashboard = chart_viz.create_kpi_dashboard(kpi_data)
```

### 5. 报表生成示例

```python
from src.services.api_service import get_api_manager

api_manager = get_api_manager()
report_api = api_manager.get_service('report')

# 生成日报表
daily_report = report_api.generate_daily_report(
    date=datetime(2024, 1, 15),
    grid_id='all'
)

print(f"日报表标题: {daily_report.data['title']}")
print(f"总订单数: {daily_report.data['summary']['total_trips']}")

# 生成自定义报表
custom_config = {
    'type': 'custom',
    'start_time': datetime(2024, 1, 1),
    'end_time': datetime(2024, 1, 31),
    'grid_id': 'grid_100_200',
    'metrics': ['total_trips', 'revenue', 'demand', 'supply_demand_ratio']
}

custom_report = report_api.generate_custom_report(custom_config)

# 导出报表
export_result = report_api.export_report(
    report_id='report_001',
    format='pdf'
)

print(f"下载链接: {export_result.data['download_url']}")
```

## 部署说明

### 环境要求

- **操作系统**: Linux (推荐 CentOS 7+/Ubuntu 18.04+)
- **Java**: JDK 1.8+
- **Python**: Python 3.8+
- **Hadoop**: Hadoop 3.x (HDFS, YARN, MapReduce)
- **可选**: Spark 3.x

### 依赖安装

```bash
# 安装 Python 依赖
pip install pyyaml numpy pandas

# 可选：HDFS 客户端
pip install hdfs

# 可选：Parquet 支持
pip install pyarrow

# 可选：数据压缩
pip install python-snappy
```

### 配置步骤

1. **修改 Hadoop 配置**
   ```bash
   # 编辑 config/hadoop_config.yaml
   # 修改 namenode host/port 为实际集群地址
   ```

2. **验证 HDFS 连接**
   ```python
   from src.data_storage.hdfs_manager import get_hdfs_manager
   
   hdfs = get_hdfs_manager('config/hadoop_config.yaml')
   print(hdfs.hdfs_client.list('/'))
   ```

3. **创建 HDFS 目录结构**
   ```python
   hdfs.makedirs('/user/taxi_prediction/raw/gps_trajectory')
   hdfs.makedirs('/user/taxi_prediction/raw/order_data')
   # ... 创建其他目录
   ```

### 开发模式

系统支持模拟模式，无需真实 Hadoop 集群：

```python
from src.data_storage.hdfs_manager import HDFSManager

# 不指定配置路径，使用模拟客户端
hdfs = HDFSManager()

# 所有操作正常工作，数据存储在内存中
hdfs.write_data([{'test': 'data'}], '/test/path', 'json')
data = hdfs.read_data('/test/path', 'json')
```

## 扩展开发指南

### 添加新的预测模型

1. **继承基类**
   ```python
   from src.algorithms.demand_prediction.demand_predictor import BasePredictor
   
   class MyCustomPredictor(BasePredictor):
       def __init__(self, name: str = "MyCustom", horizon: int = 60):
           super().__init__(name, horizon)
       
       def train(self, historical_data, features=None):
           # 实现训练逻辑
           pass
       
       def predict(self, current_data, horizon=None):
           # 实现预测逻辑
           pass
       
       def evaluate(self, test_data):
           # 实现评估逻辑
           pass
   ```

2. **注册到工厂函数**
   ```python
   # 在 demand_predictor.py 中修改 create_predictor 函数
   def create_predictor(model_type: str, **kwargs):
       if model_type == 'MyCustom':
           return MyCustomPredictor(**kwargs)
       # ... 其他模型
   ```

### 添加新的图层类型

1. **扩展图层枚举**
   ```python
   class MapLayerType(Enum):
       # ... 现有类型
       MY_NEW_LAYER = "my_new_layer"
   ```

2. **在 MapVisualizer 中添加方法**
   ```python
   def add_my_new_layer(self, data: List[Dict], layer_id: str, name: str) -> MapLayer:
       # 实现图层生成逻辑
       pass
   ```

## 性能优化建议

### 数据存储优化

1. **使用列式存储**
   - Parquet 或 ORC 格式
   - 更好的压缩比
   - 列式查询性能

2. **数据分区策略**
   - 按日期分区
   - 按区域分区
   - 提高查询效率

3. **数据压缩**
   - 热数据：Snappy（快速压缩/解压）
   - 冷数据：Gzip（高压缩比）

### 计算优化

1. **Spark 配置**
   ```yaml
   performance:
     spark:
       executor_memory: "16g"
       executor_cores: 8
       num_executors: 20
       shuffle_partitions: 400
   ```

2. **算法选择**
   - 实时场景：贪心匹配、移动平均
   - 批量场景：匈牙利算法、ARIMA
   - 大规模数据：基于网格的聚类

### 缓存策略

1. **热点数据缓存**
   - 频繁访问的网格数据
   - 最近的预测结果

2. **预计算**
   - 高峰时段模式
   - 常用报表数据

## 监控与运维

### 关键指标监控

| 指标 | 说明 | 阈值建议 |
|------|------|----------|
| HDFS 使用率 | 磁盘使用百分比 | < 80% |
| 可用 DataNode | 存活节点数 | >= 2 |
| 预测延迟 | API 响应时间 | < 500ms |
| 匹配成功率 | 成功匹配比例 | > 95% |
| 供需比异常 | 供需比 < 0.5 的区域数 | 告警 |

### 日志管理

系统使用 Python logging 模块：

```python
import logging

# 设置日志级别
logging.basicConfig(level=logging.INFO)

# 日志格式
# %(asctime)s - %(name)s - %(levelname)s - %(message)s
```

### 备份策略

1. **HDFS 快照**
   - 每日快照关键数据目录
   - 保留 30 天

2. **数据导出**
   - 定期导出关键数据到本地
   - 异地备份

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 贡献指南

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

---

**版本**: 1.0.0  
**最后更新**: 2024年1月  
**维护团队**: 出租车需求预测系统开发团队
