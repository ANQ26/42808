"""
图表可视化模块
提供多种图表类型的数据可视化功能，支持时间序列、分布、对比等分析

遵循主流前端图表库（Chart.js、ECharts）数据格式规范
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import math
import numpy as np

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ChartType(Enum):
    """图表类型枚举"""
    LINE = "line"
    AREA = "area"
    BAR = "bar"
    HORIZONTAL_BAR = "horizontal_bar"
    PIE = "pie"
    DONUT = "donut"
    SCATTER = "scatter"
    HEATMAP = "heatmap"
    BOXPLOT = "boxplot"
    HISTOGRAM = "histogram"
    GAUGE = "gauge"
    RADAR = "radar"
    TREEMAP = "treemap"
    SANKEY = "sankey"


class AxisType(Enum):
    """坐标轴类型枚举"""
    CATEGORY = "category"
    VALUE = "value"
    TIME = "time"
    LOG = "log"


class TrendDirection(Enum):
    """趋势方向枚举"""
    UP = "up"
    DOWN = "down"
    NEUTRAL = "neutral"


@dataclass
class KPICard:
    """
    KPI 卡片数据实体类
    标准化的 KPI 数据结构
    """
    label: str
    value: float
    formatted_value: str = ""
    
    change: Optional[float] = None
    change_type: str = "percentage"
    formatted_change: str = ""
    
    trend: TrendDirection = TrendDirection.NEUTRAL
    trend_color: str = "#636363"
    trend_icon: str = "→"
    
    generated_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典（遵循前端数据格式）
        
        Returns:
            字典表示
        """
        return {
            'type': 'kpi_card',
            'label': self.label,
            'value': self.value,
            'formattedValue': self.formatted_value,
            'change': self.change,
            'changeType': self.change_type,
            'formattedChange': self.formatted_change,
            'trend': self.trend.value,
            'trendColor': self.trend_color,
            'trendIcon': self.trend_icon,
            'generatedAt': self.generated_at.isoformat()
        }


@dataclass
class ChartData:
    """
    图表数据类
    遵循 Chart.js 和 ECharts 等主流图表库的数据格式规范
    """
    chart_type: ChartType
    title: str
    description: str = ""
    
    datasets: List[Dict[str, Any]] = field(default_factory=list)
    categories: List[Any] = field(default_factory=list)
    options: Dict[str, Any] = field(default_factory=dict)
    
    generated_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典（遵循 Chart.js 数据格式规范）
        
        Returns:
            字典表示
        """
        return {
            'chartType': self.chart_type.value,
            'title': self.title,
            'description': self.description,
            'data': {
                'labels': self.categories,
                'datasets': self.datasets
            },
            'options': self._build_options(),
            'generatedAt': self.generated_at.isoformat()
        }
    
    def to_echarts_format(self) -> Dict[str, Any]:
        """
        转换为 ECharts 数据格式
        
        Returns:
            ECharts 格式的字典
        """
        echarts_type = self._convert_to_echarts_type()
        
        option = {
            'title': {
                'text': self.title,
                'subtext': self.description
            },
            'tooltip': self.options.get('tooltip', {'trigger': 'axis'}),
            'legend': self.options.get('legend', {'data': [d.get('label', '') for d in self.datasets]}),
            'xAxis': self._build_echarts_xaxis(),
            'yAxis': self._build_echarts_yaxis(),
            'series': self._build_echarts_series()
        }
        
        return {
            'chartType': echarts_type,
            'option': option,
            'generatedAt': self.generated_at.isoformat()
        }
    
    def _convert_to_echarts_type(self) -> str:
        """
        转换为 ECharts 图表类型
        
        Returns:
            ECharts 图表类型字符串
        """
        type_mapping = {
            ChartType.LINE: 'line',
            ChartType.AREA: 'line',
            ChartType.BAR: 'bar',
            ChartType.HORIZONTAL_BAR: 'bar',
            ChartType.PIE: 'pie',
            ChartType.DONUT: 'pie',
            ChartType.SCATTER: 'scatter',
            ChartType.BOXPLOT: 'boxplot',
            ChartType.HISTOGRAM: 'bar',
            ChartType.GAUGE: 'gauge',
            ChartType.RADAR: 'radar',
            ChartType.HEATMAP: 'heatmap'
        }
        return type_mapping.get(self.chart_type, 'line')
    
    def _build_options(self) -> Dict[str, Any]:
        """
        构建 Chart.js 配置选项
        
        Returns:
            配置选项字典
        """
        base_options = {
            'responsive': True,
            'maintainAspectRatio': True,
            'plugins': {
                'legend': {
                    'display': True,
                    'position': 'top'
                },
                'title': {
                    'display': True,
                    'text': self.title
                },
                'tooltip': {
                    'mode': 'index',
                    'intersect': False,
                    'callbacks': self.options.get('tooltip_callbacks', {})
                }
            },
            'scales': {
                'x': self.options.get('x_scale', {'title': {'display': True, 'text': ''}}),
                'y': self.options.get('y_scale', {'title': {'display': True, 'text': ''}})
            }
        }
        
        # 合并自定义选项
        base_options.update(self.options)
        return base_options
    
    def _build_echarts_xaxis(self) -> Dict[str, Any]:
        """
        构建 ECharts X 轴配置
        
        Returns:
            X 轴配置字典
        """
        x_scale = self.options.get('x_scale', {})
        return {
            'type': x_scale.get('type', 'category'),
            'name': x_scale.get('title', {}).get('text', ''),
            'data': self.categories
        }
    
    def _build_echarts_yaxis(self) -> Dict[str, Any]:
        """
        构建 ECharts Y 轴配置
        
        Returns:
            Y 轴配置字典
        """
        y_scale = self.options.get('y_scale', {})
        return {
            'type': y_scale.get('type', 'value'),
            'name': y_scale.get('title', {}).get('text', '')
        }
    
    def _build_echarts_series(self) -> List[Dict[str, Any]]:
        """
        构建 ECharts series 数据
        
        Returns:
            series 列表
        """
        series = []
        echarts_type = self._convert_to_echarts_type()
        
        for dataset in self.datasets:
            series_item = {
                'name': dataset.get('label', ''),
                'type': echarts_type,
                'data': dataset.get('data', [])
            }
            
            # 面积图特殊处理
            if self.chart_type == ChartType.AREA:
                series_item['areaStyle'] = {}
            
            # 环形图特殊处理
            if self.chart_type == ChartType.DONUT:
                series_item['radius'] = ['40%', '70%']
            
            # 样式处理
            if 'backgroundColor' in dataset:
                series_item['itemStyle'] = {'color': dataset['backgroundColor']}
            
            series.append(series_item)
        
        return series


class DataValidator:
    """
    数据校验器
    提供统一的数据校验功能
    """
    
    @staticmethod
    def validate_not_empty(data: Any, field_name: str = "数据") -> Tuple[bool, str]:
        """
        校验数据非空
        
        Args:
            data: 待校验数据
            field_name: 字段名称
            
        Returns:
            (是否有效, 错误消息)
        """
        if data is None:
            return False, f"{field_name} 不能为 None"
        
        if isinstance(data, (list, dict, str)) and len(data) == 0:
            return False, f"{field_name} 不能为空"
        
        return True, ""
    
    @staticmethod
    def validate_length_match(list1: List[Any], list2: List[Any], 
                               name1: str = "列表1", name2: str = "列表2") -> Tuple[bool, str]:
        """
        校验两个列表长度匹配
        
        Args:
            list1: 第一个列表
            list2: 第二个列表
            name1: 第一个列表名称
            name2: 第二个列表名称
            
        Returns:
            (是否有效, 错误消息)
        """
        if len(list1) != len(list2):
            return False, f"{name1} 长度 ({len(list1)}) 与 {name2} 长度 ({len(list2)}) 不匹配"
        
        return True, ""
    
    @staticmethod
    def validate_numeric(value: Any, field_name: str = "数值") -> Tuple[bool, str]:
        """
        校验数值类型
        
        Args:
            value: 待校验值
            field_name: 字段名称
            
        Returns:
            (是否有效, 错误消息)
        """
        if not isinstance(value, (int, float, np.integer, np.floating)):
            return False, f"{field_name} 必须是数值类型，当前类型: {type(value)}"
        
        return True, ""
    
    @staticmethod
    def validate_list_items(data: List[Any], required_fields: List[str] = None,
                           field_name: str = "列表项") -> Tuple[bool, str]:
        """
        校验列表项字段
        
        Args:
            data: 数据列表
            required_fields: 必需字段列表
            field_name: 字段名称
            
        Returns:
            (是否有效, 错误消息)
        """
        if not required_fields:
            return True, ""
        
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                return False, f"{field_name}[{idx}] 必须是字典类型"
            
            for field in required_fields:
                if field not in item:
                    return False, f"{field_name}[{idx}] 缺少必需字段: {field}"
        
        return True, ""


class TimeSeriesChartGenerator:
    """
    时间序列图表生成器
    遵循 Chart.js 数据格式规范
    """
    
    # 标准颜色方案
    DEFAULT_COLORS = [
        '#3182bd', '#e6550d', '#31a354', '#756bb1',
        '#636363', '#c994c7', '#fd8d3c', '#41b6c4'
    ]
    
    def __init__(self):
        """
        初始化时间序列图表生成器
        """
        logger.info("时间序列图表生成器初始化")
        self.validator = DataValidator()
    
    def generate_demand_trend(self, time_data: List[Dict[str, Any]],
                               time_field: str = 'timestamp',
                               value_field: str = 'demand',
                               chart_type: ChartType = ChartType.LINE,
                               title: str = '需求趋势分析') -> ChartData:
        """
        生成需求趋势图
        
        Args:
            time_data: 时间序列数据
            time_field: 时间字段名
            value_field: 值字段名
            chart_type: 图表类型
            title: 图表标题
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(time_data, "时间序列数据")
            if not is_valid:
                logger.warning(f"数据校验失败: {msg}")
                return self._create_empty_chart(chart_type, title, msg)
            
            # 按时间排序
            sorted_data = self._safe_sort_by_time(time_data, time_field)
            
            # 提取时间和值
            categories = []
            values = []
            
            for item in sorted_data:
                time_val = item.get(time_field)
                categories.append(self._format_time(time_val))
                values.append(item.get(value_field, 0))
            
            # 计算统计信息
            stats = self._calculate_statistics(values)
            
            # 构建数据集（Chart.js 格式）
            datasets = [{
                'label': '需求量',
                'data': values,
                'borderColor': '#3182bd',
                'backgroundColor': 'rgba(49, 130, 189, 0.1)',
                'fill': chart_type == ChartType.AREA,
                'tension': 0.4,
                'pointRadius': 3,
                'pointHoverRadius': 5,
                'borderWidth': 2
            }]
            
            # 构建选项
            options = {
                'statistics': stats,
                'x_scale': {
                    'type': 'category',
                    'title': {'display': True, 'text': '时间'}
                },
                'y_scale': {
                    'type': 'value',
                    'title': {'display': True, 'text': '需求量'}
                },
                'tooltip_callbacks': {
                    'label': 'tooltip_label_callback'  # 标记回调函数名称，前端实现
                }
            }
            
            return ChartData(
                chart_type=chart_type,
                title=title,
                description=f"数据点数量: {len(values)}, 平均值: {stats['mean']:.2f}",
                datasets=datasets,
                categories=categories,
                options=options
            )
            
        except Exception as e:
            logger.error(f"生成需求趋势图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(chart_type, title, f"生成失败: {str(e)}")
    
    def generate_multi_series_comparison(self, series_data: Dict[str, List[Dict[str, Any]]],
                                          time_field: str = 'timestamp',
                                          value_field: str = 'demand',
                                          title: str = '多序列对比') -> ChartData:
        """
        生成多序列对比图
        
        Args:
            series_data: 序列数据字典，键为序列名，值为数据列表
            time_field: 时间字段名
            value_field: 值字段名
            title: 图表标题
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(series_data, "序列数据")
            if not is_valid:
                logger.warning(f"数据校验失败: {msg}")
                return self._create_empty_chart(ChartType.LINE, title, msg)
            
            # 收集所有时间点
            all_times = set()
            for series_name, data in series_data.items():
                for item in data:
                    time_val = item.get(time_field)
                    all_times.add(self._format_time(time_val))
            
            categories = sorted(all_times)
            
            # 生成数据集
            datasets = []
            for idx, (series_name, data) in enumerate(series_data.items()):
                # 创建值映射
                value_map = {}
                for item in data:
                    time_key = self._format_time(item.get(time_field))
                    value_map[time_key] = item.get(value_field, 0)
                
                # 按分类顺序生成数据
                values = [value_map.get(cat, 0) for cat in categories]
                
                color = self.DEFAULT_COLORS[idx % len(self.DEFAULT_COLORS)]
                
                datasets.append({
                    'label': series_name,
                    'data': values,
                    'borderColor': color,
                    'backgroundColor': color,
                    'fill': False,
                    'tension': 0.4,
                    'borderWidth': 2,
                    'pointRadius': 3
                })
            
            # 构建选项
            options = {
                'x_scale': {
                    'type': 'category',
                    'title': {'display': True, 'text': '时间'}
                },
                'y_scale': {
                    'type': 'value',
                    'title': {'display': True, 'text': '值'}
                },
                'plugins': {
                    'legend': {
                        'display': True,
                        'position': 'top'
                    }
                }
            }
            
            return ChartData(
                chart_type=ChartType.LINE,
                title=title,
                description=f"序列数量: {len(series_data)}, 时间点数量: {len(categories)}",
                datasets=datasets,
                categories=categories,
                options=options
            )
            
        except Exception as e:
            logger.error(f"生成多序列对比图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.LINE, title, f"生成失败: {str(e)}")
    
    def _safe_sort_by_time(self, data: List[Dict[str, Any]], 
                           time_field: str) -> List[Dict[str, Any]]:
        """
        安全的时间排序
        
        Args:
            data: 数据列表
            time_field: 时间字段名
            
        Returns:
            排序后的数据列表
        """
        def get_sort_key(item: Dict[str, Any]) -> Any:
            time_val = item.get(time_field)
            if isinstance(time_val, datetime):
                return time_val
            elif isinstance(time_val, str):
                try:
                    return datetime.fromisoformat(time_val)
                except (ValueError, TypeError):
                    return time_val
            else:
                return time_val or datetime.min
        
        try:
            return sorted(data, key=get_sort_key)
        except Exception as e:
            logger.warning(f"时间排序失败，保持原顺序: {str(e)}")
            return data
    
    def _format_time(self, time_val: Any) -> str:
        """
        格式化时间值
        
        Args:
            time_val: 时间值
            
        Returns:
            格式化的时间字符串
        """
        if isinstance(time_val, datetime):
            return time_val.strftime('%Y-%m-%d %H:%M')
        elif time_val is None:
            return ""
        else:
            return str(time_val)
    
    def _calculate_statistics(self, values: List[float]) -> Dict[str, float]:
        """
        计算统计信息
        
        Args:
            values: 数值列表
            
        Returns:
            统计信息字典
        """
        if not values:
            return {
                'min': 0.0, 'max': 0.0, 'mean': 0.0,
                'median': 0.0, 'std': 0.0, 'sum': 0.0
            }
        
        values_arr = np.array(values)
        
        return {
            'min': float(np.min(values_arr)),
            'max': float(np.max(values_arr)),
            'mean': float(np.mean(values_arr)),
            'median': float(np.median(values_arr)),
            'std': float(np.std(values_arr)),
            'sum': float(np.sum(values_arr)),
            'count': len(values_arr)
        }
    
    def _create_empty_chart(self, chart_type: ChartType, title: str, 
                            description: str = "") -> ChartData:
        """
        创建空图表
        
        Args:
            chart_type: 图表类型
            title: 标题
            description: 描述
            
        Returns:
            空图表数据
        """
        return ChartData(
            chart_type=chart_type,
            title=title,
            description=description or "无数据",
            datasets=[],
            categories=[],
            options={'isEmpty': True}
        )


class DistributionChartGenerator:
    """
    分布图生成器
    包括直方图、箱线图等
    """
    
    def __init__(self):
        """
        初始化分布图生成器
        """
        logger.info("分布图生成器初始化")
        self.validator = DataValidator()
    
    def generate_histogram(self, data: List[float],
                           bins: int = 10,
                           title: str = '数据分布直方图') -> ChartData:
        """
        生成直方图（Chart.js 格式）
        
        Args:
            data: 数据列表
            bins: 分箱数量
            title: 图表标题
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(data, "数据列表")
            if not is_valid:
                logger.warning(f"数据校验失败: {msg}")
                return self._create_empty_chart(ChartType.HISTOGRAM, title, msg)
            
            # 校验数值类型
            for idx, val in enumerate(data):
                is_valid, msg = self.validator.validate_numeric(val, f"数据[{idx}]")
                if not is_valid:
                    logger.warning(msg)
            
            # 计算直方图
            data_arr = np.array([float(v) for v in data if isinstance(v, (int, float))])
            if len(data_arr) == 0:
                return self._create_empty_chart(ChartType.HISTOGRAM, title, "无可效数据")
            
            counts, bin_edges = np.histogram(data_arr, bins=bins)
            
            # 生成分类标签
            categories = []
            for i in range(len(bin_edges) - 1):
                categories.append(f"{bin_edges[i]:.2f} - {bin_edges[i+1]:.2f}")
            
            # 计算统计信息
            stats = {
                'min': float(np.min(data_arr)),
                'max': float(np.max(data_arr)),
                'mean': float(np.mean(data_arr)),
                'median': float(np.median(data_arr)),
                'std': float(np.std(data_arr))
            }
            
            # 构建数据集（Chart.js 柱状图格式）
            datasets = [{
                'label': '频数',
                'data': counts.tolist(),
                'backgroundColor': 'rgba(49, 130, 189, 0.7)',
                'borderColor': '#3182bd',
                'borderWidth': 1,
                'barPercentage': 0.9,
                'categoryPercentage': 0.9
            }]
            
            # 构建选项
            options = {
                'statistics': stats,
                'x_scale': {
                    'type': 'category',
                    'title': {'display': True, 'text': '数值区间'}
                },
                'y_scale': {
                    'type': 'value',
                    'title': {'display': True, 'text': '频数'}
                },
                'plugins': {
                    'legend': {'display': False}
                }
            }
            
            return ChartData(
                chart_type=ChartType.BAR,
                title=title,
                description=f"样本数量: {len(data)}, 均值: {stats['mean']:.2f}, 标准差: {stats['std']:.2f}",
                datasets=datasets,
                categories=categories,
                options=options
            )
            
        except Exception as e:
            logger.error(f"生成直方图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.HISTOGRAM, title, f"生成失败: {str(e)}")
    
    def generate_boxplot(self, groups_data: Dict[str, List[float]],
                          title: str = '箱线图分析') -> ChartData:
        """
        生成箱线图（遵循 Chart.js 和 ECharts 格式规范）
        
        箱线图数据格式（Chart.js/chartjs-chart-box-and-violin-plot）:
        {
            'label': '分组名称',
            'data': [{
                'min': 最小值,
                'q1': 下四分位数,
                'median': 中位数,
                'q3': 上四分位数,
                'max': 最大值,
                'outliers': [异常值列表]
            }]
        }
        
        Args:
            groups_data: 分组数据字典 {分组名: [数据列表]}
            title: 图表标题
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(groups_data, "分组数据")
            if not is_valid:
                logger.warning(f"数据校验失败: {msg}")
                return self._create_empty_chart(ChartType.BOXPLOT, title, msg)
            
            # 计算每个组的统计值
            categories = list(groups_data.keys())
            datasets_data = []
            
            for group_name, data in groups_data.items():
                is_valid, _ = self.validator.validate_not_empty(data, f"分组 [{group_name}] 数据")
                if not is_valid:
                    continue
                
                # 过滤有效数值
                valid_data = [float(v) for v in data if isinstance(v, (int, float))]
                if len(valid_data) < 4:  # 箱线图至少需要4个数据点
                    logger.warning(f"分组 [{group_name}] 数据点不足，跳过")
                    continue
                
                data_arr = np.array(valid_data)
                
                # 计算四分位数
                q1 = float(np.percentile(data_arr, 25))
                median = float(np.percentile(data_arr, 50))
                q3 = float(np.percentile(data_arr, 75))
                
                # 计算须的范围（1.5 * IQR）
                iqr = q3 - q1
                lower_whisker = q1 - 1.5 * iqr
                upper_whisker = q3 + 1.5 * iqr
                
                # 限制在数据范围内
                data_min = float(np.min(data_arr))
                data_max = float(np.max(data_arr))
                lower_whisker = max(lower_whisker, data_min)
                upper_whisker = min(upper_whisker, data_max)
                
                # 找出异常值（超出须范围的点）
                outliers = data_arr[(data_arr < lower_whisker) | (data_arr > upper_whisker)]
                outliers_list = outliers.tolist()
                
                # 箱线图数据结构（Chart.js 格式）
                boxplot_item = {
                    'min': data_min,
                    'q1': q1,
                    'median': median,
                    'q3': q3,
                    'max': data_max,
                    'lowerWhisker': lower_whisker,
                    'upperWhisker': upper_whisker,
                    'outliers': outliers_list
                }
                
                datasets_data.append({
                    'groupName': group_name,
                    'stats': boxplot_item,
                    'sampleCount': len(valid_data)
                })
            
            if not datasets_data:
                return self._create_empty_chart(ChartType.BOXPLOT, title, "无有效分组数据")
            
            # 构建数据集（Chart.js 箱线图插件格式）
            datasets = [{
                'label': '分布',
                'data': [d['stats'] for d in datasets_data],
                'backgroundColor': 'rgba(49, 130, 189, 0.7)',
                'borderColor': '#3182bd',
                'borderWidth': 2,
                'outlierBackgroundColor': '#e6550d',
                'outlierBorderColor': '#e6550d',
                'outlierRadius': 4
            }]
            
            # 构建选项
            options = {
                'groupDetails': datasets_data,
                'x_scale': {
                    'type': 'category',
                    'title': {'display': True, 'text': '分组'}
                },
                'y_scale': {
                    'type': 'value',
                    'title': {'display': True, 'text': '值'}
                },
                'plugins': {
                    'legend': {'display': False},
                    'tooltip': {
                        'callbacks': {
                            'label': 'boxplot_tooltip_callback'
                        }
                    }
                }
            }
            
            categories = [d['groupName'] for d in datasets_data]
            
            return ChartData(
                chart_type=ChartType.BOXPLOT,
                title=title,
                description=f"分组数量: {len(categories)}",
                datasets=datasets,
                categories=categories,
                options=options
            )
            
        except Exception as e:
            logger.error(f"生成箱线图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.BOXPLOT, title, f"生成失败: {str(e)}")
    
    def _create_empty_chart(self, chart_type: ChartType, title: str, 
                            description: str = "") -> ChartData:
        """
        创建空图表
        
        Args:
            chart_type: 图表类型
            title: 标题
            description: 描述
            
        Returns:
            空图表数据
        """
        return ChartData(
            chart_type=chart_type,
            title=title,
            description=description or "无数据",
            datasets=[],
            categories=[],
            options={'isEmpty': True}
        )


class ComparisonChartGenerator:
    """
    对比图生成器
    包括柱状图、堆叠柱状图、饼图、环形图
    """
    
    # 标准颜色方案
    BAR_COLORS = [
        '#3182bd', '#6baed6', '#9ecae1', '#c6dbef',
        '#e6550d', '#fd8d3c', '#fdae6b', '#fdd0a2',
        '#31a354', '#74c476', '#a1d99b', '#c7e9c0'
    ]
    
    PIE_COLORS = [
        '#3182bd', '#6baed6', '#9ecae1', '#c6dbef', '#e6550d',
        '#fd8d3c', '#fdae6b', '#fdd0a2', '#31a354', '#74c476',
        '#a1d99b', '#c7e9c0', '#756bb1', '#9e9ac8', '#bcbddc'
    ]
    
    def __init__(self):
        """
        初始化对比图生成器
        """
        logger.info("对比图生成器初始化")
        self.validator = DataValidator()
    
    def generate_bar_chart(self, categories: List[str],
                            values: List[float],
                            labels: List[str] = None,
                            title: str = '柱状图对比',
                            horizontal: bool = False) -> ChartData:
        """
        生成柱状图
        
        Args:
            categories: 分类列表
            values: 值列表
            labels: 标签列表
            title: 图表标题
            horizontal: 是否水平柱状图
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(categories, "分类列表")
            if not is_valid:
                return self._create_empty_chart(ChartType.BAR, title, msg)
            
            is_valid, msg = self.validator.validate_not_empty(values, "值列表")
            if not is_valid:
                return self._create_empty_chart(ChartType.BAR, title, msg)
            
            is_valid, msg = self.validator.validate_length_match(categories, values, "分类列表", "值列表")
            if not is_valid:
                logger.warning(f"数据校验警告: {msg}")
            
            chart_type = ChartType.HORIZONTAL_BAR if horizontal else ChartType.BAR
            
            # 构建数据集
            datasets = [{
                'label': labels[0] if labels else '数值',
                'data': values,
                'backgroundColor': [self.BAR_COLORS[i % len(self.BAR_COLORS)] for i in range(len(values))],
                'borderColor': [self.BAR_COLORS[i % len(self.BAR_COLORS)] for i in range(len(values))],
                'borderWidth': 1,
                'barPercentage': 0.8,
                'categoryPercentage': 0.9
            }]
            
            # 构建选项
            options = {
                'indexAxis': 'y' if horizontal else 'x',
                'x_scale': {
                    'type': 'value' if horizontal else 'category',
                    'title': {'display': True, 'text': '值' if horizontal else '分类'}
                },
                'y_scale': {
                    'type': 'category' if horizontal else 'value',
                    'title': {'display': True, 'text': '分类' if horizontal else '值'}
                },
                'plugins': {
                    'legend': {'display': False}
                }
            }
            
            return ChartData(
                chart_type=chart_type,
                title=title,
                description=f"数据项数量: {len(categories)}",
                datasets=datasets,
                categories=categories,
                options=options
            )
            
        except Exception as e:
            logger.error(f"生成柱状图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.BAR, title, f"生成失败: {str(e)}")
    
    def generate_stacked_bar_chart(self, categories: List[str],
                                    series_data: Dict[str, List[float]],
                                    title: str = '堆叠柱状图') -> ChartData:
        """
        生成堆叠柱状图
        
        Args:
            categories: 分类列表
            series_data: 序列数据 {序列名: [值列表]}
            title: 图表标题
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(categories, "分类列表")
            if not is_valid:
                return self._create_empty_chart(ChartType.BAR, title, msg)
            
            is_valid, msg = self.validator.validate_not_empty(series_data, "序列数据")
            if not is_valid:
                return self._create_empty_chart(ChartType.BAR, title, msg)
            
            # 校验每个序列长度
            for series_name, values in series_data.items():
                is_valid, m = self.validator.validate_length_match(
                    categories, values, "分类列表", f"序列 [{series_name}]"
                )
                if not is_valid:
                    logger.warning(m)
            
            # 构建数据集
            datasets = []
            for idx, (series_name, values) in enumerate(series_data.items()):
                color = self.BAR_COLORS[idx % len(self.BAR_COLORS)]
                
                datasets.append({
                    'label': series_name,
                    'data': values,
                    'backgroundColor': color,
                    'borderColor': color,
                    'borderWidth': 1,
                    'stack': 'stack1'
                })
            
            # 构建选项
            options = {
                'x_scale': {
                    'type': 'category',
                    'title': {'display': True, 'text': '分类'},
                    'stacked': True
                },
                'y_scale': {
                    'type': 'value',
                    'title': {'display': True, 'text': '值'},
                    'stacked': True
                },
                'plugins': {
                    'legend': {
                        'display': True,
                        'position': 'top'
                    }
                }
            }
            
            return ChartData(
                chart_type=ChartType.BAR,
                title=title,
                description=f"分类数量: {len(categories)}, 序列数量: {len(series_data)}",
                datasets=datasets,
                categories=categories,
                options=options
            )
            
        except Exception as e:
            logger.error(f"生成堆叠柱状图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.BAR, title, f"生成失败: {str(e)}")
    
    def generate_pie_chart(self, labels: List[str],
                           values: List[float],
                           title: str = '饼图分析',
                           donut: bool = False) -> ChartData:
        """
        生成饼图/环形图（Chart.js 格式规范）
        
        饼图数据格式:
        {
            'labels': ['标签1', '标签2', ...],
            'datasets': [{
                'data': [数值1, 数值2, ...],
                'backgroundColor': ['颜色1', '颜色2', ...],
                'borderColor': '#ffffff',
                'borderWidth': 2,
                'hoverOffset': 4
            }]
        }
        
        选项:
        {
            'cutout': '0%'  // 饼图
            'cutout': '60%' // 环形图
        }
        
        Args:
            labels: 标签列表
            values: 值列表
            title: 图表标题
            donut: 是否环形图
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(labels, "标签列表")
            if not is_valid:
                return self._create_empty_chart(ChartType.PIE, title, msg)
            
            is_valid, msg = self.validator.validate_not_empty(values, "值列表")
            if not is_valid:
                return self._create_empty_chart(ChartType.PIE, title, msg)
            
            is_valid, msg = self.validator.validate_length_match(labels, values, "标签列表", "值列表")
            if not is_valid:
                logger.warning(f"数据校验警告: {msg}")
            
            # 计算百分比
            total = sum(values)
            percentages = [v / total * 100 if total > 0 else 0 for v in values]
            
            # 构建数据集（Chart.js 饼图格式）
            datasets = [{
                'data': values,
                'backgroundColor': [self.PIE_COLORS[i % len(self.PIE_COLORS)] for i in range(len(values))],
                'borderColor': '#ffffff',
                'borderWidth': 2,
                'hoverOffset': 4,
                'hoverBorderWidth': 3
            }]
            
            chart_type = ChartType.DONUT if donut else ChartType.PIE
            
            # 构建选项
            options = {
                'percentages': percentages,
                'total': total,
                'cutout': '60%' if donut else '0%',  # Chart.js 选项
                'radius': ['40%', '70%'] if donut else '70%',  # ECharts 兼容
                'plugins': {
                    'legend': {
                        'display': True,
                        'position': 'right',
                        'labels': {
                            'padding': 15,
                            'usePointStyle': True
                        }
                    },
                    'tooltip': {
                        'enabled': True,
                        'mode': 'nearest',
                        'intersect': True,
                        'callbacks': {
                            # 前端实现的回调函数名称
                            'label': 'pie_tooltip_label_callback',
                            'title': 'pie_tooltip_title_callback'
                        }
                    }
                },
                'maintainAspectRatio': True,
                'responsive': True
            }
            
            return ChartData(
                chart_type=chart_type,
                title=title,
                description=f"总数值: {total:.2f}, 分类数量: {len(labels)}",
                datasets=datasets,
                categories=labels,
                options=options
            )
            
        except Exception as e:
            logger.error(f"生成饼图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.PIE, title, f"生成失败: {str(e)}")
    
    def _create_empty_chart(self, chart_type: ChartType, title: str, 
                            description: str = "") -> ChartData:
        """
        创建空图表
        
        Args:
            chart_type: 图表类型
            title: 标题
            description: 描述
            
        Returns:
            空图表数据
        """
        return ChartData(
            chart_type=chart_type,
            title=title,
            description=description or "无数据",
            datasets=[],
            categories=[],
            options={'isEmpty': True}
        )


class KPIChartGenerator:
    """
    KPI 图表生成器
    生成标准化的 KPI 卡片和仪表盘数据
    """
    
    def __init__(self):
        """
        初始化 KPI 图表生成器
        """
        logger.info("KPI 图表生成器初始化")
        self.validator = DataValidator()
    
    def generate_gauge_chart(self, value: float,
                              min_value: float = 0,
                              max_value: float = 100,
                              title: str = '仪表板',
                              thresholds: Dict[str, Tuple[float, float]] = None) -> ChartData:
        """
        生成仪表板图
        
        Args:
            value: 当前值
            min_value: 最小值
            max_value: 最大值
            title: 图表标题
            thresholds: 阈值区间 {级别名: (最小值, 最大值)}
            
        Returns:
            图表数据
        """
        try:
            # 计算百分比
            if max_value > min_value:
                percentage = (value - min_value) / (max_value - min_value) * 100
            else:
                percentage = 50
            
            percentage = max(0, min(100, percentage))
            
            # 默认阈值
            if thresholds is None:
                thresholds = {
                    'low': (0, 30),
                    'medium': (30, 70),
                    'high': (70, 100)
                }
            
            # 确定颜色和状态
            color, status = self._determine_status(percentage, thresholds)
            
            # 构建数据集
            datasets = [{
                'data': [percentage],
                'value': value,
                'min': min_value,
                'max': max_value,
                'color': color,
                'status': status,
                'backgroundColor': [
                    color,
                    'rgba(200, 200, 200, 0.3)'
                ]
            }]
            
            # 构建选项
            options = {
                'value': value,
                'min': min_value,
                'max': max_value,
                'percentage': percentage,
                'color': color,
                'status': status,
                'thresholds': thresholds,
                'plugins': {
                    'tooltip': {'enabled': False}
                }
            }
            
            return ChartData(
                chart_type=ChartType.GAUGE,
                title=title,
                description=f"当前值: {value}, 范围: [{min_value}, {max_value}]",
                datasets=datasets,
                categories=[],
                options=options
            )
            
        except Exception as e:
            logger.error(f"生成仪表板图失败: {str(e)}", exc_info=True)
            return self._create_empty_gauge(title, f"生成失败: {str(e)}")
    
    def generate_kpi_card(self, value: float,
                          label: str,
                          change: float = None,
                          change_type: str = 'percentage',
                          trend: str = None) -> KPICard:
        """
        生成 KPI 卡片数据（标准化实体）
        
        Args:
            value: 当前值
            label: 标签
            change: 变化值
            change_type: 变化类型 ('percentage' 或 'absolute')
            trend: 趋势 ('up', 'down', 'neutral')
            
        Returns:
            KPI 卡片实体
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_numeric(value, "KPI 值")
            if not is_valid:
                logger.warning(f"数据校验警告: {msg}")
            
            # 自动判断趋势
            if trend is None and change is not None:
                if change > 0:
                    trend_enum = TrendDirection.UP
                elif change < 0:
                    trend_enum = TrendDirection.DOWN
                else:
                    trend_enum = TrendDirection.NEUTRAL
            elif trend is not None:
                try:
                    trend_enum = TrendDirection(trend.lower())
                except ValueError:
                    trend_enum = TrendDirection.NEUTRAL
            else:
                trend_enum = TrendDirection.NEUTRAL
            
            # 确定颜色和图标
            trend_color, trend_icon = self._get_trend_style(trend_enum)
            
            # 格式化值和变化
            formatted_value = self._format_kpi_value(value)
            formatted_change = self._format_change(change, change_type)
            
            return KPICard(
                label=label,
                value=value,
                formatted_value=formatted_value,
                change=change,
                change_type=change_type,
                formatted_change=formatted_change,
                trend=trend_enum,
                trend_color=trend_color,
                trend_icon=trend_icon
            )
            
        except Exception as e:
            logger.error(f"生成 KPI 卡片失败: {str(e)}", exc_info=True)
            return self._create_empty_kpi_card(label)
    
    def _determine_status(self, percentage: float, 
                          thresholds: Dict[str, Tuple[float, float]]) -> Tuple[str, str]:
        """
        确定状态和颜色
        
        Args:
            percentage: 百分比
            thresholds: 阈值区间
            
        Returns:
            (颜色, 状态) 元组
        """
        color = '#3182bd'
        status = 'normal'
        
        for name, (low, high) in thresholds.items():
            if low <= percentage < high:
                if name == 'low':
                    color = '#31a354'
                    status = '良好'
                elif name == 'medium':
                    color = '#fdae6b'
                    status = '中等'
                elif name == 'high':
                    color = '#e6550d'
                    status = '高'
                break
        
        return color, status
    
    def _get_trend_style(self, trend: TrendDirection) -> Tuple[str, str]:
        """
        获取趋势样式
        
        Args:
            trend: 趋势方向
            
        Returns:
            (颜色, 图标) 元组
        """
        if trend == TrendDirection.UP:
            return '#31a354', '↑'
        elif trend == TrendDirection.DOWN:
            return '#e6550d', '↓'
        else:
            return '#636363', '→'
    
    def _format_kpi_value(self, value: float) -> str:
        """
        格式化 KPI 值
        
        Args:
            value: 值
            
        Returns:
            格式化的字符串
        """
        try:
            abs_value = abs(value)
            if abs_value >= 1000000:
                return f"{value / 1000000:.2f}M"
            elif abs_value >= 1000:
                return f"{value / 1000:.2f}K"
            elif abs_value >= 100:
                return f"{value:.0f}"
            else:
                return f"{value:.2f}"
        except Exception:
            return str(value)
    
    def _format_change(self, change: float, change_type: str) -> str:
        """
        格式化变化值
        
        Args:
            change: 变化值
            change_type: 变化类型
            
        Returns:
            格式化的字符串
        """
        if change is None:
            return ""
        
        try:
            if change_type == 'percentage':
                return f"{change:+.2f}%"
            else:
                return f"{change:+.2f}"
        except Exception:
            return str(change)
    
    def _create_empty_gauge(self, title: str, description: str) -> ChartData:
        """
        创建空仪表板
        
        Args:
            title: 标题
            description: 描述
            
        Returns:
            空图表数据
        """
        return ChartData(
            chart_type=ChartType.GAUGE,
            title=title,
            description=description,
            datasets=[],
            categories=[],
            options={'isEmpty': True}
        )
    
    def _create_empty_kpi_card(self, label: str) -> KPICard:
        """
        创建空 KPI 卡片
        
        Args:
            label: 标签
            
        Returns:
            空 KPI 卡片
        """
        return KPICard(
            label=label,
            value=0.0,
            formatted_value="0",
            change=None,
            change_type="percentage",
            formatted_change="",
            trend=TrendDirection.NEUTRAL,
            trend_color="#636363",
            trend_icon="→"
        )


class ChartVisualizer:
    """
    图表可视化器主类
    整合各种图表可视化功能，提供统一接口
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化图表可视化器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 初始化生成器
        self.time_series_generator = TimeSeriesChartGenerator()
        self.distribution_generator = DistributionChartGenerator()
        self.comparison_generator = ComparisonChartGenerator()
        self.kpi_generator = KPIChartGenerator()
        
        # 数据校验器
        self.validator = DataValidator()
        
        # 图表缓存：{cache_key: (chart_data, timestamp)}
        self.chart_cache: Dict[str, Tuple[ChartData, datetime]] = {}
        
        # 缓存配置
        self.cache_ttl = self.config.get('cache_ttl', 300)  # 5分钟
        
        logger.info("图表可视化器初始化完成")
    
    def create_demand_trend_chart(self, time_data: List[Dict[str, Any]],
                                    chart_type: str = 'line') -> ChartData:
        """
        创建需求趋势图
        
        Args:
            time_data: 时间序列数据
            chart_type: 图表类型
            
        Returns:
            图表数据
        """
        try:
            # 解析图表类型
            try:
                ct = ChartType(chart_type)
            except ValueError:
                logger.warning(f"未知图表类型: {chart_type}，使用默认 LINE")
                ct = ChartType.LINE
            
            # 生成图表
            chart = self.time_series_generator.generate_demand_trend(
                time_data,
                chart_type=ct
            )
            
            # 缓存图表
            self._cache_chart(f"demand_trend_{datetime.now().strftime('%Y%m%d%H%M')}", chart)
            
            return chart
            
        except Exception as e:
            logger.error(f"创建需求趋势图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.LINE, "需求趋势图", f"创建失败: {str(e)}")
    
    def create_hourly_distribution_chart(self, hourly_data: Dict[int, float]) -> ChartData:
        """
        创建小时分布图
        
        Args:
            hourly_data: 小时数据字典（键为小时，值为需求量）
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(hourly_data, "小时数据")
            if not is_valid:
                return self._create_empty_chart(ChartType.BAR, "24小时需求分布", msg)
            
            # 构建数据
            hours = list(range(24))
            values = [hourly_data.get(h, 0.0) for h in hours]
            labels = [f"{h:02d}:00" for h in hours]
            
            return self.comparison_generator.generate_bar_chart(
                categories=labels,
                values=values,
                title='24小时需求分布',
                horizontal=False
            )
            
        except Exception as e:
            logger.error(f"创建小时分布图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.BAR, "24小时需求分布", f"创建失败: {str(e)}")
    
    def create_daily_comparison_chart(self, daily_data: Dict[str, Dict[str, float]]) -> ChartData:
        """
        创建日对比图
        
        Args:
            daily_data: 日数据字典
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(daily_data, "日数据")
            if not is_valid:
                return self._create_empty_chart(ChartType.BAR, "日供需对比", msg)
            
            # 提取分类和序列
            categories = list(daily_data.keys())
            
            # 构建序列数据
            series_data = {
                '需求量': [daily_data[day].get('demand', 0.0) for day in categories],
                '供给量': [daily_data[day].get('supply', 0.0) for day in categories]
            }
            
            return self.comparison_generator.generate_stacked_bar_chart(
                categories=categories,
                series_data=series_data,
                title='日供需对比'
            )
            
        except Exception as e:
            logger.error(f"创建日对比图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.BAR, "日供需对比", f"创建失败: {str(e)}")
    
    def create_supply_demand_ratio_chart(self, ratio_data: List[Dict[str, Any]]) -> ChartData:
        """
        创建供需比图表
        
        Args:
            ratio_data: 供需比数据
            
        Returns:
            图表数据
        """
        try:
            return self.time_series_generator.generate_demand_trend(
                ratio_data,
                value_field='ratio',
                title='供需比趋势',
                chart_type=ChartType.AREA
            )
            
        except Exception as e:
            logger.error(f"创建供需比图表失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.AREA, "供需比趋势", f"创建失败: {str(e)}")
    
    def create_hotspot_distribution_chart(self, hotspot_data: List[Dict[str, Any]]) -> ChartData:
        """
        创建热点分布饼图
        
        Args:
            hotspot_data: 热点数据
            
        Returns:
            图表数据
        """
        try:
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(hotspot_data, "热点数据")
            if not is_valid:
                return self._create_empty_chart(ChartType.DONUT, "热点区域分布", msg)
            
            # 提取热点名称和需求（最多10个）
            labels = [h.get('grid_id', f'热点{i+1}') for i, h in enumerate(hotspot_data[:10])]
            values = [float(h.get('total_demand', h.get('demand', 1.0))) for h in hotspot_data[:10]]
            
            return self.comparison_generator.generate_pie_chart(
                labels=labels,
                values=values,
                title='热点区域需求分布',
                donut=True
            )
            
        except Exception as e:
            logger.error(f"创建热点分布饼图失败: {str(e)}", exc_info=True)
            return self._create_empty_chart(ChartType.DONUT, "热点区域分布", f"创建失败: {str(e)}")
    
    def create_kpi_dashboard(self, kpi_data: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        创建 KPI 仪表板
        
        Args:
            kpi_data: KPI 数据字典 {KPI名称: {value, change, change_type, trend}}
            
        Returns:
            KPI 仪表板数据
        """
        try:
            dashboard = {
                'type': 'kpi_dashboard',
                'title': '关键指标仪表板',
                'kpis': [],
                'generatedAt': datetime.now().isoformat()
            }
            
            # 数据校验
            is_valid, msg = self.validator.validate_not_empty(kpi_data, "KPI 数据")
            if not is_valid:
                logger.warning(msg)
                return dashboard
            
            for kpi_name, kpi_info in kpi_data.items():
                try:
                    kpi_card = self.kpi_generator.generate_kpi_card(
                        value=float(kpi_info.get('value', 0)),
                        label=kpi_name,
                        change=kpi_info.get('change'),
                        change_type=kpi_info.get('change_type', 'percentage'),
                        trend=kpi_info.get('trend')
                    )
                    dashboard['kpis'].append(kpi_card.to_dict())
                except Exception as e:
                    logger.error(f"生成 KPI 卡片 [{kpi_name}] 失败: {str(e)}")
                    # 添加空卡片
                    empty_card = self.kpi_generator._create_empty_kpi_card(kpi_name)
                    dashboard['kpis'].append(empty_card.to_dict())
            
            return dashboard
            
        except Exception as e:
            logger.error(f"创建 KPI 仪表板失败: {str(e)}", exc_info=True)
            return {
                'type': 'kpi_dashboard',
                'title': '关键指标仪表板',
                'kpis': [],
                'generatedAt': datetime.now().isoformat(),
                'error': str(e)
            }
    
    def create_comprehensive_report(self, report_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        创建综合报告
        
        Args:
            report_data: 报告数据
            
        Returns:
            综合报告数据
        """
        try:
            report = {
                'type': 'comprehensive_report',
                'title': '出租车需求预测综合报告',
                'generatedAt': datetime.now().isoformat(),
                'sections': []
            }
            
            # KPI 概览
            if 'kpi_data' in report_data:
                report['sections'].append({
                    'type': 'kpi_overview',
                    'title': '关键指标概览',
                    'data': self.create_kpi_dashboard(report_data['kpi_data'])
                })
            
            # 需求趋势
            if 'demand_trend' in report_data:
                chart = self.create_demand_trend_chart(report_data['demand_trend'])
                report['sections'].append({
                    'type': 'chart',
                    'title': '需求趋势分析',
                    'chartData': chart.to_dict()
                })
            
            # 小时分布
            if 'hourly_distribution' in report_data:
                chart = self.create_hourly_distribution_chart(report_data['hourly_distribution'])
                report['sections'].append({
                    'type': 'chart',
                    'title': '24小时需求分布',
                    'chartData': chart.to_dict()
                })
            
            # 热点分布
            if 'hotspot_data' in report_data:
                chart = self.create_hotspot_distribution_chart(report_data['hotspot_data'])
                report['sections'].append({
                    'type': 'chart',
                    'title': '热点区域分布',
                    'chartData': chart.to_dict()
                })
            
            return report
            
        except Exception as e:
            logger.error(f"创建综合报告失败: {str(e)}", exc_info=True)
            return {
                'type': 'comprehensive_report',
                'title': '出租车需求预测综合报告',
                'generatedAt': datetime.now().isoformat(),
                'sections': [],
                'error': str(e)
            }
    
    def export_chart_config(self, chart: ChartData, format: str = 'json') -> str:
        """
        导出图表配置
        
        Args:
            chart: 图表数据
            format: 导出格式
            
        Returns:
            导出的字符串
        """
        try:
            if format == 'json':
                return json.dumps(chart.to_dict(), ensure_ascii=False, indent=2, default=str)
            elif format == 'echarts':
                return json.dumps(chart.to_echarts_format(), ensure_ascii=False, indent=2, default=str)
            else:
                return str(chart.to_dict())
        except Exception as e:
            logger.error(f"导出图表配置失败: {str(e)}")
            return json.dumps({'error': str(e)}, ensure_ascii=False)
    
    def get_cached_charts(self) -> Dict[str, ChartData]:
        """
        获取缓存的图表（自动清理过期缓存）
        
        Returns:
            缓存的图表字典
        """
        self._clean_expired_cache()
        return {key: chart for key, (chart, _) in self.chart_cache.items()}
    
    def clear_cache(self, older_than: timedelta = None) -> int:
        """
        清理缓存
        
        Args:
            older_than: 清理早于此时间的缓存，None 表示清理全部
            
        Returns:
            清理的数量
        """
        try:
            if older_than is None:
                count = len(self.chart_cache)
                self.chart_cache.clear()
                logger.info(f"清理全部缓存: {count} 项")
                return count
            
            cutoff_time = datetime.now() - older_than
            keys_to_remove = []
            
            for key, (_, timestamp) in self.chart_cache.items():
                if timestamp < cutoff_time:
                    keys_to_remove.append(key)
            
            for key in keys_to_remove:
                del self.chart_cache[key]
            
            logger.info(f"清理过期缓存: {len(keys_to_remove)} 项")
            return len(keys_to_remove)
            
        except Exception as e:
            logger.error(f"清理缓存失败: {str(e)}")
            return 0
    
    def _cache_chart(self, key: str, chart: ChartData) -> None:
        """
        缓存图表
        
        Args:
            key: 缓存键
            chart: 图表数据
        """
        try:
            self.chart_cache[key] = (chart, datetime.now())
            
            # 限制缓存大小（最多100项）
            if len(self.chart_cache) > 100:
                # 移除最早的缓存
                sorted_keys = sorted(self.chart_cache.keys(), 
                                     key=lambda k: self.chart_cache[k][1])
                for old_key in sorted_keys[:10]:
                    del self.chart_cache[old_key]
                    
        except Exception as e:
            logger.error(f"缓存图表失败: {str(e)}")
    
    def _clean_expired_cache(self) -> None:
        """
        清理过期缓存
        """
        try:
            cutoff_time = datetime.now() - timedelta(seconds=self.cache_ttl)
            keys_to_remove = []
            
            for key, (_, timestamp) in self.chart_cache.items():
                if timestamp < cutoff_time:
                    keys_to_remove.append(key)
            
            for key in keys_to_remove:
                del self.chart_cache[key]
                
            if keys_to_remove:
                logger.debug(f"自动清理过期缓存: {len(keys_to_remove)} 项")
                
        except Exception as e:
            logger.error(f"自动清理缓存失败: {str(e)}")
    
    def _create_empty_chart(self, chart_type: ChartType, title: str, 
                            description: str = "") -> ChartData:
        """
        创建空图表
        
        Args:
            chart_type: 图表类型
            title: 标题
            description: 描述
            
        Returns:
            空图表数据
        """
        return ChartData(
            chart_type=chart_type,
            title=title,
            description=description or "无数据",
            datasets=[],
            categories=[],
            options={'isEmpty': True}
        )


def create_chart_visualizer(config: Dict[str, Any] = None) -> ChartVisualizer:
    """
    工厂函数：创建图表可视化器
    
    Args:
        config: 配置字典
        
    Returns:
        图表可视化器实例
    """
    return ChartVisualizer(config)
