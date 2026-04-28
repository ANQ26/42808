"""
图表可视化模块
提供多种图表类型的数据可视化功能，支持时间序列、分布、对比等分析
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


@dataclass
class ChartData:
    """
    图表数据类
    """
    chart_type: ChartType
    title: str
    description: str = ""
    datasets: List[Dict[str, Any]] = None
    categories: List[Any] = None
    options: Dict[str, Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'chart_type': self.chart_type.value,
            'title': self.title,
            'description': self.description,
            'datasets': self.datasets or [],
            'categories': self.categories or [],
            'options': self.options or {},
            'generated_at': datetime.now().isoformat()
        }


class TimeSeriesChartGenerator:
    """
    时间序列图表生成器
    """
    
    def __init__(self):
        """
        初始化时间序列图表生成器
        """
        logger.info("时间序列图表生成器初始化")
    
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
        if not time_data:
            return ChartData(
                chart_type=chart_type,
                title=title,
                description="无数据",
                datasets=[],
                categories=[]
            )
        
        # 按时间排序
        sorted_data = sorted(time_data, key=lambda x: x.get(time_field, datetime.min))
        
        # 提取时间和值
        categories = []
        values = []
        
        for item in sorted_data:
            time_val = item.get(time_field)
            if isinstance(time_val, datetime):
                categories.append(time_val.strftime('%Y-%m-%d %H:%M'))
            else:
                categories.append(str(time_val))
            
            values.append(item.get(value_field, 0))
        
        # 计算统计信息
        import numpy as np
        values_arr = np.array(values)
        
        stats = {
            'min': float(np.min(values_arr)),
            'max': float(np.max(values_arr)),
            'mean': float(np.mean(values_arr)),
            'median': float(np.median(values_arr)),
            'std': float(np.std(values_arr))
        }
        
        # 生成数据集
        datasets = [{
            'label': '需求量',
            'data': values,
            'borderColor': '#3182bd',
            'backgroundColor': 'rgba(49, 130, 189, 0.1)',
            'fill': chart_type == ChartType.AREA,
            'tension': 0.4,
            'pointRadius': 3,
            'pointHoverRadius': 5
        }]
        
        return ChartData(
            chart_type=chart_type,
            title=title,
            description=f"数据点数量: {len(values)}, 平均值: {stats['mean']:.2f}",
            datasets=datasets,
            categories=categories,
            options={
                'statistics': stats,
                'scales': {
                    'x': {
                        'type': 'category' if chart_type in [ChartType.LINE, ChartType.AREA] else 'time',
                        'title': '时间'
                    },
                    'y': {
                        'type': 'value',
                        'title': '需求量'
                    }
                },
                'plugins': {
                    'legend': {
                        'display': True,
                        'position': 'top'
                    },
                    'tooltip': {
                        'mode': 'index',
                        'intersect': False
                    }
                },
                'interaction': {
                    'mode': 'nearest',
                    'axis': 'x',
                    'intersect': False
                }
            }
        )
    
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
        if not series_data:
            return ChartData(
                chart_type=ChartType.LINE,
                title=title,
                description="无数据",
                datasets=[],
                categories=[]
            )
        
        # 颜色方案
        colors = [
            '#3182bd', '#e6550d', '#31a354', '#756bb1',
            '#636363', '#c994c7', '#fd8d3c', '#41b6c4'
        ]
        
        # 收集所有时间点
        all_times = set()
        for series_name, data in series_data.items():
            for item in data:
                time_val = item.get(time_field)
                if isinstance(time_val, datetime):
                    all_times.add(time_val.strftime('%Y-%m-%d %H:%M'))
                else:
                    all_times.add(str(time_val))
        
        categories = sorted(all_times)
        
        # 生成数据集
        datasets = []
        for idx, (series_name, data) in enumerate(series_data.items()):
            # 创建值映射
            value_map = {}
            for item in data:
                time_val = item.get(time_field)
                if isinstance(time_val, datetime):
                    time_key = time_val.strftime('%Y-%m-%d %H:%M')
                else:
                    time_key = str(time_val)
                value_map[time_key] = item.get(value_field, 0)
            
            # 按分类顺序生成数据
            values = [value_map.get(cat, 0) for cat in categories]
            
            color = colors[idx % len(colors)]
            
            datasets.append({
                'label': series_name,
                'data': values,
                'borderColor': color,
                'backgroundColor': color,
                'fill': False,
                'tension': 0.4,
                'borderWidth': 2
            })
        
        return ChartData(
            chart_type=ChartType.LINE,
            title=title,
            description=f"序列数量: {len(series_data)}, 时间点数量: {len(categories)}",
            datasets=datasets,
            categories=categories,
            options={
                'scales': {
                    'x': {
                        'type': 'category',
                        'title': '时间'
                    },
                    'y': {
                        'type': 'value',
                        'title': '值'
                    }
                },
                'plugins': {
                    'legend': {
                        'display': True,
                        'position': 'top'
                    }
                }
            }
        )


class DistributionChartGenerator:
    """
    分布图生成器
    """
    
    def __init__(self):
        """
        初始化分布图生成器
        """
        logger.info("分布图生成器初始化")
    
    def generate_histogram(self, data: List[float],
                           bins: int = 10,
                           title: str = '数据分布直方图') -> ChartData:
        """
        生成直方图
        
        Args:
            data: 数据列表
            bins: 分箱数量
            title: 图表标题
            
        Returns:
            图表数据
        """
        if not data:
            return ChartData(
                chart_type=ChartType.HISTOGRAM,
                title=title,
                description="无数据",
                datasets=[],
                categories=[]
            )
        
        import numpy as np
        
        # 计算直方图
        data_arr = np.array(data)
        counts, bin_edges = np.histogram(data_arr, bins=bins)
        
        # 生成分类标签
        categories = []
        for i in range(len(bin_edges) - 1):
            categories.append(f"{bin_edges[i]:.2f} - {bin_edges[i+1]:.2f}")
        
        # 统计信息
        stats = {
            'min': float(np.min(data_arr)),
            'max': float(np.max(data_arr)),
            'mean': float(np.mean(data_arr)),
            'median': float(np.median(data_arr)),
            'std': float(np.std(data_arr))
        }
        
        datasets = [{
            'label': '频数',
            'data': counts.tolist(),
            'backgroundColor': 'rgba(49, 130, 189, 0.7)',
            'borderColor': '#3182bd',
            'borderWidth': 1
        }]
        
        return ChartData(
            chart_type=ChartType.BAR,
            title=title,
            description=f"样本数量: {len(data)}, 均值: {stats['mean']:.2f}, 标准差: {stats['std']:.2f}",
            datasets=datasets,
            categories=categories,
            options={
                'statistics': stats,
                'scales': {
                    'x': {
                        'type': 'category',
                        'title': '数值区间'
                    },
                    'y': {
                        'type': 'value',
                        'title': '频数'
                    }
                }
            }
        )
    
    def generate_boxplot(self, groups_data: Dict[str, List[float]],
                          title: str = '箱线图分析') -> ChartData:
        """
        生成箱线图
        
        Args:
            groups_data: 分组数据字典
            title: 图表标题
            
        Returns:
            图表数据
        """
        if not groups_data:
            return ChartData(
                chart_type=ChartType.BOXPLOT,
                title=title,
                description="无数据",
                datasets=[],
                categories=[]
            )
        
        import numpy as np
        
        # 计算每个组的统计值
        categories = list(groups_data.keys())
        datasets_data = []
        
        for group_name, data in groups_data.items():
            if not data:
                continue
            
            data_arr = np.array(data)
            
            # 计算四分位数
            q1 = np.percentile(data_arr, 25)
            median = np.percentile(data_arr, 50)
            q3 = np.percentile(data_arr, 75)
            
            # 计算须的范围
            iqr = q3 - q1
            lower_whisker = q1 - 1.5 * iqr
            upper_whisker = q3 + 1.5 * iqr
            
            # 限制在数据范围内
            lower_whisker = max(lower_whisker, np.min(data_arr))
            upper_whisker = min(upper_whisker, np.max(data_arr))
            
            # 找出异常值
            outliers = data_arr[(data_arr < lower_whisker) | (data_arr > upper_whisker)].tolist()
            
            datasets_data.append({
                'label': group_name,
                'data': [{
                    'min': float(np.min(data_arr)),
                    'q1': float(q1),
                    'median': float(median),
                    'q3': float(q3),
                    'max': float(np.max(data_arr)),
                    'lowerWhisker': float(lower_whisker),
                    'upperWhisker': float(upper_whisker),
                    'outliers': outliers
                }]
            })
        
        datasets = [{
            'label': '分布',
            'data': [d['data'][0] for d in datasets_data],
            'backgroundColor': 'rgba(49, 130, 189, 0.7)',
            'borderColor': '#3182bd'
        }]
        
        return ChartData(
            chart_type=ChartType.BOXPLOT,
            title=title,
            description=f"分组数量: {len(groups_data)}",
            datasets=datasets,
            categories=categories,
            options={
                'scales': {
                    'x': {
                        'type': 'category',
                        'title': '分组'
                    },
                    'y': {
                        'type': 'value',
                        'title': '值'
                    }
                }
            }
        )


class ComparisonChartGenerator:
    """
    对比图生成器
    """
    
    def __init__(self):
        """
        初始化对比图生成器
        """
        logger.info("对比图生成器初始化")
    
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
        if not categories or not values:
            return ChartData(
                chart_type=ChartType.BAR if not horizontal else ChartType.HORIZONTAL_BAR,
                title=title,
                description="无数据",
                datasets=[],
                categories=[]
            )
        
        # 颜色方案
        colors = [
            '#3182bd', '#6baed6', '#9ecae1', '#c6dbef',
            '#e6550d', '#fd8d3c', '#fdae6b', '#fdd0a2',
            '#31a354', '#74c476', '#a1d99b', '#c7e9c0'
        ]
        
        datasets = [{
            'label': labels[0] if labels else '数值',
            'data': values,
            'backgroundColor': [colors[i % len(colors)] for i in range(len(values))],
            'borderColor': [colors[i % len(colors)] for i in range(len(values))],
            'borderWidth': 1
        }]
        
        chart_type = ChartType.HORIZONTAL_BAR if horizontal else ChartType.BAR
        
        return ChartData(
            chart_type=chart_type,
            title=title,
            description=f"数据项数量: {len(categories)}",
            datasets=datasets,
            categories=categories,
            options={
                'indexAxis': 'y' if horizontal else 'x',
                'scales': {
                    'x': {
                        'type': 'value' if horizontal else 'category',
                        'title': '值' if horizontal else '分类'
                    },
                    'y': {
                        'type': 'category' if horizontal else 'value',
                        'title': '分类' if horizontal else '值'
                    }
                },
                'plugins': {
                    'legend': {
                        'display': False
                    }
                }
            }
        )
    
    def generate_stacked_bar_chart(self, categories: List[str],
                                    series_data: Dict[str, List[float]],
                                    title: str = '堆叠柱状图') -> ChartData:
        """
        生成堆叠柱状图
        
        Args:
            categories: 分类列表
            series_data: 序列数据
            title: 图表标题
            
        Returns:
            图表数据
        """
        if not categories or not series_data:
            return ChartData(
                chart_type=ChartType.BAR,
                title=title,
                description="无数据",
                datasets=[],
                categories=[]
            )
        
        colors = [
            '#3182bd', '#e6550d', '#31a354', '#756bb1',
            '#636363', '#c994c7', '#fd8d3c', '#41b6c4'
        ]
        
        datasets = []
        for idx, (series_name, values) in enumerate(series_data.items()):
            color = colors[idx % len(colors)]
            
            datasets.append({
                'label': series_name,
                'data': values,
                'backgroundColor': color,
                'borderColor': color,
                'stack': 'stack1'
            })
        
        return ChartData(
            chart_type=ChartType.BAR,
            title=title,
            description=f"分类数量: {len(categories)}, 序列数量: {len(series_data)}",
            datasets=datasets,
            categories=categories,
            options={
                'scales': {
                    'x': {
                        'type': 'category',
                        'title': '分类',
                        'stacked': True
                    },
                    'y': {
                        'type': 'value',
                        'title': '值',
                        'stacked': True
                    }
                },
                'plugins': {
                    'legend': {
                        'display': True,
                        'position': 'top'
                    }
                }
            }
        )
    
    def generate_pie_chart(self, labels: List[str],
                           values: List[float],
                           title: str = '饼图分析',
                           donut: bool = False) -> ChartData:
        """
        生成饼图
        
        Args:
            labels: 标签列表
            values: 值列表
            title: 图表标题
            donut: 是否环形图
            
        Returns:
            图表数据
        """
        if not labels or not values:
            return ChartData(
                chart_type=ChartType.DONUT if donut else ChartType.PIE,
                title=title,
                description="无数据",
                datasets=[],
                categories=labels
            )
        
        colors = [
            '#3182bd', '#6baed6', '#9ecae1', '#c6dbef', '#e6550d',
            '#fd8d3c', '#fdae6b', '#fdd0a2', '#31a354', '#74c476',
            '#a1d99b', '#c7e9c0', '#756bb1', '#9e9ac8', '#bcbddc'
        ]
        
        # 计算百分比
        total = sum(values)
        percentages = [v / total * 100 if total > 0 else 0 for v in values]
        
        datasets = [{
            'data': values,
            'backgroundColor': [colors[i % len(colors)] for i in range(len(values))],
            'borderColor': '#ffffff',
            'borderWidth': 2,
            'hoverOffset': 4
        }]
        
        chart_type = ChartType.DONUT if donut else ChartType.PIE
        
        return ChartData(
            chart_type=chart_type,
            title=title,
            description=f"总数值: {total:.2f}, 分类数量: {len(labels)}",
            datasets=datasets,
            categories=labels,
            options={
                'percentages': percentages,
                'plugins': {
                    'legend': {
                        'display': True,
                        'position': 'right'
                    },
                    'tooltip': {
                        'callbacks': {
                            'label': '百分比: {0}%'
                        }
                    }
                },
                'cutout': '60%' if donut else '0%'
            }
        )


class KPIChartGenerator:
    """
    KPI 图表生成器
    """
    
    def __init__(self):
        """
        初始化 KPI 图表生成器
        """
        logger.info("KPI 图表生成器初始化")
    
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
            thresholds: 阈值区间
            
        Returns:
            图表数据
        """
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
        
        # 确定颜色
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
        
        return ChartData(
            chart_type=ChartType.GAUGE,
            title=title,
            description=f"当前值: {value}, 范围: [{min_value}, {max_value}]",
            datasets=datasets,
            categories=[],
            options={
                'value': value,
                'min': min_value,
                'max': max_value,
                'percentage': percentage,
                'color': color,
                'status': status,
                'thresholds': thresholds
            }
        )
    
    def generate_kpi_card(self, value: float,
                          label: str,
                          change: float = None,
                          change_type: str = 'percentage',
                          trend: str = None) -> Dict[str, Any]:
        """
        生成 KPI 卡片数据
        
        Args:
            value: 当前值
            label: 标签
            change: 变化值
            change_type: 变化类型 ('percentage' 或 'absolute')
            trend: 趋势 ('up', 'down', 'neutral')
            
        Returns:
            KPI 卡片数据
        """
        # 自动判断趋势
        if trend is None and change is not None:
            trend = 'up' if change > 0 else 'down' if change < 0 else 'neutral'
        
        # 确定颜色
        if trend == 'up':
            trend_color = '#31a354'
            trend_icon = '↑'
        elif trend == 'down':
            trend_color = '#e6550d'
            trend_icon = '↓'
        else:
            trend_color = '#636363'
            trend_icon = '→'
        
        return {
            'type': 'kpi_card',
            'label': label,
            'value': value,
            'formatted_value': self._format_kpi_value(value),
            'change': change,
            'change_type': change_type,
            'formatted_change': self._format_change(change, change_type),
            'trend': trend,
            'trend_color': trend_color,
            'trend_icon': trend_icon,
            'generated_at': datetime.now().isoformat()
        }
    
    def _format_kpi_value(self, value: float) -> str:
        """
        格式化 KPI 值
        
        Args:
            value: 值
            
        Returns:
            格式化的字符串
        """
        if abs(value) >= 1000000:
            return f"{value / 1000000:.2f}M"
        elif abs(value) >= 1000:
            return f"{value / 1000:.2f}K"
        elif abs(value) >= 100:
            return f"{value:.0f}"
        else:
            return f"{value:.2f}"
    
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
        
        if change_type == 'percentage':
            return f"{change:+.2f}%"
        else:
            return f"{change:+.2f}"


class ChartVisualizer:
    """
    图表可视化器主类
    整合各种图表可视化功能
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
        
        # 图表缓存
        self.chart_cache: Dict[str, ChartData] = {}
        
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
        ct = ChartType(chart_type) if chart_type in [t.value for t in ChartType] else ChartType.LINE
        
        chart = self.time_series_generator.generate_demand_trend(
            time_data,
            chart_type=ct
        )
        
        # 缓存图表
        cache_key = f"demand_trend_{datetime.now().strftime('%Y%m%d%H%M')}"
        self.chart_cache[cache_key] = chart
        
        return chart
    
    def create_hourly_distribution_chart(self, hourly_data: Dict[int, float]) -> ChartData:
        """
        创建小时分布图
        
        Args:
            hourly_data: 小时数据字典（键为小时，值为需求量）
            
        Returns:
            图表数据
        """
        hours = list(range(24))
        values = [hourly_data.get(h, 0) for h in hours]
        labels = [f"{h:02d}:00" for h in hours]
        
        return self.comparison_generator.generate_bar_chart(
            categories=labels,
            values=values,
            title='24小时需求分布',
            horizontal=False
        )
    
    def create_daily_comparison_chart(self, daily_data: Dict[str, Dict[str, float]]) -> ChartData:
        """
        创建日对比图
        
        Args:
            daily_data: 日数据字典
            
        Returns:
            图表数据
        """
        # 提取分类和序列
        categories = list(daily_data.keys())
        
        # 假设每个日期有 'demand' 和 'supply' 两个序列
        series_data = {
            '需求量': [daily_data[day].get('demand', 0) for day in categories],
            '供给量': [daily_data[day].get('supply', 0) for day in categories]
        }
        
        return self.comparison_generator.generate_stacked_bar_chart(
            categories=categories,
            series_data=series_data,
            title='日供需对比'
        )
    
    def create_supply_demand_ratio_chart(self, ratio_data: List[Dict[str, Any]]) -> ChartData:
        """
        创建供需比图表
        
        Args:
            ratio_data: 供需比数据
            
        Returns:
            图表数据
        """
        return self.time_series_generator.generate_demand_trend(
            ratio_data,
            value_field='ratio',
            title='供需比趋势',
            chart_type=ChartType.AREA
        )
    
    def create_hotspot_distribution_chart(self, hotspot_data: List[Dict[str, Any]]) -> ChartData:
        """
        创建热点分布饼图
        
        Args:
            hotspot_data: 热点数据
            
        Returns:
            图表数据
        """
        if not hotspot_data:
            return ChartData(
                chart_type=ChartType.PIE,
                title='热点区域分布',
                description='无数据',
                datasets=[],
                categories=[]
            )
        
        # 提取热点名称和需求
        labels = [h.get('grid_id', f'热点{i+1}') for i, h in enumerate(hotspot_data[:10])]
        values = [h.get('total_demand', h.get('demand', 1)) for h in hotspot_data[:10]]
        
        return self.comparison_generator.generate_pie_chart(
            labels=labels,
            values=values,
            title='热点区域需求分布',
            donut=True
        )
    
    def create_kpi_dashboard(self, kpi_data: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        创建 KPI 仪表板
        
        Args:
            kpi_data: KPI 数据字典
            
        Returns:
            KPI 仪表板数据
        """
        dashboard = {
            'type': 'kpi_dashboard',
            'title': '关键指标仪表板',
            'kpis': [],
            'generated_at': datetime.now().isoformat()
        }
        
        for kpi_name, kpi_info in kpi_data.items():
            kpi_card = self.kpi_generator.generate_kpi_card(
                value=kpi_info.get('value', 0),
                label=kpi_name,
                change=kpi_info.get('change'),
                change_type=kpi_info.get('change_type', 'percentage'),
                trend=kpi_info.get('trend')
            )
            dashboard['kpis'].append(kpi_card)
        
        return dashboard
    
    def create_comprehensive_report(self, report_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        创建综合报告
        
        Args:
            report_data: 报告数据
            
        Returns:
            综合报告数据
        """
        report = {
            'type': 'comprehensive_report',
            'title': '出租车需求预测综合报告',
            'generated_at': datetime.now().isoformat(),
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
                'chart_data': chart.to_dict()
            })
        
        # 小时分布
        if 'hourly_distribution' in report_data:
            chart = self.create_hourly_distribution_chart(report_data['hourly_distribution'])
            report['sections'].append({
                'type': 'chart',
                'title': '24小时需求分布',
                'chart_data': chart.to_dict()
            })
        
        # 热点分布
        if 'hotspot_data' in report_data:
            chart = self.create_hotspot_distribution_chart(report_data['hotspot_data'])
            report['sections'].append({
                'type': 'chart',
                'title': '热点区域分布',
                'chart_data': chart.to_dict()
            })
        
        return report
    
    def export_chart_config(self, chart: ChartData, format: str = 'json') -> str:
        """
        导出图表配置
        
        Args:
            chart: 图表数据
            format: 导出格式
            
        Returns:
            导出的字符串
        """
        if format == 'json':
            return json.dumps(chart.to_dict(), ensure_ascii=False, indent=2)
        else:
            return str(chart.to_dict())
    
    def get_cached_charts(self) -> Dict[str, ChartData]:
        """
        获取缓存的图表
        
        Returns:
            缓存的图表字典
        """
        return self.chart_cache.copy()
    
    def clear_cache(self, older_than: timedelta = None) -> int:
        """
        清理缓存
        
        Args:
            older_than: 清理早于此时间的缓存
            
        Returns:
            清理的数量
        """
        if older_than is None:
            count = len(self.chart_cache)
            self.chart_cache.clear()
            return count
        
        cutoff_time = datetime.now() - older_than
        keys_to_remove = []
        
        for key in self.chart_cache:
            # 从 key 中提取时间
            # 假设 key 格式为 "name_YYYYMMDDHHMM"
            try:
                time_str = key.split('_')[-1]
                chart_time = datetime.strptime(time_str, '%Y%m%d%H%M')
                if chart_time < cutoff_time:
                    keys_to_remove.append(key)
            except:
                pass
        
        for key in keys_to_remove:
            del self.chart_cache[key]
        
        return len(keys_to_remove)


def create_chart_visualizer(config: Dict[str, Any] = None) -> ChartVisualizer:
    """
    工厂函数：创建图表可视化器
    
    Args:
        config: 配置字典
        
    Returns:
        图表可视化器实例
    """
    return ChartVisualizer(config)
