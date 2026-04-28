"""
HDFS 数据存储管理器
负责基于 HDFS 的多源异构数据存储管理
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class HDFSManager:
    """
    HDFS 数据存储管理器
    提供 HDFS 数据的读写、管理、分区等功能
    """
    
    def __init__(self, config_path: str = None):
        """
        初始化 HDFS 管理器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        self.hdfs_client = self._init_hdfs_client()
        
        logger.info("HDFS 管理器初始化完成")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            配置字典
        """
        default_config = {
            'hadoop': {
                'hdfs': {
                    'namenode': {
                        'host': 'localhost',
                        'port': 9000,
                        'rpc_port': 8020
                    },
                    'replication_factor': 3,
                    'block_size': 134217728
                }
            },
            'data_storage': {
                'hdfs_paths': {
                    'raw': {},
                    'processed': {},
                    'models': {}
                }
            }
        }
        
        if config_path and os.path.exists(config_path):
            try:
                import yaml
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                    # 合并配置
                    default_config.update(config)
                logger.info(f"加载配置文件: {config_path}")
            except Exception as e:
                logger.error(f"加载配置文件失败: {e}")
        
        return default_config
    
    def _init_hdfs_client(self):
        """
        初始化 HDFS 客户端
        
        Returns:
            HDFS 客户端对象
        """
        hdfs_config = self.config['hadoop']['hdfs']
        namenode = hdfs_config['namenode']
        
        try:
            # 尝试导入 hdfs 库
            from hdfs import InsecureClient
            
            # 创建 HDFS 客户端
            client = InsecureClient(
                f"http://{namenode['host']}:50070",
                user='hadoop'
            )
            
            # 测试连接
            client.list('/')
            logger.info(f"HDFS 连接成功: {namenode['host']}:{namenode['port']}")
            return client
            
        except ImportError:
            logger.warning("hdfs 库未安装，使用模拟客户端")
            return MockHDFSClient()
        except Exception as e:
            logger.warning(f"HDFS 连接失败，使用模拟客户端: {e}")
            return MockHDFSClient()
    
    def write_data(self, data: Any, hdfs_path: str, data_format: str = 'csv', 
                   compression: str = None, partition_by: List[str] = None) -> bool:
        """
        写入数据到 HDFS
        
        Args:
            data: 要写入的数据
            hdfs_path: HDFS 路径
            data_format: 数据格式 (csv, json, parquet, avro)
            compression: 压缩方式 (snappy, gzip, lzo, 无压缩为 None)
            partition_by: 分区字段列表
            
        Returns:
            写入是否成功
        """
        try:
            # 确保路径存在
            self._ensure_path_exists(hdfs_path)
            
            # 生成文件名
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"data_{timestamp}.{data_format}"
            if compression:
                filename += f".{compression}"
            
            full_path = f"{hdfs_path}/{filename}"
            
            # 根据数据格式写入
            if data_format == 'csv':
                self._write_csv(data, full_path, compression)
            elif data_format == 'json':
                self._write_json(data, full_path, compression)
            elif data_format == 'parquet':
                self._write_parquet(data, full_path, compression)
            elif data_format == 'avro':
                self._write_avro(data, full_path, compression)
            else:
                raise ValueError(f"不支持的数据格式: {data_format}")
            
            logger.info(f"数据写入成功: {full_path}")
            return True
            
        except Exception as e:
            logger.error(f"写入数据到 HDFS 失败: {e}")
            return False
    
    def read_data(self, hdfs_path: str, data_format: str = 'csv', 
                  start_time: datetime = None, end_time: datetime = None) -> Any:
        """
        从 HDFS 读取数据
        
        Args:
            hdfs_path: HDFS 路径
            data_format: 数据格式
            start_time: 开始时间（用于时间范围过滤）
            end_time: 结束时间（用于时间范围过滤）
            
        Returns:
            读取的数据
        """
        try:
            # 列出路径下的文件
            files = self.hdfs_client.list(hdfs_path, status=True)
            
            # 根据时间过滤文件
            filtered_files = self._filter_files_by_time(files, start_time, end_time)
            
            # 读取数据
            all_data = []
            for file_info in filtered_files:
                file_path = f"{hdfs_path}/{file_info['pathSuffix']}"
                
                # 根据数据格式读取
                if data_format == 'csv':
                    data = self._read_csv(file_path)
                elif data_format == 'json':
                    data = self._read_json(file_path)
                elif data_format == 'parquet':
                    data = self._read_parquet(file_path)
                elif data_format == 'avro':
                    data = self._read_avro(file_path)
                else:
                    raise ValueError(f"不支持的数据格式: {data_format}")
                
                all_data.extend(data)
            
            logger.info(f"从 {hdfs_path} 读取了 {len(all_data)} 条记录")
            return all_data
            
        except Exception as e:
            logger.error(f"从 HDFS 读取数据失败: {e}")
            return []
    
    def _write_csv(self, data: Any, hdfs_path: str, compression: str = None) -> None:
        """
        写入 CSV 格式数据
        
        Args:
            data: 数据
            hdfs_path: HDFS 路径
            compression: 压缩方式
        """
        import csv
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # 写入表头
        if data and len(data) > 0:
            headers = list(data[0].keys()) if isinstance(data[0], dict) else data[0]
            writer.writerow(headers)
            
            # 写入数据行
            for row in data:
                if isinstance(row, dict):
                    writer.writerow([row.get(h, '') for h in headers])
                else:
                    writer.writerow(row)
        
        # 写入到 HDFS
        csv_content = output.getvalue().encode('utf-8')
        
        if compression:
            csv_content = self._compress_data(csv_content, compression)
        
        with self.hdfs_client.write(hdfs_path, overwrite=True) as writer:
            writer.write(csv_content)
    
    def _write_json(self, data: Any, hdfs_path: str, compression: str = None) -> None:
        """
        写入 JSON 格式数据
        
        Args:
            data: 数据
            hdfs_path: HDFS 路径
            compression: 压缩方式
        """
        json_content = json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8')
        
        if compression:
            json_content = self._compress_data(json_content, compression)
        
        with self.hdfs_client.write(hdfs_path, overwrite=True) as writer:
            writer.write(json_content)
    
    def _write_parquet(self, data: Any, hdfs_path: str, compression: str = None) -> None:
        """
        写入 Parquet 格式数据
        
        Args:
            data: 数据
            hdfs_path: HDFS 路径
            compression: 压缩方式
        """
        try:
            import pandas as pd
            import pyarrow as pa
            import pyarrow.parquet as pq
            import io
            
            # 转换为 DataFrame
            df = pd.DataFrame(data)
            
            # 转换为 PyArrow 表
            table = pa.Table.from_pandas(df)
            
            # 写入到内存缓冲区
            buffer = io.BytesIO()
            pq.write_table(table, buffer, compression=compression or 'snappy')
            
            # 写入到 HDFS
            buffer.seek(0)
            with self.hdfs_client.write(hdfs_path, overwrite=True) as writer:
                writer.write(buffer.read())
                
        except ImportError:
            logger.warning("pandas 或 pyarrow 未安装，无法写入 Parquet 格式")
            # 降级为 JSON 格式
            self._write_json(data, hdfs_path + '.json', compression)
    
    def _write_avro(self, data: Any, hdfs_path: str, compression: str = None) -> None:
        """
        写入 Avro 格式数据
        
        Args:
            data: 数据
            hdfs_path: HDFS 路径
            compression: 压缩方式
        """
        try:
            import avro.io
            import avro.datafile
            import io
            
            # 生成 Avro 模式
            schema = self._generate_avro_schema(data)
            
            # 写入 Avro 文件
            buffer = io.BytesIO()
            writer = avro.datafile.DataFileWriter(
                buffer,
                avro.io.DatumWriter(),
                schema,
                codec=compression or 'deflate'
            )
            
            for record in data:
                writer.append(record)
            
            writer.flush()
            buffer.seek(0)
            
            # 写入到 HDFS
            with self.hdfs_client.write(hdfs_path, overwrite=True) as hdfs_writer:
                hdfs_writer.write(buffer.read())
                
        except ImportError:
            logger.warning("avro 库未安装，无法写入 Avro 格式")
            # 降级为 JSON 格式
            self._write_json(data, hdfs_path + '.json', compression)
    
    def _read_csv(self, hdfs_path: str) -> List[Dict[str, Any]]:
        """
        读取 CSV 格式数据
        
        Args:
            hdfs_path: HDFS 路径
            
        Returns:
            数据列表
        """
        import csv
        import io
        
        with self.hdfs_client.read(hdfs_path) as reader:
            content = reader.read()
            
            # 检查是否需要解压
            if hdfs_path.endswith('.gz'):
                import gzip
                content = gzip.decompress(content)
            elif hdfs_path.endswith('.snappy'):
                try:
                    import snappy
                    content = snappy.decompress(content)
                except ImportError:
                    logger.warning("snappy 库未安装，无法解压 snappy 文件")
                    return []
            
            # 解析 CSV
            csv_content = content.decode('utf-8')
            csv_file = io.StringIO(csv_content)
            reader = csv.DictReader(csv_file)
            
            return list(reader)
    
    def _read_json(self, hdfs_path: str) -> List[Dict[str, Any]]:
        """
        读取 JSON 格式数据
        
        Args:
            hdfs_path: HDFS 路径
            
        Returns:
            数据列表
        """
        with self.hdfs_client.read(hdfs_path) as reader:
            content = reader.read()
            
            # 检查是否需要解压
            if hdfs_path.endswith('.gz'):
                import gzip
                content = gzip.decompress(content)
            elif hdfs_path.endswith('.snappy'):
                try:
                    import snappy
                    content = snappy.decompress(content)
                except ImportError:
                    logger.warning("snappy 库未安装，无法解压 snappy 文件")
                    return []
            
            # 解析 JSON
            json_content = content.decode('utf-8')
            data = json.loads(json_content)
            
            return data if isinstance(data, list) else [data]
    
    def _read_parquet(self, hdfs_path: str) -> List[Dict[str, Any]]:
        """
        读取 Parquet 格式数据
        
        Args:
            hdfs_path: HDFS 路径
            
        Returns:
            数据列表
        """
        try:
            import pandas as pd
            import pyarrow.parquet as pq
            import io
            
            with self.hdfs_client.read(hdfs_path) as reader:
                content = reader.read()
                buffer = io.BytesIO(content)
                
                # 读取 Parquet 文件
                table = pq.read_table(buffer)
                df = table.to_pandas()
                
                return df.to_dict('records')
                
        except ImportError:
            logger.warning("pandas 或 pyarrow 未安装，无法读取 Parquet 格式")
            return []
    
    def _read_avro(self, hdfs_path: str) -> List[Dict[str, Any]]:
        """
        读取 Avro 格式数据
        
        Args:
            hdfs_path: HDFS 路径
            
        Returns:
            数据列表
        """
        try:
            import avro.io
            import avro.datafile
            import io
            
            with self.hdfs_client.read(hdfs_path) as reader:
                content = reader.read()
                buffer = io.BytesIO(content)
                
                # 读取 Avro 文件
                reader = avro.datafile.DataFileReader(buffer, avro.io.DatumReader())
                
                return list(reader)
                
        except ImportError:
            logger.warning("avro 库未安装，无法读取 Avro 格式")
            return []
    
    def _compress_data(self, data: bytes, compression: str) -> bytes:
        """
        压缩数据
        
        Args:
            data: 原始数据
            compression: 压缩方式
            
        Returns:
            压缩后的数据
        """
        if compression == 'gzip':
            import gzip
            return gzip.compress(data)
        elif compression == 'snappy':
            try:
                import snappy
                return snappy.compress(data)
            except ImportError:
                logger.warning("snappy 库未安装，跳过压缩")
                return data
        else:
            return data
    
    def _ensure_path_exists(self, hdfs_path: str) -> None:
        """
        确保 HDFS 路径存在
        
        Args:
            hdfs_path: HDFS 路径
        """
        if not self.hdfs_client.status(hdfs_path, strict=False):
            self.hdfs_client.makedirs(hdfs_path)
            logger.info(f"创建 HDFS 路径: {hdfs_path}")
    
    def _filter_files_by_time(self, files: List[Dict], 
                               start_time: datetime = None, 
                               end_time: datetime = None) -> List[Dict]:
        """
        根据时间过滤文件
        
        Args:
            files: 文件列表
            start_time: 开始时间
            end_time: 结束时间
            
        Returns:
            过滤后的文件列表
        """
        if not start_time and not end_time:
            return files
        
        filtered = []
        for file_info in files:
            # 获取文件修改时间
            mod_time = file_info.get('modificationTime', 0) / 1000  # 转换为秒
            file_time = datetime.fromtimestamp(mod_time)
            
            # 检查时间范围
            if start_time and file_time < start_time:
                continue
            if end_time and file_time > end_time:
                continue
            
            filtered.append(file_info)
        
        return filtered
    
    def _generate_avro_schema(self, data: List[Dict]) -> Any:
        """
        生成 Avro 模式
        
        Args:
            data: 数据列表
            
        Returns:
            Avro 模式对象
        """
        import avro.schema
        
        if not data:
            # 空数据的默认模式
            schema_json = {
                "type": "record",
                "name": "DefaultRecord",
                "fields": []
            }
        else:
            # 根据第一条数据生成模式
            sample = data[0]
            fields = []
            
            for key, value in sample.items():
                # 推断字段类型
                field_type = self._infer_avro_type(value)
                fields.append({
                    "name": key,
                    "type": ["null", field_type],
                    "default": None
                })
            
            schema_json = {
                "type": "record",
                "name": "TaxiDataRecord",
                "fields": fields
            }
        
        return avro.schema.parse(json.dumps(schema_json))
    
    def _infer_avro_type(self, value: Any) -> str:
        """
        推断 Avro 类型
        
        Args:
            value: 数据值
            
        Returns:
            Avro 类型字符串
        """
        if isinstance(value, bool):
            return "boolean"
        elif isinstance(value, int):
            return "long"
        elif isinstance(value, float):
            return "double"
        elif isinstance(value, str):
            return "string"
        elif isinstance(value, bytes):
            return "bytes"
        else:
            return "string"
    
    def get_file_status(self, hdfs_path: str) -> Dict[str, Any]:
        """
        获取文件状态
        
        Args:
            hdfs_path: HDFS 路径
            
        Returns:
            文件状态信息
        """
        try:
            status = self.hdfs_client.status(hdfs_path)
            return {
                'path': hdfs_path,
                'type': 'directory' if status['type'] == 'DIRECTORY' else 'file',
                'size': status.get('length', 0),
                'replication': status.get('replication', 0),
                'block_size': status.get('blockSize', 0),
                'modification_time': datetime.fromtimestamp(status.get('modificationTime', 0) / 1000),
                'owner': status.get('owner', ''),
                'group': status.get('group', ''),
                'permissions': status.get('permission', '')
            }
        except Exception as e:
            logger.error(f"获取文件状态失败: {e}")
            return {}
    
    def list_files(self, hdfs_path: str, recursive: bool = False) -> List[Dict[str, Any]]:
        """
        列出路径下的文件
        
        Args:
            hdfs_path: HDFS 路径
            recursive: 是否递归列出
            
        Returns:
            文件列表
        """
        try:
            files = self.hdfs_client.list(hdfs_path, status=True)
            result = []
            
            for file_info in files:
                file_path = f"{hdfs_path}/{file_info['pathSuffix']}"
                status = self.hdfs_client.status(file_path)
                
                result.append({
                    'name': file_info['pathSuffix'],
                    'path': file_path,
                    'type': 'directory' if status['type'] == 'DIRECTORY' else 'file',
                    'size': status.get('length', 0),
                    'modification_time': datetime.fromtimestamp(status.get('modificationTime', 0) / 1000)
                })
            
            return result
        except Exception as e:
            logger.error(f"列出文件失败: {e}")
            return []
    
    def delete_file(self, hdfs_path: str, recursive: bool = False) -> bool:
        """
        删除文件或目录
        
        Args:
            hdfs_path: HDFS 路径
            recursive: 是否递归删除
            
        Returns:
            删除是否成功
        """
        try:
            self.hdfs_client.delete(hdfs_path, recursive=recursive)
            logger.info(f"删除文件/目录: {hdfs_path}")
            return True
        except Exception as e:
            logger.error(f"删除文件失败: {e}")
            return False
    
    def copy_to_local(self, hdfs_path: str, local_path: str) -> bool:
        """
        从 HDFS 复制文件到本地
        
        Args:
            hdfs_path: HDFS 路径
            local_path: 本地路径
            
        Returns:
            复制是否成功
        """
        try:
            self.hdfs_client.download(hdfs_path, local_path, overwrite=True)
            logger.info(f"从 HDFS 复制到本地: {hdfs_path} -> {local_path}")
            return True
        except Exception as e:
            logger.error(f"复制文件到本地失败: {e}")
            return False
    
    def copy_from_local(self, local_path: str, hdfs_path: str) -> bool:
        """
        从本地复制文件到 HDFS
        
        Args:
            local_path: 本地路径
            hdfs_path: HDFS 路径
            
        Returns:
            复制是否成功
        """
        try:
            self.hdfs_client.upload(local_path, hdfs_path, overwrite=True)
            logger.info(f"从本地复制到 HDFS: {local_path} -> {hdfs_path}")
            return True
        except Exception as e:
            logger.error(f"复制文件到 HDFS 失败: {e}")
            return False


class MockHDFSClient:
    """
    模拟 HDFS 客户端
    用于开发和测试环境
    """
    
    def __init__(self):
        """
        初始化模拟客户端
        """
        self._filesystem = {}
        logger.info("初始化模拟 HDFS 客户端")
    
    def status(self, path: str, strict: bool = True) -> Dict[str, Any]:
        """
        获取路径状态
        
        Args:
            path: 路径
            strict: 是否严格模式
            
        Returns:
            状态信息
        """
        if path in self._filesystem:
            return self._filesystem[path]
        elif strict:
            raise Exception(f"路径不存在: {path}")
        else:
            return None
    
    def list(self, path: str, status: bool = False) -> List[Any]:
        """
        列出路径下的文件
        
        Args:
            path: 路径
            status: 是否返回状态信息
            
        Returns:
            文件列表
        """
        if path not in self._filesystem:
            self._filesystem[path] = {
                'type': 'DIRECTORY',
                'children': {}
            }
        
        children = self._filesystem[path].get('children', {})
        
        if status:
            result = []
            for name, info in children.items():
                result.append({
                    'pathSuffix': name,
                    'modificationTime': info.get('modificationTime', 0)
                })
            return result
        else:
            return list(children.keys())
    
    def makedirs(self, path: str) -> None:
        """
        创建目录
        
        Args:
            path: 路径
        """
        # 递归创建目录
        parts = path.strip('/').split('/')
        current = '/'
        
        for part in parts:
            if part:
                current = os.path.join(current, part).replace('\\', '/')
                if current not in self._filesystem:
                    self._filesystem[current] = {
                        'type': 'DIRECTORY',
                        'children': {},
                        'modificationTime': datetime.now().timestamp() * 1000
                    }
    
    def write(self, path: str, overwrite: bool = False, **kwargs) -> 'MockHDFSWriter':
        """
        创建写入器
        
        Args:
            path: 路径
            overwrite: 是否覆盖
            
        Returns:
            写入器对象
        """
        return MockHDFSWriter(self, path, overwrite)
    
    def read(self, path: str, **kwargs) -> 'MockHDFSReader':
        """
        创建读取器
        
        Args:
            path: 路径
            
        Returns:
            读取器对象
        """
        return MockHDFSReader(self, path)
    
    def delete(self, path: str, recursive: bool = False) -> None:
        """
        删除路径
        
        Args:
            path: 路径
            recursive: 是否递归删除
        """
        if path in self._filesystem:
            if self._filesystem[path]['type'] == 'DIRECTORY':
                # 检查是否有子目录
                children = self._filesystem[path].get('children', {})
                if children and not recursive:
                    raise Exception(f"目录非空: {path}")
                
                # 递归删除子目录
                if recursive:
                    for child in list(children.keys()):
                        child_path = os.path.join(path, child).replace('\\', '/')
                        self.delete(child_path, recursive=True)
            
            # 从父目录中移除
            parent = os.path.dirname(path).replace('\\', '/')
            if parent in self._filesystem:
                basename = os.path.basename(path)
                if basename in self._filesystem[parent].get('children', {}):
                    del self._filesystem[parent]['children'][basename]
            
            # 删除当前路径
            del self._filesystem[path]
    
    def download(self, hdfs_path: str, local_path: str, overwrite: bool = False) -> None:
        """
        从 HDFS 下载文件
        
        Args:
            hdfs_path: HDFS 路径
            local_path: 本地路径
            overwrite: 是否覆盖
        """
        if hdfs_path not in self._filesystem:
            raise Exception(f"文件不存在: {hdfs_path}")
        
        if os.path.exists(local_path) and not overwrite:
            raise Exception(f"本地文件已存在: {local_path}")
        
        # 确保本地目录存在
        local_dir = os.path.dirname(local_path)
        if local_dir and not os.path.exists(local_dir):
            os.makedirs(local_dir)
        
        # 写入本地文件
        with open(local_path, 'wb') as f:
            f.write(self._filesystem[hdfs_path].get('content', b''))
    
    def upload(self, local_path: str, hdfs_path: str, overwrite: bool = False) -> None:
        """
        上传文件到 HDFS
        
        Args:
            local_path: 本地路径
            hdfs_path: HDFS 路径
            overwrite: 是否覆盖
        """
        if not os.path.exists(local_path):
            raise Exception(f"本地文件不存在: {local_path}")
        
        # 读取本地文件
        with open(local_path, 'rb') as f:
            content = f.read()
        
        # 写入 HDFS
        with self.write(hdfs_path, overwrite=overwrite) as writer:
            writer.write(content)


class MockHDFSWriter:
    """
    模拟 HDFS 写入器
    """
    
    def __init__(self, client: MockHDFSClient, path: str, overwrite: bool):
        """
        初始化写入器
        
        Args:
            client: 模拟客户端
            path: 路径
            overwrite: 是否覆盖
        """
        self.client = client
        self.path = path
        self.overwrite = overwrite
        self._buffer = io.BytesIO()
    
    def __enter__(self) -> 'MockHDFSWriter':
        """
        上下文管理器入口
        """
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """
        上下文管理器退出
        """
        if exc_type is None:
            self._finalize()
        return False
    
    def write(self, data: bytes) -> None:
        """
        写入数据
        
        Args:
            data: 数据
        """
        self._buffer.write(data)
    
    def _finalize(self) -> None:
        """
        完成写入
        """
        content = self._buffer.getvalue()
        
        # 检查文件是否存在
        if self.path in self.client._filesystem:
            if not self.overwrite:
                raise Exception(f"文件已存在: {self.path}")
        else:
            # 创建父目录
            parent = os.path.dirname(self.path).replace('\\', '/')
            if parent and parent != '/':
                self.client.makedirs(parent)
            
            # 在父目录中添加子项
            if parent in self.client._filesystem:
                basename = os.path.basename(self.path)
                if 'children' not in self.client._filesystem[parent]:
                    self.client._filesystem[parent]['children'] = {}
                self.client._filesystem[parent]['children'][basename] = {
                    'modificationTime': datetime.now().timestamp() * 1000
                }
        
        # 保存文件内容
        self.client._filesystem[self.path] = {
            'type': 'FILE',
            'content': content,
            'length': len(content),
            'modificationTime': datetime.now().timestamp() * 1000,
            'replication': 3,
            'blockSize': 134217728,
            'owner': 'hadoop',
            'group': 'supergroup',
            'permission': '644'
        }


class MockHDFSReader:
    """
    模拟 HDFS 读取器
    """
    
    def __init__(self, client: MockHDFSClient, path: str):
        """
        初始化读取器
        
        Args:
            client: 模拟客户端
            path: 路径
        """
        self.client = client
        self.path = path
        self._buffer = None
        
        if path not in client._filesystem:
            raise Exception(f"文件不存在: {path}")
        
        if client._filesystem[path]['type'] != 'FILE':
            raise Exception(f"不是文件: {path}")
    
    def __enter__(self) -> 'MockHDFSReader':
        """
        上下文管理器入口
        """
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """
        上下文管理器退出
        """
        if self._buffer:
            self._buffer.close()
        return False
    
    def read(self, size: int = -1) -> bytes:
        """
        读取数据
        
        Args:
            size: 读取大小
            
        Returns:
            数据
        """
        if self._buffer is None:
            content = self.client._filesystem[self.path].get('content', b'')
            self._buffer = io.BytesIO(content)
        
        return self._buffer.read(size)


# 单例实例
_hdfs_manager_instance = None


def get_hdfs_manager(config_path: str = None) -> HDFSManager:
    """
    获取 HDFS 管理器单例
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        HDFS 管理器实例
    """
    global _hdfs_manager_instance
    
    if _hdfs_manager_instance is None:
        _hdfs_manager_instance = HDFSManager(config_path)
    
    return _hdfs_manager_instance
