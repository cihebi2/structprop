#!/usr/bin/env python3
"""
优化的ESMFold结构预计算脚本
支持多GPU并行、批处理、断点续传
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
import pickle
import hashlib
from tqdm import tqdm
import logging
from pathlib import Path
import gc
import time
import json
import argparse
from typing import List, Dict, Optional, Tuple

# 设置环境变量优化GPU内存分配
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.models.esmfold_wrapper import ESMFoldWrapper

class StructureFeatureCache:
    """结构特征缓存管理器"""
    
    def __init__(self, cache_dir="./cache/structures_optimized", gpu_id=None):
        self.cache_dir = Path(cache_dir)
        if gpu_id is not None:
            # 为每个GPU创建独立的缓存子目录
            self.cache_dir = self.cache_dir / f"gpu_{gpu_id}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.disk_cache_index = {}
        self.memory_cache = {}
        self.max_memory_items = 100  # 内存中最多缓存100个结构
        
        # 加载索引
        self.index_file = self.cache_dir / "cache_index.json"
        self.load_disk_index()
        
    def get_sequence_hash(self, sequence):
        """获取序列的哈希值作为缓存键"""
        return hashlib.md5(sequence.encode()).hexdigest()
    
    def load_disk_index(self):
        """加载磁盘缓存索引"""
        if self.index_file.exists():
            try:
                with open(self.index_file, 'r') as f:
                    self.disk_cache_index = json.load(f)
            except:
                self.disk_cache_index = {}
    
    def save_disk_index(self):
        """保存磁盘缓存索引"""
        with open(self.index_file, 'w') as f:
            json.dump(self.disk_cache_index, f, indent=2)
    
    def get_cache_file_path(self, seq_hash):
        """获取缓存文件路径"""
        # 使用哈希的前两个字符作为子目录
        subdir = seq_hash[:2]
        cache_subdir = self.cache_dir / subdir
        cache_subdir.mkdir(exist_ok=True)
        return cache_subdir / f"{seq_hash}.pkl"
    
    def has_cached_structure(self, sequence):
        """检查是否已缓存结构特征"""
        seq_hash = self.get_sequence_hash(sequence)
        
        # 检查内存缓存
        if seq_hash in self.memory_cache:
            return True
        
        # 检查磁盘缓存
        if seq_hash in self.disk_cache_index:
            cache_file = self.get_cache_file_path(seq_hash)
            return cache_file.exists()
        
        return False
    
    def get_cached_structure(self, sequence):
        """获取缓存的结构特征"""
        seq_hash = self.get_sequence_hash(sequence)
        
        # 检查内存缓存
        if seq_hash in self.memory_cache:
            return self.memory_cache[seq_hash]
        
        # 检查磁盘缓存
        if seq_hash in self.disk_cache_index:
            cache_file = self.get_cache_file_path(seq_hash)
            if cache_file.exists():
                try:
                    with open(cache_file, 'rb') as f:
                        structure_features = pickle.load(f)
                    
                    # 添加到内存缓存
                    if len(self.memory_cache) < self.max_memory_items:
                        self.memory_cache[seq_hash] = structure_features
                    
                    return structure_features
                except Exception as e:
                    # 删除损坏的缓存
                    cache_file.unlink(missing_ok=True)
                    del self.disk_cache_index[seq_hash]
        
        return None
    
    def cache_structure(self, sequence, structure_features):
        """缓存结构特征 - 确保所有张量都在CPU上"""
        seq_hash = self.get_sequence_hash(sequence)
        
        # 确保所有张量都在CPU上
        cpu_features = {}
        for key, value in structure_features.items():
            if isinstance(value, torch.Tensor):
                cpu_features[key] = value.cpu()
            elif isinstance(value, dict):
                cpu_features[key] = {
                    k: v.cpu() if isinstance(v, torch.Tensor) else v 
                    for k, v in value.items()
                }
            else:
                cpu_features[key] = value
        
        # 保存到磁盘
        cache_file = self.get_cache_file_path(seq_hash)
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(cpu_features, f)
            
            # 更新索引
            self.disk_cache_index[seq_hash] = {
                'sequence_length': len(sequence),
                'cache_file': str(cache_file.relative_to(self.cache_dir)),
                'timestamp': time.time()
            }
            
            # 添加到内存缓存
            if len(self.memory_cache) < self.max_memory_items:
                self.memory_cache[seq_hash] = cpu_features
            
            return True
        except Exception as e:
            print(f"缓存失败: {e}")
            return False
    
    def clear_memory_cache(self):
        """清空内存缓存"""
        self.memory_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def get_stats(self):
        """获取缓存统计信息"""
        cache_files = list(self.cache_dir.rglob('*.pkl'))
        total_size = sum(f.stat().st_size for f in cache_files) / 1e6
        return {
            'disk_cache_count': len(self.disk_cache_index),
            'memory_cache_count': len(self.memory_cache),
            'cache_size_mb': total_size,
            'cache_files_count': len(cache_files)
        }

class OptimizedStructurePrecomputer:
    """优化的结构预计算器"""
    
    def __init__(
        self,
        gpu_id: int = 0,
        cache_dir: str = "./cache/structures_optimized",
        batch_size: int = 50,
        checkpoint_interval: int = 100
    ):
        self.gpu_id = gpu_id
        self.batch_size = batch_size
        self.checkpoint_interval = checkpoint_interval
        
        # 设置设备（在CUDA_VISIBLE_DEVICES环境下总是使用cuda:0）
        if torch.cuda.is_available():
            self.device = torch.device('cuda:0')
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device('cpu')
        
        # 创建缓存管理器
        self.cache_manager = StructureFeatureCache(cache_dir, gpu_id)
        
        # 设置日志（必须先设置日志）
        self.setup_logging()
        
        # 进度文件
        self.progress_file = Path(cache_dir) / f"gpu_{gpu_id}" / "progress.json"
        self.progress = self.load_progress()
        
        # 初始化ESMFold
        self.esmfold = None
        self.init_esmfold()
    
    def setup_logging(self):
        """设置日志"""
        log_dir = Path("logs") / "structure_precompute"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(f"GPU_{self.gpu_id}")
        self.logger.setLevel(logging.INFO)
        
        # 文件处理器
        fh = logging.FileHandler(log_dir / f"gpu_{self.gpu_id}.log")
        fh.setLevel(logging.INFO)
        
        # 控制台处理器
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # 格式化器
        formatter = logging.Formatter(
            '%(asctime)s - GPU%(name)s - %(levelname)s - %(message)s'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
    
    def init_esmfold(self):
        """初始化ESMFold模型"""
        self.logger.info(f"初始化ESMFold on GPU {self.gpu_id}...")
        try:
            self.esmfold = ESMFoldWrapper(device=self.device)
            if not self.esmfold.available:
                raise RuntimeError("ESMFold初始化失败")
            self.logger.info("✅ ESMFold初始化成功")
            
            # 显示内存使用
            if torch.cuda.is_available():
                memory_gb = torch.cuda.memory_allocated(self.device) / 1e9
                self.logger.info(f"GPU内存使用: {memory_gb:.1f}GB")
        except Exception as e:
            self.logger.error(f"❌ ESMFold初始化失败: {e}")
            raise
    
    def load_progress(self):
        """加载进度"""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except:
                pass
        return {
            'processed_indices': [],
            'failed_sequences': [],
            'stats': {
                'computed': 0,
                'cached': 0,
                'failed': 0,
                'total_time': 0
            }
        }
    
    def save_progress(self):
        """保存进度"""
        self.progress['last_checkpoint'] = time.time()
        self.progress_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)
    
    def process_sequence(self, sequence: str, seq_id: int):
        """处理单个序列"""
        try:
            # 检查缓存
            if self.cache_manager.has_cached_structure(sequence):
                self.progress['stats']['cached'] += 1
                return 'cached', 0
            
            # 预测结构
            start_time = time.time()
            structure_features = self.esmfold.predict_structure(sequence)
            prediction_time = time.time() - start_time
            
            if structure_features is not None:
                # 缓存结构
                success = self.cache_manager.cache_structure(sequence, structure_features)
                if success:
                    self.progress['stats']['computed'] += 1
                    return 'computed', prediction_time
                else:
                    self.progress['stats']['failed'] += 1
                    return 'cache_failed', prediction_time
            else:
                self.progress['stats']['failed'] += 1
                return 'prediction_failed', prediction_time
                
        except torch.cuda.OutOfMemoryError:
            self.logger.warning(f"GPU OOM for sequence {seq_id} (len={len(sequence)})")
            torch.cuda.empty_cache()
            self.progress['stats']['failed'] += 1
            return 'oom', 0
        except Exception as e:
            self.logger.error(f"处理序列 {seq_id} 失败: {e}")
            self.progress['stats']['failed'] += 1
            return 'error', 0
    
    def process_batch(self, sequences: List[Tuple[int, str]]):
        """处理一批序列"""
        batch_results = []
        
        for seq_id, sequence in sequences:
            # 跳过已处理的
            if seq_id in self.progress['processed_indices']:
                continue
            
            # 处理序列
            status, time_taken = self.process_sequence(sequence, seq_id)
            batch_results.append((seq_id, status, time_taken))
            
            # 更新进度
            self.progress['processed_indices'].append(seq_id)
            if status in ['prediction_failed', 'error', 'oom', 'cache_failed']:
                self.progress['failed_sequences'].append({
                    'id': seq_id,
                    'length': len(sequence),
                    'status': status
                })
            
            # 定期清理内存
            if len(batch_results) % 10 == 0:
                self.cache_manager.clear_memory_cache()
        
        return batch_results
    
    def process_range(
        self,
        csv_path: str,
        start_idx: int,
        end_idx: int,
        sequence_column: str = "sequence"
    ):
        """处理指定范围的序列"""
        self.logger.info(f"GPU {self.gpu_id}: 处理序列 {start_idx}-{end_idx}")
        
        # 加载数据
        df = pd.read_csv(csv_path)
        sequences = df[sequence_column].tolist()[start_idx:end_idx]
        total = len(sequences)
        
        self.logger.info(f"GPU {self.gpu_id}: 加载了 {total} 个序列")
        self.logger.info(f"GPU {self.gpu_id}: 开始批处理...")
        
        # 创建序列列表
        sequence_list = [(start_idx + i, seq) for i, seq in enumerate(sequences)]
        
        # 批处理
        num_batches = (total + self.batch_size - 1) // self.batch_size
        
        with tqdm(total=total, desc=f"GPU {self.gpu_id}") as pbar:
            for batch_idx in range(num_batches):
                batch_start = batch_idx * self.batch_size
                batch_end = min(batch_start + self.batch_size, total)
                batch = sequence_list[batch_start:batch_end]
                
                # 处理批次
                batch_start_time = time.time()
                results = self.process_batch(batch)
                batch_time = time.time() - batch_start_time
                
                # 更新进度条
                pbar.update(len(results))
                
                # 更新统计
                self.progress['stats']['total_time'] += batch_time
                processed_count = len(self.progress['processed_indices'])
                if processed_count > 0:
                    avg_time = self.progress['stats']['total_time'] / processed_count
                    pbar.set_postfix({
                        'computed': self.progress['stats']['computed'],
                        'failed': self.progress['stats']['failed'],
                        'avg_time': f"{avg_time:.1f}s"
                    })
                
                # 保存检查点
                if processed_count % self.checkpoint_interval == 0:
                    self.save_progress()
                    self.cache_manager.save_disk_index()
        
        # 最终保存
        self.save_progress()
        self.cache_manager.save_disk_index()
        
        # 显示最终统计
        self.logger.info(f"GPU {self.gpu_id} 完成!")
        self.logger.info(f"  计算: {self.progress['stats']['computed']}")
        self.logger.info(f"  缓存: {self.progress['stats']['cached']}")
        self.logger.info(f"  失败: {self.progress['stats']['failed']}")
        self.logger.info(f"  总时间: {self.progress['stats']['total_time']/60:.1f}分钟")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="优化的ESMFold结构预计算")
    
    parser.add_argument(
        "--gpu-id",
        type=int,
        required=True,
        help="GPU ID (0-based in CUDA_VISIBLE_DEVICES context)"
    )
    
    parser.add_argument(
        "--csv",
        type=str,
        default="data/all_sequences.csv",
        help="CSV文件路径"
    )
    
    parser.add_argument(
        "--start-idx",
        type=int,
        required=True,
        help="起始索引"
    )
    
    parser.add_argument(
        "--end-idx",
        type=int,
        required=True,
        help="结束索引"
    )
    
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="cache/structures_optimized",
        help="缓存目录"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="批次大小"
    )
    
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="检查点间隔"
    )
    
    args = parser.parse_args()
    
    # 创建预计算器
    precomputer = OptimizedStructurePrecomputer(
        gpu_id=args.gpu_id,  # 使用传入的gpu_id作为缓存目录标识
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        checkpoint_interval=args.checkpoint_interval
    )
    
    # 处理指定范围
    precomputer.process_range(
        csv_path=args.csv,
        start_idx=args.start_idx,
        end_idx=args.end_idx
    )

if __name__ == "__main__":
    main()