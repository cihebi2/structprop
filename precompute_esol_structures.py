#!/usr/bin/env python3
"""
eSol数据集结构特征预计算脚本
为eSol数据集的所有蛋白质序列预计算3D结构特征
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
from datetime import datetime

# 设置环境变量优化GPU内存分配
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'

# 添加项目路径
sys.path.append('/home/qlyu/sequence/StructDiff-8.0.0')

from structdiff.models.esmfold_wrapper import ESMFoldWrapper

# 配置日志
log_dir = Path('logs/esol_precompute')
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / f'precompute_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class StructureFeatureCache:
    """eSol数据集结构特征缓存管理器"""
    
    def __init__(self, cache_dir="./structure_cache_esol", max_memory_gb=15):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_memory_gb = max_memory_gb
        self.memory_cache = {}
        self.disk_cache_index = {}
        self.load_disk_index()
        
    def get_sequence_hash(self, sequence):
        """获取序列的哈希值作为缓存键"""
        return hashlib.md5(sequence.encode()).hexdigest()
    
    def load_disk_index(self):
        """加载磁盘缓存索引"""
        index_file = self.cache_dir / "cache_index.json"
        if index_file.exists():
            with open(index_file, 'r') as f:
                self.disk_cache_index = json.load(f)
            logger.info(f"📂 加载缓存索引: {len(self.disk_cache_index)} 个条目")
        else:
            self.disk_cache_index = {}
    
    def save_disk_index(self):
        """保存磁盘缓存索引"""
        index_file = self.cache_dir / "cache_index.json"
        with open(index_file, 'w') as f:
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
        
        # 首先检查内存缓存
        if seq_hash in self.memory_cache:
            return self.memory_cache[seq_hash]
        
        # 然后检查磁盘缓存
        if seq_hash in self.disk_cache_index:
            cache_file = self.get_cache_file_path(seq_hash)
            if cache_file.exists():
                try:
                    with open(cache_file, 'rb') as f:
                        structure_features = pickle.load(f)
                    
                    # 确保所有张量都在CPU上
                    if isinstance(structure_features, dict):
                        for key, value in structure_features.items():
                            if torch.is_tensor(value):
                                structure_features[key] = value.cpu()
                    
                    # 加载到内存缓存
                    self.add_to_memory_cache(seq_hash, structure_features)
                    return structure_features
                except Exception as e:
                    logger.warning(f"加载缓存文件失败 {cache_file}: {e}")
                    cache_file.unlink(missing_ok=True)
                    del self.disk_cache_index[seq_hash]
        
        return None
    
    def cache_structure(self, sequence, structure_features):
        """缓存结构特征"""
        seq_hash = self.get_sequence_hash(sequence)
        
        # 确保所有张量都在CPU上再保存
        if isinstance(structure_features, dict):
            cpu_features = {}
            for key, value in structure_features.items():
                if torch.is_tensor(value):
                    cpu_features[key] = value.cpu()
                else:
                    cpu_features[key] = value
            structure_features = cpu_features
        
        # 保存到磁盘
        cache_file = self.get_cache_file_path(seq_hash)
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(structure_features, f)
            
            # 更新索引
            self.disk_cache_index[seq_hash] = {
                'sequence_length': len(sequence),
                'cache_file': str(cache_file.relative_to(self.cache_dir)),
                'timestamp': time.time()
            }
            
            # 加载到内存缓存
            self.add_to_memory_cache(seq_hash, structure_features)
            
            return True
        except Exception as e:
            logger.error(f"缓存结构特征失败: {e}")
            return False
    
    def add_to_memory_cache(self, seq_hash, structure_features):
        """添加到内存缓存"""
        # 简单的内存管理
        current_memory_gb = self.estimate_memory_usage()
        if current_memory_gb > self.max_memory_gb:
            self.clear_memory_cache()
        
        self.memory_cache[seq_hash] = structure_features
    
    def estimate_memory_usage(self):
        """估计当前内存使用量（GB）"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1e9
        return 0
    
    def clear_memory_cache(self):
        """清空内存缓存"""
        self.memory_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def get_cache_stats(self):
        """获取缓存统计信息"""
        cache_files = list(self.cache_dir.rglob('*.pkl'))
        total_size = sum(f.stat().st_size for f in cache_files) / 1e6
        return {
            'disk_cache_count': len(self.disk_cache_index),
            'memory_cache_count': len(self.memory_cache),
            'cache_dir_size_mb': total_size,
            'actual_files': len(cache_files)
        }

def precompute_single_structure(esmfold_wrapper, sequence, seq_id, gene_name, cache_manager):
    """预计算单个序列的结构特征"""
    try:
        # 检查是否已缓存
        if cache_manager.has_cached_structure(sequence):
            return seq_id, gene_name, "cached", None
        
        # 预测结构
        start_time = time.time()
        structure_features = esmfold_wrapper.predict_structure(sequence)
        prediction_time = time.time() - start_time
        
        if structure_features is not None:
            # 缓存结构特征
            success = cache_manager.cache_structure(sequence, structure_features)
            if success:
                return seq_id, gene_name, "computed", prediction_time
            else:
                return seq_id, gene_name, "cache_failed", prediction_time
        else:
            return seq_id, gene_name, "prediction_failed", prediction_time
            
    except Exception as e:
        logger.error(f"预计算序列 {seq_id} ({gene_name}) 失败: {e}")
        return seq_id, gene_name, "error", str(e)

def load_esol_sequences(data_path):
    """加载eSol数据集序列"""
    logger.info(f"📖 加载eSol数据集: {data_path}")
    
    try:
        df = pd.read_csv(data_path)
        sequences = []
        
        for idx, row in df.iterrows():
            if 'sequence' in row and pd.notna(row['sequence']):
                gene_name = row.get('gene', f'seq_{idx}')
                sequences.append((idx, row['sequence'], gene_name))
        
        logger.info(f"✅ 加载了 {len(sequences)} 个序列")
        return sequences
        
    except Exception as e:
        logger.error(f"❌ 加载数据集失败: {e}")
        return []

def precompute_esol_structures():
    """预计算eSol数据集的所有结构特征"""
    logger.info("=" * 60)
    logger.info("🚀 开始eSol数据集结构特征预计算")
    logger.info("=" * 60)
    
    # 检查GPU可用性
    if not torch.cuda.is_available():
        logger.error("❌ CUDA不可用，无法运行ESMFold")
        return False
    
    # 选择GPU设备（使用GPU 0）
    device = torch.device('cuda:0')
    logger.info(f"🎯 使用设备: {device}")
    logger.info(f"📊 GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    
    # 创建缓存管理器
    cache_manager = StructureFeatureCache(
        cache_dir="./structure_cache_esol",
        max_memory_gb=15
    )
    
    # 显示缓存统计
    stats = cache_manager.get_cache_stats()
    logger.info(f"📊 初始缓存统计: {stats}")
    
    try:
        # 初始化ESMFold
        logger.info("🔄 初始化ESMFold模型...")
        esmfold_wrapper = ESMFoldWrapper(device=device)
        
        if not esmfold_wrapper.available:
            logger.error("❌ ESMFold初始化失败")
            return False
        
        logger.info("✅ ESMFold初始化成功")
        logger.info(f"💾 ESMFold内存使用: {torch.cuda.memory_allocated(device) / 1e9:.1f}GB")
        
        # 加载eSol数据集
        datasets = [
            "/home/qlyu/sequence/StructDiff-8.0.0/data/eSol_train.csv",
            "/home/qlyu/sequence/StructDiff-8.0.0/data/eSol_test.csv"
        ]
        
        all_sequences = []
        for dataset_path in datasets:
            if os.path.exists(dataset_path):
                sequences = load_esol_sequences(dataset_path)
                all_sequences.extend(sequences)
                dataset_name = os.path.basename(dataset_path)
                logger.info(f"📂 {dataset_name}: {len(sequences)} 个序列")
        
        if not all_sequences:
            logger.error("❌ 没有找到有效的序列数据")
            return False
        
        logger.info(f"📊 总共需要处理 {len(all_sequences)} 个序列")
        
        # 检查已缓存的序列
        cached_count = 0
        uncached_sequences = []
        
        for seq_id, sequence, gene_name in all_sequences:
            if cache_manager.has_cached_structure(sequence):
                cached_count += 1
            else:
                uncached_sequences.append((seq_id, sequence, gene_name))
        
        logger.info(f"📊 统计: 已缓存 {cached_count}, 需要计算 {len(uncached_sequences)}")
        
        if not uncached_sequences:
            logger.info("✅ 所有序列都已缓存，无需重新计算")
            return True
        
        # 批量处理未缓存的序列
        batch_size = 50
        total_batches = (len(uncached_sequences) + batch_size - 1) // batch_size
        
        logger.info(f"🔄 开始批量预计算，共 {total_batches} 批")
        logger.info("-" * 60)
        
        # 统计信息
        total_computed = 0
        total_failed = 0
        total_time = 0
        failed_sequences = []
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(uncached_sequences))
            batch = uncached_sequences[start_idx:end_idx]
            
            logger.info(f"📦 批次 {batch_idx + 1}/{total_batches} (序列 {start_idx+1}-{end_idx})")
            
            # 处理当前批次
            batch_start_time = time.time()
            
            for seq_id, sequence, gene_name in batch:
                result = precompute_single_structure(
                    esmfold_wrapper, sequence, seq_id, gene_name, cache_manager
                )
                
                _, _, status, pred_time = result
                
                if status == "computed":
                    total_computed += 1
                    logger.debug(f"  ✓ {gene_name}: {pred_time:.2f}s")
                elif status in ["prediction_failed", "error", "cache_failed"]:
                    total_failed += 1
                    failed_sequences.append((gene_name, status))
                    logger.warning(f"  ✗ {gene_name}: {status}")
                
                # 定期清理内存
                if (total_computed + total_failed) % 10 == 0:
                    cache_manager.clear_memory_cache()
            
            batch_time = time.time() - batch_start_time
            total_time += batch_time
            
            # 显示批次统计
            avg_time = batch_time / len(batch)
            logger.info(f"  ⏱️ 批次耗时: {batch_time:.1f}s (平均 {avg_time:.2f}s/序列)")
            
            # 保存缓存索引
            if batch_idx % 5 == 0 or batch_idx == total_batches - 1:
                cache_manager.save_disk_index()
                logger.info(f"  💾 保存缓存索引")
            
            # 显示进度
            progress = (batch_idx + 1) / total_batches * 100
            remaining_batches = total_batches - batch_idx - 1
            if batch_idx > 0:
                est_remaining = remaining_batches * (total_time / (batch_idx + 1)) / 60
                logger.info(f"  📈 进度: {progress:.1f}%, 预计剩余: {est_remaining:.1f}分钟")
            
            logger.info("-" * 60)
        
        # 保存最终缓存索引
        cache_manager.save_disk_index()
        
        # 最终统计
        logger.info("=" * 60)
        logger.info("🎉 eSol数据集结构特征预计算完成!")
        logger.info("=" * 60)
        logger.info(f"📊 最终统计:")
        logger.info(f"  • 总序列数: {len(all_sequences)}")
        logger.info(f"  • 已缓存: {cached_count}")
        logger.info(f"  • 新计算: {total_computed}")
        logger.info(f"  • 失败: {total_failed}")
        logger.info(f"  • 总耗时: {total_time / 60:.1f}分钟")
        
        if failed_sequences:
            logger.warning(f"⚠️ 失败的序列 ({len(failed_sequences)}):")
            for gene, status in failed_sequences[:10]:  # 只显示前10个
                logger.warning(f"  - {gene}: {status}")
            if len(failed_sequences) > 10:
                logger.warning(f"  ... 还有 {len(failed_sequences) - 10} 个")
        
        # 显示最终缓存统计
        final_stats = cache_manager.get_cache_stats()
        logger.info(f"📊 最终缓存统计:")
        logger.info(f"  • 磁盘缓存数: {final_stats['disk_cache_count']}")
        logger.info(f"  • 实际文件数: {final_stats['actual_files']}")
        logger.info(f"  • 缓存大小: {final_stats['cache_dir_size_mb']:.1f}MB")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ 预计算过程失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # 清理资源
        if 'cache_manager' in locals():
            cache_manager.save_disk_index()
            cache_manager.clear_memory_cache()
        logger.info("🔄 资源清理完成")

def verify_esol_cache():
    """验证eSol缓存完整性"""
    logger.info("=" * 60)
    logger.info("🔍 验证eSol缓存完整性")
    logger.info("=" * 60)
    
    cache_manager = StructureFeatureCache(cache_dir="./structure_cache_esol")
    stats = cache_manager.get_cache_stats()
    
    logger.info(f"📊 缓存统计: {stats}")
    
    # 验证样本
    datasets = [
        "/home/qlyu/sequence/StructDiff-8.0.0/data/eSol_train.csv",
        "/home/qlyu/sequence/StructDiff-8.0.0/data/eSol_test.csv"
    ]
    
    sample_count = 0
    valid_count = 0
    
    for dataset_path in datasets:
        if os.path.exists(dataset_path):
            sequences = load_esol_sequences(dataset_path)
            dataset_name = os.path.basename(dataset_path)
            
            # 检查前20个序列
            for seq_id, sequence, gene_name in sequences[:20]:
                sample_count += 1
                if cache_manager.has_cached_structure(sequence):
                    structure = cache_manager.get_cached_structure(sequence)
                    if structure is not None:
                        valid_count += 1
                        # 检查结构特征的完整性
                        if isinstance(structure, dict):
                            keys = list(structure.keys())
                            logger.debug(f"  ✅ {gene_name}: 缓存有效 (keys: {keys[:3]}...)")
                    else:
                        logger.warning(f"  ⚠️ {gene_name}: 缓存损坏")
                else:
                    logger.warning(f"  ❌ {gene_name}: 未缓存")
    
    logger.info(f"🔍 验证完成: {valid_count}/{sample_count} 有效")
    return valid_count == sample_count

if __name__ == "__main__":
    try:
        # 预计算所有结构特征
        success = precompute_esol_structures()
        
        if success:
            # 验证缓存完整性
            verify_esol_cache()
            logger.info("✅ eSol数据集结构特征预计算和验证完成!")
        else:
            logger.error("❌ eSol数据集结构特征预计算失败!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("⚠️ 用户中断预计算过程")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ 预计算脚本失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)