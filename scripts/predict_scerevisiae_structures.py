#!/usr/bin/env python3
"""
S.cerevisiae独立测试集结构预测脚本
使用ESMFold预测108个酵母蛋白序列的3D结构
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
from typing import Dict, Optional

# 设置环境变量优化GPU内存分配
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.models.esmfold_wrapper import ESMFoldWrapper

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ScerevisiaePrediction:
    """S.cerevisiae结构预测器"""
    
    def __init__(
        self,
        cache_dir: str = "cache/structures_scerevisiae",
        device: str = "cuda:0"
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置设备
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # 缓存索引
        self.cache_index_file = self.cache_dir / "cache_index.json"
        self.cache_index = self.load_cache_index()
        
        # 初始化ESMFold
        self.esmfold = None
        
        # 统计信息
        self.stats = {
            'total': 0,
            'cached': 0,
            'computed': 0,
            'failed': 0,
            'total_time': 0
        }
    
    def load_cache_index(self) -> Dict:
        """加载缓存索引"""
        if self.cache_index_file.exists():
            try:
                with open(self.cache_index_file, 'r') as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def save_cache_index(self):
        """保存缓存索引"""
        with open(self.cache_index_file, 'w') as f:
            json.dump(self.cache_index, f, indent=2)
    
    def get_sequence_hash(self, sequence: str) -> str:
        """获取序列的MD5哈希"""
        return hashlib.md5(sequence.encode()).hexdigest()
    
    def get_cache_path(self, seq_hash: str) -> Path:
        """获取缓存文件路径"""
        # 使用前两个字符作为子目录
        subdir = self.cache_dir / seq_hash[:2]
        subdir.mkdir(exist_ok=True)
        return subdir / f"{seq_hash}.pkl"
    
    def init_esmfold(self):
        """初始化ESMFold模型"""
        logger.info(f"初始化ESMFold模型，设备: {self.device}")
        try:
            self.esmfold = ESMFoldWrapper(device=self.device)
            if not self.esmfold.available:
                raise RuntimeError("ESMFold初始化失败")
            logger.info("✅ ESMFold初始化成功")
            
            if torch.cuda.is_available():
                memory_gb = torch.cuda.memory_allocated(self.device) / 1e9
                logger.info(f"GPU内存使用: {memory_gb:.1f}GB")
        except Exception as e:
            logger.error(f"❌ ESMFold初始化失败: {e}")
            raise
    
    def predict_structure(self, sequence: str, seq_id: str) -> Optional[Dict]:
        """预测单个序列的结构"""
        seq_hash = self.get_sequence_hash(sequence)
        
        # 检查缓存
        if seq_hash in self.cache_index:
            cache_path = self.get_cache_path(seq_hash)
            if cache_path.exists():
                try:
                    with open(cache_path, 'rb') as f:
                        structure = pickle.load(f)
                    self.stats['cached'] += 1
                    return structure
                except Exception as e:
                    logger.warning(f"读取缓存失败 {seq_id}: {e}")
        
        # 预测结构
        try:
            start_time = time.time()
            structure = self.esmfold.predict_structure(sequence)
            prediction_time = time.time() - start_time
            
            if structure is not None:
                # 确保所有张量在CPU上
                cpu_structure = {}
                for key, value in structure.items():
                    if isinstance(value, torch.Tensor):
                        cpu_structure[key] = value.cpu()
                    else:
                        cpu_structure[key] = value
                
                # 保存到缓存
                cache_path = self.get_cache_path(seq_hash)
                with open(cache_path, 'wb') as f:
                    pickle.dump(cpu_structure, f)
                
                # 更新索引
                self.cache_index[seq_hash] = {
                    'seq_id': seq_id,
                    'length': len(sequence),
                    'time': prediction_time,
                    'timestamp': time.time()
                }
                
                self.stats['computed'] += 1
                self.stats['total_time'] += prediction_time
                
                return cpu_structure
            else:
                self.stats['failed'] += 1
                logger.warning(f"预测失败 {seq_id}")
                return None
                
        except torch.cuda.OutOfMemoryError:
            logger.error(f"GPU OOM for {seq_id} (len={len(sequence)})")
            torch.cuda.empty_cache()
            self.stats['failed'] += 1
            return None
        except Exception as e:
            logger.error(f"预测错误 {seq_id}: {e}")
            self.stats['failed'] += 1
            return None
    
    def predict_dataset(self, csv_path: str, save_interval: int = 10):
        """预测整个数据集"""
        logger.info(f"加载数据集: {csv_path}")
        
        # 加载数据
        df = pd.read_csv(csv_path)
        total = len(df)
        logger.info(f"总共 {total} 个序列")
        
        self.stats['total'] = total
        
        # 初始化ESMFold
        if self.esmfold is None:
            self.init_esmfold()
        
        # 预测进度条
        with tqdm(total=total, desc="预测S.cerevisiae结构") as pbar:
            for idx, row in df.iterrows():
                seq_id = f"{row.get('gene', idx)}_{idx}"
                sequence = row['sequence']
                
                # 预测结构
                structure = self.predict_structure(sequence, seq_id)
                
                # 更新进度条
                pbar.update(1)
                avg_time = self.stats['total_time'] / max(1, self.stats['computed'])
                pbar.set_postfix({
                    'cached': self.stats['cached'],
                    'computed': self.stats['computed'],
                    'failed': self.stats['failed'],
                    'avg_time': f"{avg_time:.1f}s"
                })
                
                # 定期保存索引和清理内存
                if (idx + 1) % save_interval == 0:
                    self.save_cache_index()
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        
        # 最终保存
        self.save_cache_index()
        
        # 显示统计
        logger.info("\n" + "="*60)
        logger.info("预测完成！")
        logger.info(f"总序列数: {self.stats['total']}")
        logger.info(f"已缓存: {self.stats['cached']}")
        logger.info(f"新计算: {self.stats['computed']}")
        logger.info(f"失败: {self.stats['failed']}")
        
        if self.stats['computed'] > 0:
            avg_time = self.stats['total_time'] / self.stats['computed']
            logger.info(f"平均预测时间: {avg_time:.1f}秒/序列")
            logger.info(f"总计算时间: {self.stats['total_time']/60:.1f}分钟")
        
        success_rate = (self.stats['cached'] + self.stats['computed']) / total * 100
        logger.info(f"成功率: {success_rate:.1f}%")
        logger.info("="*60)
        
        # 保存统计信息
        stats_file = self.cache_dir / "prediction_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(self.stats, f, indent=2)
        
        return self.stats

def main():
    parser = argparse.ArgumentParser(description="S.cerevisiae结构预测")
    
    parser.add_argument(
        "--csv",
        type=str,
        default="data/S.cerevisiae_test.csv",
        help="CSV文件路径"
    )
    
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="cache/structures_scerevisiae",
        help="缓存目录"
    )
    
    parser.add_argument(
        "--gpu",
        type=int,
        default=1,
        help="GPU编号"
    )
    
    parser.add_argument(
        "--save-interval",
        type=int,
        default=10,
        help="保存间隔"
    )
    
    args = parser.parse_args()
    
    # 设置CUDA设备
    if args.gpu >= 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        device = "cuda:0"
    else:
        device = "cpu"
    
    # 创建预测器
    predictor = ScerevisiaePrediction(
        cache_dir=args.cache_dir,
        device=device
    )
    
    # 执行预测
    stats = predictor.predict_dataset(
        csv_path=args.csv,
        save_interval=args.save_interval
    )
    
    # 返回成功状态
    return 0 if stats['failed'] == 0 else 1

if __name__ == "__main__":
    sys.exit(main())