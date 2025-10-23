#!/usr/bin/env python3
"""
优化的并行预测监控脚本
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

def load_gpu_progress(cache_dir: Path, gpu_id: int):
    """加载GPU进度"""
    progress_file = cache_dir / f"gpu_{gpu_id}" / "progress.json"
    if progress_file.exists():
        try:
            with open(progress_file, 'r') as f:
                return json.load(f)
        except:
            pass
    return {}

def get_cache_stats(cache_dir: Path):
    """获取缓存统计"""
    total_files = 0
    total_size = 0
    
    for gpu_id in [1, 2, 3, 5]:
        gpu_dir = cache_dir / f"gpu_{gpu_id}"
        if gpu_dir.exists():
            pkl_files = list(gpu_dir.rglob("*.pkl"))
            total_files += len(pkl_files)
            total_size += sum(f.stat().st_size for f in pkl_files)
    
    return {
        'total_files': total_files,
        'total_size_mb': total_size / 1e6
    }

def check_gpu_processes():
    """检查GPU进程状态"""
    import subprocess
    try:
        result = subprocess.run(
            ['ps', 'aux'],
            capture_output=True,
            text=True
        )
        processes = result.stdout
        running_gpus = []
        
        if 'precompute_structures_optimized.py' in processes:
            # 简单检查哪些GPU进程在运行
            for gpu_id in [1, 2, 3, 5]:
                if f'gpu-id {gpu_id}' in processes:
                    running_gpus.append(gpu_id)
        
        return running_gpus
    except:
        return []

def monitor_once(cache_dir: str):
    """显示一次状态"""
    cache_path = Path(cache_dir)
    gpu_ids = [1, 2, 3, 5]
    
    # 加载总序列数
    csv_file = Path("data/all_sequences.csv")
    if csv_file.exists():
        df = pd.read_csv(csv_file)
        total_sequences = len(df)
    else:
        total_sequences = 2679
    
    print("="*80)
    print(f"优化的并行结构预测监控")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    print()
    
    # 统计变量
    total_processed = 0
    total_computed = 0
    total_cached = 0
    total_failed = 0
    
    # GPU范围
    gpu_ranges = {
        1: (0, 670),
        2: (670, 1340),
        3: (1340, 2010),
        5: (2010, 2679)
    }
    
    # 检查运行的进程
    running_gpus = check_gpu_processes()
    
    # 显示每个GPU的状态
    for gpu_id in gpu_ids:
        progress = load_gpu_progress(cache_path, gpu_id)
        start_idx, end_idx = gpu_ranges[gpu_id]
        gpu_total = end_idx - start_idx
        
        if progress:
            processed = len(progress.get('processed_indices', []))
            stats = progress.get('stats', {})
            computed = stats.get('computed', 0)
            cached = stats.get('cached', 0)
            failed = stats.get('failed', 0)
            total_time = stats.get('total_time', 0)
            
            total_processed += processed
            total_computed += computed
            total_cached += cached
            total_failed += failed
            
            gpu_progress = (processed / gpu_total * 100) if gpu_total > 0 else 0
            
            # 计算平均时间和ETA
            avg_time = (total_time / processed) if processed > 0 else 0
            remaining = gpu_total - processed
            eta_seconds = remaining * avg_time if avg_time > 0 else 0
            
            status = "🟢 运行中" if gpu_id in running_gpus else "🔴 已停止"
            
            print(f"GPU {gpu_id} {status}: [{start_idx}-{end_idx}]")
            print(f"  进度: {processed}/{gpu_total} ({gpu_progress:.1f}%)")
            print(f"  统计: 计算={computed}, 缓存={cached}, 失败={failed}")
            
            if avg_time > 0:
                print(f"  性能: {avg_time:.1f}秒/序列, ETA: {timedelta(seconds=int(eta_seconds))}")
            print()
        else:
            status = "🟡 等待" if gpu_id in running_gpus else "⚫ 未启动"
            print(f"GPU {gpu_id} {status}: [{start_idx}-{end_idx}]")
            print(f"  进度: 0/{gpu_total} (0.0%)")
            print()
    
    # 总体统计
    print("-"*80)
    print("总体进度:")
    overall_progress = (total_processed / total_sequences * 100) if total_sequences > 0 else 0
    print(f"  处理: {total_processed}/{total_sequences} ({overall_progress:.1f}%)")
    print(f"  计算: {total_computed}, 缓存: {total_cached}, 失败: {total_failed}")
    
    # 缓存统计
    cache_stats = get_cache_stats(cache_path)
    print(f"  缓存文件: {cache_stats['total_files']}个, {cache_stats['total_size_mb']:.1f}MB")
    
    # 成功率
    if total_computed + total_failed > 0:
        success_rate = total_computed / (total_computed + total_failed) * 100
        print(f"  成功率: {success_rate:.1f}%")
    
    # 进度条
    print("\n" + "-"*80)
    bar_length = 60
    filled = int(bar_length * overall_progress / 100)
    bar = '█' * filled + '░' * (bar_length - filled)
    print(f"[{bar}] {overall_progress:.1f}%")
    
    # 检查是否完成
    if overall_progress >= 99.9:
        print("\n" + "="*80)
        print("✅ 所有序列处理完成！")
        print("="*80)
        return True
    
    return False

def monitor_continuous(cache_dir: str, refresh_interval: int = 5):
    """持续监控"""
    print("开始持续监控，按Ctrl+C停止\n")
    
    try:
        while True:
            # 清屏
            os.system('clear' if os.name == 'posix' else 'cls')
            
            # 显示状态
            completed = monitor_once(cache_dir)
            
            if completed:
                break
            
            # 等待
            time.sleep(refresh_interval)
            
    except KeyboardInterrupt:
        print("\n\n监控已停止")

def main():
    parser = argparse.ArgumentParser(description="监控并行结构预测进度")
    
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="cache/structures_optimized",
        help="缓存目录"
    )
    
    parser.add_argument(
        "--once",
        action="store_true",
        help="只显示一次状态"
    )
    
    parser.add_argument(
        "--refresh",
        type=int,
        default=5,
        help="刷新间隔(秒)"
    )
    
    args = parser.parse_args()
    
    if args.once:
        monitor_once(args.cache_dir)
    else:
        monitor_continuous(args.cache_dir, args.refresh)

if __name__ == "__main__":
    main()