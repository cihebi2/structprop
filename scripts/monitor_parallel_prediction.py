#!/usr/bin/env python3
"""
Monitor parallel structure prediction progress
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
import pandas as pd

def load_gpu_progress(cache_dir: Path, gpu_id: int) -> Dict:
    """Load progress for a specific GPU"""
    progress_file = cache_dir / f"progress_gpu{gpu_id}.json"
    if progress_file.exists():
        try:
            with open(progress_file, 'r') as f:
                return json.load(f)
        except:
            pass
    return {}

def get_cache_stats(cache_dir: Path) -> Dict:
    """Get cache statistics"""
    cache_index_file = cache_dir / "cache_index.json"
    if cache_index_file.exists():
        try:
            with open(cache_index_file, 'r') as f:
                index = json.load(f)
                return {'total_cached': len(index)}
        except:
            pass
    
    # Count pickle files as fallback
    pkl_files = list(cache_dir.rglob("*.pkl*"))
    return {'total_cached': len(pkl_files)}

def monitor_progress_once(cache_dir: str):
    """Show progress once and exit"""
    cache_path = Path(cache_dir)
    gpu_ids = [1, 2, 3, 5]
    
    # Load total sequences info
    csv_file = Path("data/all_sequences.csv")
    if csv_file.exists():
        df = pd.read_csv(csv_file)
        total_sequences = len(df)
    else:
        total_sequences = 2679  # Default
    
    print("="*80)
    print(f"PARALLEL STRUCTURE PREDICTION STATUS")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    print()
    
    total_processed = 0
    total_computed = 0
    total_failed = 0
    
    # Check each GPU
    for gpu_id in gpu_ids:
        progress = load_gpu_progress(cache_path, gpu_id)
        
        if progress:
            processed = len(progress.get('processed_indices', []))
            failed = len(progress.get('failed_sequences', []))
            stats = progress.get('stats', {})
            computed = stats.get('computed', 0)
            cached = stats.get('cached', 0)
            
            total_processed += processed
            total_computed += computed
            total_failed += failed
            
            # Calculate GPU-specific progress
            if gpu_id == 1:
                gpu_total = 670
            elif gpu_id == 2:
                gpu_total = 670
            elif gpu_id == 3:
                gpu_total = 670
            else:  # GPU 5
                gpu_total = 669
            
            gpu_progress = (processed / gpu_total * 100) if gpu_total > 0 else 0
            
            print(f"GPU {gpu_id}: {processed}/{gpu_total} ({gpu_progress:.1f}%) - Computed: {computed}, Cached: {cached}, Failed: {failed}")
        else:
            print(f"GPU {gpu_id}: No progress data yet")
    
    # Overall statistics
    print("\n" + "-"*80)
    overall_progress = (total_processed / total_sequences * 100) if total_sequences > 0 else 0
    print(f"TOTAL: {total_processed}/{total_sequences} ({overall_progress:.1f}%)")
    print(f"Computed: {total_computed}, Failed: {total_failed}")
    
    # Cache statistics
    cache_stats = get_cache_stats(cache_path)
    print(f"Cached structures: {cache_stats['total_cached']}")
    
    # Progress bar
    bar_length = 60
    filled = int(bar_length * overall_progress / 100)
    bar = '█' * filled + '░' * (bar_length - filled)
    print(f"\n[{bar}] {overall_progress:.1f}%")

def monitor_progress(cache_dir: str, refresh_interval: int = 5):
    """Monitor progress of all GPUs"""
    cache_path = Path(cache_dir)
    gpu_ids = [1, 2, 3, 5]
    
    # Load total sequences info
    csv_file = Path("data/all_sequences.csv")
    if csv_file.exists():
        df = pd.read_csv(csv_file)
        total_sequences = len(df)
    else:
        total_sequences = 2679  # Default
    
    print(f"Monitoring parallel structure prediction")
    print(f"Cache directory: {cache_dir}")
    print(f"Total sequences: {total_sequences}")
    print(f"GPUs: {gpu_ids}")
    print(f"Refresh interval: {refresh_interval} seconds")
    print("Press Ctrl+C to stop\n")
    
    start_time = time.time()
    
    try:
        while True:
            os.system('clear' if os.name == 'posix' else 'cls')
            
            print("="*80)
            print(f"PARALLEL STRUCTURE PREDICTION MONITOR")
            print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("="*80)
            print()
            
            total_processed = 0
            total_computed = 0
            total_failed = 0
            all_failed_sequences = []
            
            # Check each GPU
            for gpu_id in gpu_ids:
                progress = load_gpu_progress(cache_path, gpu_id)
                
                if progress:
                    processed = len(progress.get('processed_indices', []))
                    failed = len(progress.get('failed_sequences', []))
                    stats = progress.get('stats', {})
                    computed = stats.get('computed', 0)
                    cached = stats.get('cached', 0)
                    last_checkpoint = progress.get('last_checkpoint', 'N/A')
                    
                    total_processed += processed
                    total_computed += computed
                    total_failed += failed
                    all_failed_sequences.extend(progress.get('failed_sequences', []))
                    
                    # Calculate GPU-specific progress
                    if gpu_id == 1:
                        gpu_total = 670
                    elif gpu_id == 2:
                        gpu_total = 670
                    elif gpu_id == 3:
                        gpu_total = 670
                    else:  # GPU 5
                        gpu_total = 669
                    
                    gpu_progress = (processed / gpu_total * 100) if gpu_total > 0 else 0
                    
                    print(f"GPU {gpu_id}:")
                    print(f"  Progress: {processed}/{gpu_total} ({gpu_progress:.1f}%)")
                    print(f"  Computed: {computed}, Cached: {cached}, Failed: {failed}")
                    
                    if stats.get('avg_time_per_seq'):
                        avg_time = stats['avg_time_per_seq']
                        remaining = gpu_total - processed
                        eta_seconds = remaining * avg_time
                        eta = timedelta(seconds=int(eta_seconds))
                        print(f"  Avg time/seq: {avg_time:.1f}s, ETA: {eta}")
                    
                    print(f"  Last update: {last_checkpoint}")
                    print()
                else:
                    print(f"GPU {gpu_id}: No progress data yet")
                    print()
            
            # Overall statistics
            print("-"*80)
            print("OVERALL PROGRESS:")
            overall_progress = (total_processed / total_sequences * 100) if total_sequences > 0 else 0
            print(f"  Total: {total_processed}/{total_sequences} ({overall_progress:.1f}%)")
            print(f"  Computed: {total_computed}, Failed: {total_failed}")
            
            # Cache statistics
            cache_stats = get_cache_stats(cache_path)
            print(f"  Total cached structures: {cache_stats['total_cached']}")
            
            # Time statistics
            elapsed = time.time() - start_time
            elapsed_str = timedelta(seconds=int(elapsed))
            print(f"  Elapsed time: {elapsed_str}")
            
            if total_processed > 0:
                avg_rate = total_processed / elapsed
                remaining = total_sequences - total_processed
                eta_seconds = remaining / avg_rate if avg_rate > 0 else 0
                eta_str = timedelta(seconds=int(eta_seconds))
                print(f"  Processing rate: {avg_rate:.1f} seq/s")
                print(f"  Estimated completion: {eta_str}")
            
            # Failed sequences summary
            if all_failed_sequences:
                print(f"\n  Failed sequences ({len(all_failed_sequences)}):")
                for fail in all_failed_sequences[:5]:  # Show first 5
                    print(f"    - {fail.get('id', 'N/A')} (length: {fail.get('length', 'N/A')}, GPU: {fail.get('gpu_id', 'N/A')})")
                if len(all_failed_sequences) > 5:
                    print(f"    ... and {len(all_failed_sequences) - 5} more")
            
            # Progress bar
            print("\n" + "-"*80)
            bar_length = 60
            filled = int(bar_length * overall_progress / 100)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f"[{bar}] {overall_progress:.1f}%")
            
            # Check if completed
            if total_processed >= total_sequences:
                print("\n" + "="*80)
                print("✅ ALL SEQUENCES PROCESSED!")
                print(f"Total time: {elapsed_str}")
                print(f"Success rate: {(total_computed/total_processed*100):.1f}%")
                print("="*80)
                break
            
            time.sleep(refresh_interval)
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user")
        print(f"Final progress: {total_processed}/{total_sequences} ({overall_progress:.1f}%)")

def main():
    parser = argparse.ArgumentParser(description="Monitor parallel structure prediction")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="cache/structures_all",
        help="Cache directory to monitor"
    )
    parser.add_argument(
        "--refresh",
        type=int,
        default=5,
        help="Refresh interval in seconds"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Show progress once and exit"
    )
    
    args = parser.parse_args()
    
    if args.once:
        # Show progress once
        monitor_progress_once(args.cache_dir)
    else:
        monitor_progress(args.cache_dir, args.refresh)

if __name__ == "__main__":
    main()