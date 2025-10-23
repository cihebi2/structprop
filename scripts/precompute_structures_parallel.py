#!/usr/bin/env python3
"""
Parallel structure precomputation with index range support
"""

import os
import sys
import argparse
import time
import json
import pandas as pd
import torch
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
from datetime import datetime
import traceback
import fcntl  # For file locking

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.models.esmfold_wrapper import ESMFoldWrapper
from structdiff.data.structure_cache import StructureCache
from structdiff.utils.logger import setup_logger, get_logger

logger = get_logger(__name__)


class ParallelStructurePrecomputer:
    """
    Precompute structures with support for parallel processing
    """
    
    def __init__(
        self,
        cache_dir: str = "cache/structures",
        device: str = "cuda",
        gpu_id: Optional[int] = None,
        max_retries: int = 3,
        checkpoint_interval: int = 10
    ):
        """
        Initialize parallel structure precomputer
        
        Args:
            cache_dir: Directory for structure cache
            device: Device to use (cuda/cpu)
            gpu_id: GPU ID for tracking (optional)
            max_retries: Maximum retries for failed predictions
            checkpoint_interval: Save progress every N sequences
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Get actual GPU being used
        if device == "cuda":
            if "CUDA_VISIBLE_DEVICES" in os.environ:
                visible_gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
                self.actual_gpu = visible_gpus[0] if visible_gpus else "0"
            else:
                self.actual_gpu = str(gpu_id) if gpu_id is not None else "0"
        else:
            self.actual_gpu = "cpu"
            
        self.gpu_id = gpu_id if gpu_id is not None else self.actual_gpu
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_retries = max_retries
        self.checkpoint_interval = checkpoint_interval
        
        logger.info(f"GPU {self.gpu_id}: Using device {self.device} (actual GPU: {self.actual_gpu})")
        
        # Initialize cache (shared across all GPUs)
        self.cache = StructureCache(
            cache_dir=cache_dir,
            format="pickle",
            compression=True
        )
        
        # Initialize ESMFold
        logger.info(f"GPU {self.gpu_id}: Initializing ESMFold...")
        self.esmfold = ESMFoldWrapper(device=self.device)
        
        if not self.esmfold.available:
            logger.error(f"GPU {self.gpu_id}: ESMFold is not available")
            sys.exit(1)
        
        # Progress tracking (GPU-specific file)
        self.progress_file = self.cache_dir / f"progress_gpu{self.gpu_id}.json"
        self.progress = self._load_progress()
        
        # Lock file for coordinating multiple processes
        self.lock_file = self.cache_dir / ".lock"
        
        # Statistics
        self.stats = {
            'total_sequences': 0,
            'cached': 0,
            'computed': 0,
            'failed': 0,
            'skipped': 0,
            'total_time': 0,
            'avg_time_per_seq': 0
        }
    
    def _load_progress(self) -> Dict:
        """Load progress from checkpoint"""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except:
                pass
        return {
            'gpu_id': self.gpu_id,
            'processed_indices': [],
            'failed_sequences': [],
            'last_checkpoint': None
        }
    
    def _save_progress(self):
        """Save progress checkpoint"""
        self.progress['last_checkpoint'] = datetime.now().isoformat()
        self.progress['stats'] = self.stats
        
        # Use file locking for safe concurrent writes
        temp_file = self.progress_file.with_suffix('.tmp')
        with open(temp_file, 'w') as f:
            json.dump(self.progress, f, indent=2)
        temp_file.replace(self.progress_file)
        
    def process_range(
        self,
        csv_path: str,
        start_idx: int,
        end_idx: int,
        sequence_column: str = "sequence",
        id_column: Optional[str] = "gene"
    ):
        """
        Process a range of sequences
        
        Args:
            csv_path: Path to CSV file
            start_idx: Start index (inclusive)
            end_idx: End index (exclusive)
            sequence_column: Column name for sequences
            id_column: Optional column for sequence IDs
        """
        # Load data
        logger.info(f"GPU {self.gpu_id}: Loading sequences from {csv_path}")
        df = pd.read_csv(csv_path)
        
        # Get subset for this GPU
        df_subset = df.iloc[start_idx:end_idx].copy()
        df_subset.reset_index(drop=False, inplace=True)
        df_subset.rename(columns={'index': 'original_index'}, inplace=True)
        
        sequences = df_subset[sequence_column].tolist()
        original_indices = df_subset['original_index'].tolist()
        ids = df_subset[id_column].tolist() if id_column and id_column in df_subset.columns else None
        
        self.stats['total_sequences'] = len(sequences)
        logger.info(f"GPU {self.gpu_id}: Processing sequences {start_idx} to {end_idx} ({len(sequences)} total)")
        
        # Filter already processed
        processed_set = set(self.progress['processed_indices'])
        sequences_to_process = []
        ids_to_process = []
        indices_to_process = []
        
        for i, (seq, orig_idx) in enumerate(zip(sequences, original_indices)):
            if orig_idx not in processed_set:
                # Also check if already cached
                if not self.cache.has_structure(seq):
                    sequences_to_process.append(seq)
                    if ids:
                        ids_to_process.append(ids[i])
                    indices_to_process.append(orig_idx)
                else:
                    self.stats['cached'] += 1
                    self.progress['processed_indices'].append(orig_idx)
            else:
                self.stats['skipped'] += 1
        
        logger.info(f"GPU {self.gpu_id}: {len(sequences_to_process)} sequences to compute, "
                   f"{self.stats['cached']} cached, {self.stats['skipped']} skipped")
        
        # Process sequences
        self._process_sequences(sequences_to_process, ids_to_process, indices_to_process)
        
        # Final save
        self._save_progress()
        
        # Print summary
        self._print_summary()
    
    def _process_sequences(
        self,
        sequences: List[str],
        ids: Optional[List[str]],
        original_indices: List[int]
    ):
        """Process a list of sequences"""
        if not sequences:
            logger.info(f"GPU {self.gpu_id}: No sequences to process")
            return
            
        start_time = time.time()
        
        # Progress bar
        pbar = tqdm(
            total=len(sequences),
            desc=f"GPU {self.gpu_id}",
            position=int(self.gpu_id) if self.gpu_id.isdigit() else 0,
            leave=True
        )
        
        for i, (seq, idx) in enumerate(zip(sequences, original_indices)):
            seq_id = ids[i] if ids else f"seq_{idx}"
            
            # Double-check if already cached (in case another GPU processed it)
            if self.cache.has_structure(seq):
                self.stats['cached'] += 1
                self.progress['processed_indices'].append(idx)
                pbar.update(1)
                continue
            
            # Predict structure
            success = False
            for retry in range(self.max_retries):
                try:
                    # Predict with ESMFold
                    structure_data = self.esmfold.predict_structure(seq)
                    
                    # Cache the structure
                    metadata = {
                        'sequence_id': seq_id,
                        'sequence_length': len(seq),
                        'gpu_id': self.gpu_id,
                        'prediction_time': datetime.now().isoformat()
                    }
                    
                    self.cache.save_structure(seq, structure_data, metadata)
                    self.stats['computed'] += 1
                    success = True
                    break
                    
                except torch.cuda.OutOfMemoryError:
                    logger.warning(f"GPU {self.gpu_id}: OOM for sequence {seq_id} (length={len(seq)})")
                    torch.cuda.empty_cache()
                    
                    # Skip very long sequences after OOM
                    if len(seq) > 700:
                        logger.info(f"GPU {self.gpu_id}: Skipping long sequence {seq_id}")
                        break
                        
                except Exception as e:
                    logger.warning(f"GPU {self.gpu_id}: Error for {seq_id}: {e}")
                    if retry == self.max_retries - 1:
                        logger.error(f"GPU {self.gpu_id}: Failed after {self.max_retries} attempts")
            
            if not success:
                self.stats['failed'] += 1
                self.progress['failed_sequences'].append({
                    'index': idx,
                    'id': seq_id,
                    'length': len(seq),
                    'gpu_id': self.gpu_id
                })
            
            # Update progress
            self.progress['processed_indices'].append(idx)
            pbar.update(1)
            
            # Save checkpoint
            if (i + 1) % self.checkpoint_interval == 0:
                self._save_progress()
                
                # Print intermediate stats
                elapsed = time.time() - start_time
                avg_time = elapsed / (i + 1)
                pbar.set_postfix({
                    'computed': self.stats['computed'],
                    'failed': self.stats['failed'],
                    'avg_time': f'{avg_time:.1f}s'
                })
        
        pbar.close()
        
        self.stats['total_time'] = time.time() - start_time
        if self.stats['computed'] > 0:
            self.stats['avg_time_per_seq'] = self.stats['total_time'] / self.stats['computed']
    
    def _print_summary(self):
        """Print processing summary"""
        print(f"\n{'='*60}")
        print(f"GPU {self.gpu_id} PROCESSING COMPLETE")
        print(f"{'='*60}")
        print(f"Total sequences:     {self.stats['total_sequences']}")
        print(f"Already cached:      {self.stats['cached']}")
        print(f"Newly computed:      {self.stats['computed']}")
        print(f"Failed:              {self.stats['failed']}")
        print(f"Skipped:             {self.stats['skipped']}")
        
        if self.stats['computed'] > 0:
            print(f"\nTotal time:          {self.stats['total_time']:.1f} seconds")
            print(f"Avg time per seq:    {self.stats['avg_time_per_seq']:.2f} seconds")
        
        if self.progress['failed_sequences']:
            print(f"\nFailed sequences: {len(self.progress['failed_sequences'])}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Parallel structure precomputation"
    )
    
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="Path to CSV file with sequences"
    )
    
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="cache/structures",
        help="Directory for structure cache"
    )
    
    parser.add_argument(
        "--start-idx",
        type=int,
        required=True,
        help="Start index (inclusive)"
    )
    
    parser.add_argument(
        "--end-idx",
        type=int,
        required=True,
        help="End index (exclusive)"
    )
    
    parser.add_argument(
        "--gpu-id",
        type=str,
        default=None,
        help="GPU ID for tracking"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use"
    )
    
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=10,
        help="Save checkpoint every N sequences"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger(level=args.log_level)
    
    # Create precomputer
    precomputer = ParallelStructurePrecomputer(
        cache_dir=args.cache_dir,
        device=args.device,
        gpu_id=args.gpu_id,
        checkpoint_interval=args.checkpoint_interval
    )
    
    # Process range
    precomputer.process_range(
        csv_path=args.csv,
        start_idx=args.start_idx,
        end_idx=args.end_idx
    )


if __name__ == "__main__":
    main()