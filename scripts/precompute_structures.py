#!/usr/bin/env python3
"""
Precompute and cache protein structures using ESMFold
Supports batch processing, error recovery, and progress tracking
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

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.models.esmfold_wrapper import ESMFoldWrapper
from structdiff.data.structure_cache import StructureCache
from structdiff.utils.logger import setup_logger, get_logger

logger = get_logger(__name__)


class StructurePrecomputer:
    """
    Precompute structures for sequences and cache them
    """
    
    def __init__(
        self,
        cache_dir: str = "cache/structures",
        batch_size: int = 1,
        device: str = "cuda",
        max_retries: int = 3,
        checkpoint_interval: int = 100
    ):
        """
        Initialize structure precomputer
        
        Args:
            cache_dir: Directory for structure cache
            batch_size: Batch size for processing
            device: Device to use (cuda/cpu)
            max_retries: Maximum retries for failed predictions
            checkpoint_interval: Save progress every N sequences
        """
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_retries = max_retries
        self.checkpoint_interval = checkpoint_interval
        
        # Initialize cache
        self.cache = StructureCache(
            cache_dir=cache_dir,
            format="pickle",
            compression=True
        )
        
        # Initialize ESMFold
        logger.info("Initializing ESMFold...")
        self.esmfold = ESMFoldWrapper(device=self.device)
        
        if not self.esmfold.available:
            logger.error("ESMFold is not available. Please check installation.")
            sys.exit(1)
        
        # Progress tracking
        self.progress_file = self.cache_dir / "precompute_progress.json"
        self.progress = self._load_progress()
        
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
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        return {
            'processed_indices': [],
            'failed_sequences': [],
            'last_checkpoint': None
        }
    
    def _save_progress(self):
        """Save progress checkpoint"""
        self.progress['last_checkpoint'] = datetime.now().isoformat()
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)
    
    def precompute_from_csv(
        self,
        csv_path: str,
        sequence_column: str = "sequence",
        id_column: Optional[str] = "gene",
        resume: bool = True,
        max_sequences: Optional[int] = None
    ):
        """
        Precompute structures from CSV file
        
        Args:
            csv_path: Path to CSV file
            sequence_column: Column name for sequences
            id_column: Optional column for sequence IDs
            resume: Resume from checkpoint
            max_sequences: Maximum sequences to process
        """
        # Load data
        logger.info(f"Loading sequences from {csv_path}")
        df = pd.read_csv(csv_path)
        
        if sequence_column not in df.columns:
            logger.error(f"Column '{sequence_column}' not found in CSV")
            return
        
        sequences = df[sequence_column].tolist()
        ids = df[id_column].tolist() if id_column and id_column in df.columns else None
        
        # Apply max_sequences limit
        if max_sequences:
            sequences = sequences[:max_sequences]
            if ids:
                ids = ids[:max_sequences]
        
        self.stats['total_sequences'] = len(sequences)
        logger.info(f"Found {len(sequences)} sequences to process")
        
        # Filter already processed if resuming
        if resume and self.progress['processed_indices']:
            processed_set = set(self.progress['processed_indices'])
            sequences_to_process = []
            ids_to_process = []
            indices_to_process = []
            
            for i, seq in enumerate(sequences):
                if i not in processed_set:
                    sequences_to_process.append(seq)
                    if ids:
                        ids_to_process.append(ids[i])
                    indices_to_process.append(i)
                else:
                    self.stats['skipped'] += 1
            
            logger.info(f"Resuming: Skipping {self.stats['skipped']} already processed sequences")
            sequences = sequences_to_process
            ids = ids_to_process if ids else None
            original_indices = indices_to_process
        else:
            original_indices = list(range(len(sequences)))
        
        # Process sequences
        self._process_sequences(sequences, ids, original_indices)
        
        # Final report
        self._print_final_report()
    
    def _process_sequences(
        self,
        sequences: List[str],
        ids: Optional[List[str]],
        original_indices: List[int]
    ):
        """Process a list of sequences"""
        start_time = time.time()
        
        # Progress bar
        pbar = tqdm(total=len(sequences), desc="Processing sequences")
        
        for i, (seq, idx) in enumerate(zip(sequences, original_indices)):
            seq_id = ids[i] if ids else f"seq_{idx}"
            
            # Check if already cached
            if self.cache.has_structure(seq):
                self.stats['cached'] += 1
                logger.debug(f"Structure already cached for {seq_id}")
                pbar.update(1)
                self.progress['processed_indices'].append(idx)
                continue
            
            # Predict structure
            success = False
            for retry in range(self.max_retries):
                try:
                    logger.debug(f"Predicting structure for {seq_id} (attempt {retry + 1})")
                    
                    # Predict with ESMFold
                    structure_data = self.esmfold.predict_structure(seq)
                    
                    # Cache the structure
                    metadata = {
                        'sequence_id': seq_id,
                        'sequence_length': len(seq),
                        'prediction_time': datetime.now().isoformat()
                    }
                    
                    self.cache.save_structure(seq, structure_data, metadata)
                    self.stats['computed'] += 1
                    success = True
                    break
                    
                except torch.cuda.OutOfMemoryError:
                    logger.warning(f"GPU OOM for sequence {seq_id} (length={len(seq)})")
                    torch.cuda.empty_cache()
                    
                    # Try with CPU for long sequences
                    if len(seq) > 500 and self.device.type == 'cuda':
                        logger.info("Switching to CPU for long sequence")
                        self.esmfold.model = self.esmfold.model.cpu()
                        self.esmfold.device = torch.device('cpu')
                        continue
                    
                except Exception as e:
                    logger.warning(f"Error predicting structure for {seq_id}: {e}")
                    if retry == self.max_retries - 1:
                        logger.error(f"Failed after {self.max_retries} attempts")
                        traceback.print_exc()
            
            if not success:
                self.stats['failed'] += 1
                self.progress['failed_sequences'].append({
                    'index': idx,
                    'id': seq_id,
                    'length': len(seq)
                })
            
            # Update progress
            self.progress['processed_indices'].append(idx)
            pbar.update(1)
            
            # Save checkpoint
            if (i + 1) % self.checkpoint_interval == 0:
                self._save_progress()
                self.cache._save_index()
                logger.info(f"Checkpoint saved at sequence {i + 1}")
                
                # Print intermediate stats
                elapsed = time.time() - start_time
                avg_time = elapsed / (i + 1)
                logger.info(f"Progress: Computed={self.stats['computed']}, "
                          f"Cached={self.stats['cached']}, "
                          f"Failed={self.stats['failed']}, "
                          f"Avg time={avg_time:.2f}s/seq")
        
        pbar.close()
        
        # Final save
        self._save_progress()
        self.stats['total_time'] = time.time() - start_time
        if self.stats['computed'] > 0:
            self.stats['avg_time_per_seq'] = self.stats['total_time'] / self.stats['computed']
    
    def _print_final_report(self):
        """Print final processing report"""
        print("\n" + "="*60)
        print("STRUCTURE PRECOMPUTATION COMPLETE")
        print("="*60)
        
        print(f"\nTotal sequences:     {self.stats['total_sequences']}")
        print(f"Already cached:      {self.stats['cached']}")
        print(f"Newly computed:      {self.stats['computed']}")
        print(f"Failed:              {self.stats['failed']}")
        print(f"Skipped (resumed):   {self.stats['skipped']}")
        
        if self.stats['computed'] > 0:
            print(f"\nTotal time:          {self.stats['total_time']:.1f} seconds")
            print(f"Avg time per seq:    {self.stats['avg_time_per_seq']:.2f} seconds")
        
        # Cache statistics
        cache_stats = self.cache.get_statistics()
        print(f"\nCache statistics:")
        print(f"Total structures:    {cache_stats['total_structures']}")
        print(f"Cache size:          {cache_stats['total_size_mb']:.1f} MB")
        
        if 'length_stats' in cache_stats:
            print(f"Sequence lengths:    {cache_stats['length_stats']['min']}-"
                  f"{cache_stats['length_stats']['max']} "
                  f"(mean={cache_stats['length_stats']['mean']:.1f})")
        
        # Failed sequences
        if self.progress['failed_sequences']:
            print(f"\nFailed sequences ({len(self.progress['failed_sequences'])}):")
            for failed in self.progress['failed_sequences'][:5]:
                print(f"  - {failed['id']} (length={failed['length']})")
            if len(self.progress['failed_sequences']) > 5:
                print(f"  ... and {len(self.progress['failed_sequences']) - 5} more")
        
        # Save final report
        report_path = self.cache_dir / "precompute_report.json"
        report = {
            'statistics': self.stats,
            'cache_stats': cache_stats,
            'failed_sequences': self.progress['failed_sequences'],
            'timestamp': datetime.now().isoformat()
        }
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nDetailed report saved to: {report_path}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Precompute protein structures using ESMFold"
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
        "--sequence-column",
        type=str,
        default="sequence",
        help="Column name for sequences"
    )
    
    parser.add_argument(
        "--id-column",
        type=str,
        default="gene",
        help="Column name for sequence IDs"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for processing"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use"
    )
    
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Maximum number of sequences to process"
    )
    
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh, don't resume from checkpoint"
    )
    
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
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
    precomputer = StructurePrecomputer(
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        device=args.device,
        checkpoint_interval=args.checkpoint_interval
    )
    
    # Run precomputation
    precomputer.precompute_from_csv(
        csv_path=args.csv,
        sequence_column=args.sequence_column,
        id_column=args.id_column,
        resume=not args.no_resume,
        max_sequences=args.max_sequences
    )


if __name__ == "__main__":
    main()