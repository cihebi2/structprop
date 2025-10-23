"""
Structure cache management system for efficient PDB structure storage and retrieval
"""

import os
import pickle
import json
import hashlib
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional, Union, List, Tuple
from datetime import datetime
import gzip
import shutil
from tqdm import tqdm

from ..utils.logger import get_logger

logger = get_logger(__name__)


class StructureCache:
    """
    Manages caching of protein structures to disk for efficient access
    
    Features:
    - Multiple format support (pickle, npz, pdb)
    - Compression support
    - Memory-mapped arrays for large datasets
    - Cache validation and repair
    - Batch operations
    """
    
    def __init__(
        self,
        cache_dir: str = "cache/structures",
        format: str = "pickle",  # pickle, npz, pdb
        compression: bool = True,
        memory_map: bool = False,
        max_cache_size_gb: float = 100.0
    ):
        """
        Initialize structure cache
        
        Args:
            cache_dir: Directory to store cached structures
            format: Storage format ('pickle', 'npz', 'pdb')
            compression: Whether to compress cached files
            memory_map: Use memory mapping for large files
            max_cache_size_gb: Maximum cache size in GB
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.format = format
        self.compression = compression
        self.memory_map = memory_map
        self.max_cache_size_gb = max_cache_size_gb
        
        # Cache index file
        self.index_file = self.cache_dir / "cache_index.json"
        self.index = self._load_index()
        
        # Statistics
        self.stats_file = self.cache_dir / "cache_stats.json"
        self.stats = self._load_stats()
        
        logger.info(f"Initialized StructureCache at {self.cache_dir}")
        logger.info(f"Format: {format}, Compression: {compression}")
        logger.info(f"Cached structures: {len(self.index)}")
    
    def _load_index(self) -> Dict:
        """Load cache index from disk"""
        if self.index_file.exists():
            with open(self.index_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_index(self):
        """Save cache index to disk"""
        with open(self.index_file, 'w') as f:
            json.dump(self.index, f, indent=2)
    
    def _load_stats(self) -> Dict:
        """Load cache statistics"""
        if self.stats_file.exists():
            with open(self.stats_file, 'r') as f:
                return json.load(f)
        return {
            'total_structures': 0,
            'total_size_mb': 0,
            'last_updated': None,
            'format_counts': {},
            'access_counts': {}
        }
    
    def _save_stats(self):
        """Save cache statistics"""
        self.stats['last_updated'] = datetime.now().isoformat()
        with open(self.stats_file, 'w') as f:
            json.dump(self.stats, f, indent=2)
    
    def _get_cache_key(self, sequence: str) -> str:
        """Generate cache key from sequence"""
        return hashlib.md5(sequence.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get file path for cache key"""
        # Use subdirectories to avoid too many files in one directory
        subdir = self.cache_dir / cache_key[:2] / cache_key[2:4]
        subdir.mkdir(parents=True, exist_ok=True)
        
        ext = {
            'pickle': '.pkl',
            'npz': '.npz',
            'pdb': '.pdb'
        }[self.format]
        
        if self.compression and self.format != 'pdb':
            ext += '.gz'
        
        return subdir / f"{cache_key}{ext}"
    
    def has_structure(self, sequence: str) -> bool:
        """Check if structure is cached"""
        cache_key = self._get_cache_key(sequence)
        return cache_key in self.index
    
    def save_structure(
        self,
        sequence: str,
        structure_data: Dict[str, Union[torch.Tensor, np.ndarray]],
        metadata: Optional[Dict] = None
    ):
        """
        Save structure to cache
        
        Args:
            sequence: Protein sequence
            structure_data: Structure data dictionary
            metadata: Optional metadata
        """
        cache_key = self._get_cache_key(sequence)
        cache_path = self._get_cache_path(cache_key)
        
        # Convert tensors to numpy for storage
        save_data = {}
        for key, value in structure_data.items():
            if isinstance(value, torch.Tensor):
                save_data[key] = value.cpu().numpy()
            else:
                save_data[key] = value
        
        # Add metadata
        save_data['_metadata'] = metadata or {}
        save_data['_metadata']['sequence'] = sequence
        save_data['_metadata']['timestamp'] = datetime.now().isoformat()
        
        # Save based on format
        if self.format == 'pickle':
            self._save_pickle(cache_path, save_data)
        elif self.format == 'npz':
            self._save_npz(cache_path, save_data)
        elif self.format == 'pdb':
            self._save_pdb(cache_path, save_data)
        
        # Update index
        file_size_mb = cache_path.stat().st_size / (1024 * 1024)
        self.index[cache_key] = {
            'path': str(cache_path.relative_to(self.cache_dir)),
            'sequence_length': len(sequence),
            'timestamp': datetime.now().isoformat(),
            'size_mb': file_size_mb,
            'format': self.format
        }
        self._save_index()
        
        # Update stats
        self.stats['total_structures'] += 1
        self.stats['total_size_mb'] += file_size_mb
        self.stats['format_counts'][self.format] = \
            self.stats['format_counts'].get(self.format, 0) + 1
        self._save_stats()
        
        logger.debug(f"Saved structure for sequence (length={len(sequence)}) to cache")
    
    def load_structure(
        self,
        sequence: str,
        return_tensors: bool = True
    ) -> Optional[Dict[str, Union[torch.Tensor, np.ndarray]]]:
        """
        Load structure from cache
        
        Args:
            sequence: Protein sequence
            return_tensors: Whether to return PyTorch tensors
            
        Returns:
            Structure data dictionary or None if not cached
        """
        cache_key = self._get_cache_key(sequence)
        
        if cache_key not in self.index:
            return None
        
        cache_info = self.index[cache_key]
        cache_path = self.cache_dir / cache_info['path']
        
        if not cache_path.exists():
            logger.warning(f"Cache file missing: {cache_path}")
            del self.index[cache_key]
            self._save_index()
            return None
        
        # Load based on format
        if self.format == 'pickle':
            data = self._load_pickle(cache_path)
        elif self.format == 'npz':
            data = self._load_npz(cache_path)
        elif self.format == 'pdb':
            data = self._load_pdb(cache_path)
        
        # Convert to tensors if requested
        if return_tensors and data is not None:
            tensor_data = {}
            for key, value in data.items():
                if key.startswith('_'):  # Skip metadata
                    tensor_data[key] = value
                elif isinstance(value, np.ndarray):
                    tensor_data[key] = torch.from_numpy(value)
                else:
                    tensor_data[key] = value
            data = tensor_data
        
        # Update access count
        self.stats['access_counts'][cache_key] = \
            self.stats['access_counts'].get(cache_key, 0) + 1
        
        return data
    
    def _save_pickle(self, path: Path, data: Dict):
        """Save data as pickle"""
        if self.compression:
            with gzip.open(path, 'wb') as f:
                pickle.dump(data, f)
        else:
            with open(path, 'wb') as f:
                pickle.dump(data, f)
    
    def _load_pickle(self, path: Path) -> Dict:
        """Load data from pickle"""
        if path.suffix == '.gz':
            with gzip.open(path, 'rb') as f:
                return pickle.load(f)
        else:
            with open(path, 'rb') as f:
                return pickle.load(f)
    
    def _save_npz(self, path: Path, data: Dict):
        """Save data as npz"""
        # Separate arrays and metadata
        arrays = {}
        metadata = {}
        
        for key, value in data.items():
            if isinstance(value, (np.ndarray, torch.Tensor)):
                if isinstance(value, torch.Tensor):
                    value = value.cpu().numpy()
                arrays[key] = value
            else:
                metadata[key] = value
        
        # Save arrays
        if self.compression:
            np.savez_compressed(path, **arrays)
        else:
            np.savez(path, **arrays)
        
        # Save metadata separately
        metadata_path = path.with_suffix('.meta.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f)
    
    def _load_npz(self, path: Path) -> Dict:
        """Load data from npz"""
        # Load arrays
        if self.memory_map:
            arrays = np.load(path, mmap_mode='r')
        else:
            arrays = np.load(path)
        
        data = dict(arrays)
        
        # Load metadata
        metadata_path = path.with_suffix('.meta.json')
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                data.update(metadata)
        
        return data
    
    def _save_pdb(self, path: Path, data: Dict):
        """Save structure as PDB file"""
        # This would require Bio.PDB or similar
        # For now, just save the coordinates
        if 'positions' in data:
            positions = data['positions']
            if isinstance(positions, torch.Tensor):
                positions = positions.cpu().numpy()
            
            # Simple PDB format (would need proper implementation)
            with open(path, 'w') as f:
                f.write("REMARK   Generated by StructureCache\n")
                # Add actual PDB writing logic here
    
    def _load_pdb(self, path: Path) -> Dict:
        """Load structure from PDB file"""
        # This would require Bio.PDB or similar
        # For now, return empty dict
        return {}
    
    def batch_save(
        self,
        sequences: List[str],
        structures: List[Dict],
        show_progress: bool = True
    ):
        """
        Save multiple structures in batch
        
        Args:
            sequences: List of sequences
            structures: List of structure dictionaries
            show_progress: Show progress bar
        """
        iterator = zip(sequences, structures)
        if show_progress:
            iterator = tqdm(iterator, total=len(sequences), desc="Caching structures")
        
        for seq, struct in iterator:
            self.save_structure(seq, struct)
    
    def batch_load(
        self,
        sequences: List[str],
        return_tensors: bool = True
    ) -> List[Optional[Dict]]:
        """
        Load multiple structures in batch
        
        Args:
            sequences: List of sequences
            return_tensors: Whether to return tensors
            
        Returns:
            List of structure dictionaries (None for uncached)
        """
        results = []
        for seq in sequences:
            results.append(self.load_structure(seq, return_tensors))
        return results
    
    def clear_cache(self, confirm: bool = False):
        """Clear all cached structures"""
        if not confirm:
            logger.warning("Cache clear requested but not confirmed")
            return
        
        # Remove cache directory
        shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Reset index and stats
        self.index = {}
        self.stats = self._load_stats()
        self._save_index()
        self._save_stats()
        
        logger.info("Cache cleared")
    
    def validate_cache(self, repair: bool = False) -> Tuple[int, int]:
        """
        Validate cache integrity
        
        Args:
            repair: Whether to repair broken entries
            
        Returns:
            Tuple of (valid_count, invalid_count)
        """
        valid_count = 0
        invalid_count = 0
        invalid_keys = []
        
        for cache_key, info in tqdm(self.index.items(), desc="Validating cache"):
            cache_path = self.cache_dir / info['path']
            
            if not cache_path.exists():
                invalid_count += 1
                invalid_keys.append(cache_key)
                logger.debug(f"Missing cache file: {cache_path}")
            else:
                # Try to load the file
                try:
                    if self.format == 'pickle':
                        self._load_pickle(cache_path)
                    elif self.format == 'npz':
                        self._load_npz(cache_path)
                    valid_count += 1
                except Exception as e:
                    invalid_count += 1
                    invalid_keys.append(cache_key)
                    logger.debug(f"Corrupted cache file: {cache_path}, {e}")
        
        if repair and invalid_keys:
            logger.info(f"Repairing {len(invalid_keys)} invalid entries")
            for key in invalid_keys:
                del self.index[key]
            self._save_index()
        
        logger.info(f"Cache validation: {valid_count} valid, {invalid_count} invalid")
        return valid_count, invalid_count
    
    def get_statistics(self) -> Dict:
        """Get cache statistics"""
        # Calculate current cache size
        total_size = 0
        for cache_key, info in self.index.items():
            total_size += info.get('size_mb', 0)
        
        self.stats['total_size_mb'] = total_size
        self.stats['total_structures'] = len(self.index)
        
        # Get sequence length distribution
        lengths = [info['sequence_length'] for info in self.index.values()]
        if lengths:
            self.stats['length_stats'] = {
                'min': min(lengths),
                'max': max(lengths),
                'mean': np.mean(lengths),
                'std': np.std(lengths)
            }
        
        return self.stats
    
    def cleanup_old_entries(self, days: int = 30):
        """Remove cache entries older than specified days"""
        cutoff = datetime.now().timestamp() - (days * 24 * 3600)
        removed = 0
        
        for cache_key in list(self.index.keys()):
            info = self.index[cache_key]
            timestamp = datetime.fromisoformat(info['timestamp']).timestamp()
            
            if timestamp < cutoff:
                # Remove file
                cache_path = self.cache_dir / info['path']
                if cache_path.exists():
                    cache_path.unlink()
                
                # Remove from index
                del self.index[cache_key]
                removed += 1
        
        if removed > 0:
            self._save_index()
            logger.info(f"Removed {removed} old cache entries")
        
        return removed