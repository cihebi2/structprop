"""
Enhanced ESol Dataset with structure caching and advanced features
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import Dict, Optional, List, Tuple, Union
import random
from pathlib import Path

from .structure_cache import StructureCache
from ..models.esmfold_wrapper import ESMFoldWrapper
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ESolDatasetEnhanced(Dataset):
    """
    Enhanced ESol dataset with structure support
    
    Features:
    - Structure caching for efficient loading
    - Dynamic structure prediction if not cached
    - Data augmentation options
    - Multi-modal features (sequence + structure)
    - Efficient batch collation
    """
    
    def __init__(
        self,
        data_path: str,
        tokenizer_name: str = 'facebook/esm2_t6_8M_UR50D',
        max_length: int = 512,
        min_length: int = 10,
        is_training: bool = True,
        normalize_targets: bool = False,
        # Structure options
        use_structures: bool = True,
        structure_cache_dir: str = "cache/structures",
        predict_missing_structures: bool = False,
        # Augmentation options
        augment_sequences: bool = False,
        mask_probability: float = 0.15,
        noise_std: float = 0.01,
        # Feature options
        extract_secondary_structure: bool = False,
        extract_contact_map: bool = False,
        extract_distance_matrix: bool = False
    ):
        """
        Initialize enhanced dataset
        
        Args:
            data_path: Path to CSV file
            tokenizer_name: Tokenizer to use
            max_length: Maximum sequence length
            min_length: Minimum sequence length
            is_training: Whether this is training data
            normalize_targets: Normalize solubility values
            use_structures: Whether to load structures
            structure_cache_dir: Directory for structure cache
            predict_missing_structures: Predict structures if not cached
            augment_sequences: Apply sequence augmentation
            mask_probability: Probability of masking tokens
            noise_std: Standard deviation for noise injection
            extract_secondary_structure: Extract secondary structure features
            extract_contact_map: Extract contact map
            extract_distance_matrix: Extract distance matrix
        """
        self.data_path = data_path
        self.max_length = max_length
        self.min_length = min_length
        self.is_training = is_training
        self.normalize_targets = normalize_targets
        
        # Structure settings
        self.use_structures = use_structures
        self.predict_missing_structures = predict_missing_structures
        
        # Augmentation settings
        self.augment_sequences = augment_sequences and is_training
        self.mask_probability = mask_probability
        self.noise_std = noise_std
        
        # Feature extraction settings
        self.extract_secondary_structure = extract_secondary_structure
        self.extract_contact_map = extract_contact_map
        self.extract_distance_matrix = extract_distance_matrix
        
        # Load tokenizer
        logger.info(f"Loading tokenizer: {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Load data
        logger.info(f"Loading ESol dataset from {data_path}")
        self.data = pd.read_csv(data_path)
        
        # Filter by sequence length
        original_size = len(self.data)
        self.data = self.data[
            (self.data['sequence'].str.len() >= min_length) &
            (self.data['sequence'].str.len() <= max_length)
        ].reset_index(drop=True)
        
        filtered_size = len(self.data)
        logger.info(f"Filtered sequences: {original_size} -> {filtered_size}")
        
        # Extract data
        self.sequences = self.data['sequence'].tolist()
        self.solubilities = self.data['solubility'].values.astype(np.float32)
        self.genes = self.data['gene'].tolist()
        
        # Compute statistics
        self.mean_solubility = self.solubilities.mean()
        self.std_solubility = self.solubilities.std()
        
        logger.info(f"Solubility statistics: mean={self.mean_solubility:.3f}, "
                   f"std={self.std_solubility:.3f}")
        
        # Normalize if requested
        if self.normalize_targets:
            self.solubilities = (self.solubilities - self.mean_solubility) / (self.std_solubility + 1e-6)
            logger.info("Normalized solubility targets")
        
        # Initialize structure cache
        if self.use_structures:
            self.structure_cache = StructureCache(
                cache_dir=structure_cache_dir,
                format="pickle",
                compression=True
            )
            
            # Count cached structures
            cached_count = sum(1 for seq in self.sequences if self.structure_cache.has_structure(seq))
            logger.info(f"Cached structures: {cached_count}/{len(self.sequences)}")
            
            # Initialize ESMFold if needed
            if self.predict_missing_structures:
                self.esmfold = ESMFoldWrapper()
                if not self.esmfold.available:
                    logger.warning("ESMFold not available, disabling structure prediction")
                    self.predict_missing_structures = False
            else:
                self.esmfold = None
        else:
            self.structure_cache = None
            self.esmfold = None
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def get_all_targets(self) -> np.ndarray:
        """Get all target values as numpy array"""
        return self.targets
    
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str]]:
        """
        Get a single item with enhanced features
        
        Returns:
            Dictionary containing:
            - gene: Gene name
            - sequence: Raw sequence
            - input_ids: Tokenized sequence
            - attention_mask: Attention mask
            - solubility: Target value
            - structure_features: Optional structure features
        """
        sequence = self.sequences[idx]
        solubility = self.solubilities[idx]
        gene = self.genes[idx]
        
        # Apply sequence augmentation if training
        if self.augment_sequences:
            sequence = self._augment_sequence(sequence)
        
        # Tokenize sequence
        encoded = self.tokenizer(
            sequence,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        item = {
            'gene': gene,
            'sequence': sequence,
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'solubility': torch.tensor(solubility, dtype=torch.float32)
        }
        
        # Add structure features if available
        if self.use_structures:
            structure_features = self._get_structure_features(sequence)
            if structure_features is not None:
                item['structure_features'] = structure_features
        
        return item
    
    def _augment_sequence(self, sequence: str) -> str:
        """Apply sequence augmentation"""
        if random.random() < 0.5:  # 50% chance to augment
            # Random masking
            masked_seq = list(sequence)
            for i in range(len(masked_seq)):
                if random.random() < self.mask_probability:
                    masked_seq[i] = 'X'  # Mask token
            return ''.join(masked_seq)
        return sequence
    
    def _get_structure_features(self, sequence: str) -> Optional[Dict[str, torch.Tensor]]:
        """Get structure features from cache or prediction"""
        # Try to load from cache
        structure_data = None
        if self.structure_cache:
            structure_data = self.structure_cache.load_structure(sequence, return_tensors=True)
        
        # Predict if not cached and prediction is enabled
        if structure_data is None and self.predict_missing_structures and self.esmfold:
            try:
                logger.debug(f"Predicting structure for sequence (length={len(sequence)})")
                structure_data = self.esmfold.predict_structure(sequence)
                
                # Cache the prediction
                if structure_data and self.structure_cache:
                    self.structure_cache.save_structure(sequence, structure_data)
                    
            except Exception as e:
                logger.warning(f"Failed to predict structure: {e}")
                return None
        
        if structure_data is None:
            return None
        
        # Extract requested features
        features = {}
        
        # Basic structure features
        if 'positions' in structure_data:
            features['positions'] = structure_data['positions']
        
        if 'plddt' in structure_data:
            features['plddt'] = structure_data['plddt']
        
        # Extract additional features
        if self.extract_secondary_structure and 'secondary_structure' in structure_data:
            features['secondary_structure'] = structure_data['secondary_structure']
        
        if self.extract_contact_map:
            contact_map = self._compute_contact_map(structure_data.get('positions'))
            if contact_map is not None:
                features['contact_map'] = contact_map
        
        if self.extract_distance_matrix:
            distance_matrix = self._compute_distance_matrix(structure_data.get('positions'))
            if distance_matrix is not None:
                features['distance_matrix'] = distance_matrix
        
        return features if features else None
    
    def _compute_contact_map(
        self,
        positions: Optional[torch.Tensor],
        threshold: float = 8.0
    ) -> Optional[torch.Tensor]:
        """Compute contact map from positions"""
        if positions is None:
            return None
        
        try:
            # Use CA atoms (index 1 in the atom dimension)
            ca_positions = positions[:, 1, :]  # [L, 3]
            
            # Compute pairwise distances
            distances = torch.cdist(ca_positions, ca_positions)  # [L, L]
            
            # Create contact map
            contact_map = (distances < threshold).float()
            
            return contact_map
            
        except Exception as e:
            logger.debug(f"Failed to compute contact map: {e}")
            return None
    
    def _compute_distance_matrix(
        self,
        positions: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Compute distance matrix from positions"""
        if positions is None:
            return None
        
        try:
            # Use CA atoms
            ca_positions = positions[:, 1, :]  # [L, 3]
            
            # Compute pairwise distances
            distances = torch.cdist(ca_positions, ca_positions)  # [L, L]
            
            return distances
            
        except Exception as e:
            logger.debug(f"Failed to compute distance matrix: {e}")
            return None
    
    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        seq_lengths = [len(seq) for seq in self.sequences]
        
        stats = {
            'num_samples': len(self.sequences),
            'mean_solubility': float(self.mean_solubility),
            'std_solubility': float(self.std_solubility),
            'min_solubility': float(self.solubilities.min()),
            'max_solubility': float(self.solubilities.max()),
            'mean_seq_length': np.mean(seq_lengths),
            'max_seq_length': max(seq_lengths),
            'min_seq_length': min(seq_lengths)
        }
        
        # Add structure statistics if available
        if self.use_structures and self.structure_cache:
            cached_count = sum(1 for seq in self.sequences 
                             if self.structure_cache.has_structure(seq))
            stats['cached_structures'] = cached_count
            stats['cache_coverage'] = cached_count / len(self.sequences)
        
        return stats


class ESolCollatorEnhanced:
    """
    Enhanced collator for batching with structure features
    """
    
    def __init__(self, pad_structure_features: bool = True):
        """
        Initialize collator
        
        Args:
            pad_structure_features: Whether to pad structure features
        """
        self.pad_structure_features = pad_structure_features
    
    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collate batch with proper padding
        
        Args:
            batch: List of sample dictionaries
            
        Returns:
            Batched dictionary
        """
        # Stack basic features
        genes = [item['gene'] for item in batch]
        sequences = [item['sequence'] for item in batch]
        
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        solubilities = torch.stack([item['solubility'] for item in batch])
        
        collated = {
            'genes': genes,
            'sequences': sequences,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'solubility': solubilities
        }
        
        # Handle structure features if present
        has_structures = any('structure_features' in item for item in batch)
        
        if has_structures and self.pad_structure_features:
            structure_batch = self._collate_structure_features(batch)
            if structure_batch:
                collated['structure_features'] = structure_batch
        
        return collated
    
    def _collate_structure_features(self, batch: List[Dict]) -> Optional[Dict]:
        """Collate structure features with padding"""
        structure_features = {}
        
        # Collect all structure features
        for key in ['positions', 'plddt', 'contact_map', 'distance_matrix']:
            features = []
            for item in batch:
                if 'structure_features' in item and key in item['structure_features']:
                    features.append(item['structure_features'][key])
                else:
                    features.append(None)
            
            if any(f is not None for f in features):
                # Pad and stack features
                if key in ['positions']:
                    # 3D features [L, A, 3]
                    padded = self._pad_3d_features(features)
                elif key in ['contact_map', 'distance_matrix']:
                    # 2D features [L, L]
                    padded = self._pad_2d_features(features)
                else:
                    # 1D features [L]
                    padded = self._pad_1d_features(features)
                
                if padded is not None:
                    structure_features[key] = padded
        
        return structure_features if structure_features else None
    
    def _pad_1d_features(self, features: List[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
        """Pad 1D features to same length"""
        valid_features = [f for f in features if f is not None]
        if not valid_features:
            return None
        
        max_len = max(f.shape[0] for f in valid_features)
        padded = []
        
        for f in features:
            if f is None:
                # Create zero tensor
                padded.append(torch.zeros(max_len))
            else:
                # Pad if needed
                if f.shape[0] < max_len:
                    pad = torch.zeros(max_len - f.shape[0])
                    f = torch.cat([f, pad])
                padded.append(f)
        
        return torch.stack(padded)
    
    def _pad_2d_features(self, features: List[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
        """Pad 2D features to same size"""
        valid_features = [f for f in features if f is not None]
        if not valid_features:
            return None
        
        max_len = max(f.shape[0] for f in valid_features)
        padded = []
        
        for f in features:
            if f is None:
                padded.append(torch.zeros(max_len, max_len))
            else:
                if f.shape[0] < max_len:
                    # Pad both dimensions
                    pad_size = max_len - f.shape[0]
                    f = torch.nn.functional.pad(f, (0, pad_size, 0, pad_size))
                padded.append(f)
        
        return torch.stack(padded)
    
    def _pad_3d_features(self, features: List[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
        """Pad 3D features"""
        valid_features = [f for f in features if f is not None]
        if not valid_features:
            return None
        
        max_len = max(f.shape[0] for f in valid_features)
        atom_dim = valid_features[0].shape[1]
        coord_dim = valid_features[0].shape[2]
        
        padded = []
        
        for f in features:
            if f is None:
                padded.append(torch.zeros(max_len, atom_dim, coord_dim))
            else:
                if f.shape[0] < max_len:
                    pad_size = max_len - f.shape[0]
                    pad = torch.zeros(pad_size, atom_dim, coord_dim)
                    f = torch.cat([f, pad], dim=0)
                padded.append(f)
        
        return torch.stack(padded)


def create_enhanced_dataloaders(
    train_path: str,
    test_path: str,
    tokenizer_name: str = 'facebook/esm2_t6_8M_UR50D',
    batch_size: int = 16,
    max_length: int = 512,
    num_workers: int = 4,
    use_structures: bool = True,
    structure_cache_dir: str = "cache/structures",
    **dataset_kwargs
) -> Tuple[DataLoader, DataLoader, ESolDatasetEnhanced, ESolDatasetEnhanced]:
    """
    Create enhanced data loaders with structure support
    
    Returns:
        Tuple of (train_loader, test_loader, train_dataset, test_dataset)
    """
    # Create datasets
    train_dataset = ESolDatasetEnhanced(
        data_path=train_path,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        is_training=True,
        use_structures=use_structures,
        structure_cache_dir=structure_cache_dir,
        **dataset_kwargs
    )
    
    test_dataset = ESolDatasetEnhanced(
        data_path=test_path,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        is_training=False,
        use_structures=use_structures,
        structure_cache_dir=structure_cache_dir,
        **dataset_kwargs
    )
    
    # Create collator
    collator = ESolCollatorEnhanced(pad_structure_features=use_structures)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collator
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collator
    )
    
    logger.info(f"Created enhanced dataloaders: train={len(train_loader)} batches, "
               f"test={len(test_loader)} batches")
    
    return train_loader, test_loader, train_dataset, test_dataset