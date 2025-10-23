"""
ESol Dataset for protein solubility regression
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from typing import Dict, Optional

from ..utils.logger import get_logger

logger = get_logger(__name__)


class ESolDataset(Dataset):
    """
    Dataset for ESol protein solubility prediction
    
    Data format:
    - index: sample index
    - gene: gene name
    - solubility: solubility value (0-1 continuous)
    - sequence: protein amino acid sequence
    """
    
    def __init__(
        self,
        data_path: str,
        tokenizer_name: str = 'facebook/esm2_t6_8M_UR50D',
        max_length: int = 512,
        min_length: int = 10,
        is_training: bool = True,
        normalize_targets: bool = False
    ):
        """
        Initialize ESol dataset
        
        Args:
            data_path: Path to CSV file
            tokenizer_name: Name of the tokenizer to use
            max_length: Maximum sequence length
            min_length: Minimum sequence length
            is_training: Whether this is for training
            normalize_targets: Whether to normalize solubility values
        """
        self.data_path = data_path
        self.max_length = max_length
        self.min_length = min_length
        self.is_training = is_training
        self.normalize_targets = normalize_targets
        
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
        
        # Extract sequences and targets
        self.sequences = self.data['sequence'].tolist()
        self.solubilities = self.data['solubility'].values.astype(np.float32)
        self.genes = self.data['gene'].tolist()
        
        # Compute statistics
        self.mean_solubility = self.solubilities.mean()
        self.std_solubility = self.solubilities.std()
        
        logger.info(f"Solubility statistics: mean={self.mean_solubility:.3f}, std={self.std_solubility:.3f}")
        logger.info(f"Solubility range: [{self.solubilities.min():.3f}, {self.solubilities.max():.3f}]")
        
        # Normalize if requested
        if self.normalize_targets:
            self.solubilities = (self.solubilities - self.mean_solubility) / (self.std_solubility + 1e-6)
            logger.info("Normalized solubility targets")
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single item from the dataset
        
        Returns:
            Dict containing:
            - gene: gene name
            - sequence: raw sequence string
            - input_ids: tokenized sequence
            - attention_mask: attention mask for padding
            - solubility: target solubility value
            - seq_length: actual sequence length
        """
        sequence = self.sequences[idx]
        solubility = self.solubilities[idx]
        gene = self.genes[idx]
        
        # Tokenize sequence
        encoding = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=self.max_length + 2,  # +2 for CLS and SEP tokens
            return_tensors='pt'
        )
        
        return {
            'gene': gene,
            'sequence': sequence,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'solubility': torch.tensor(solubility, dtype=torch.float32),
            'seq_length': len(sequence)
        }
    
    def denormalize(self, normalized_values: np.ndarray) -> np.ndarray:
        """
        Denormalize solubility values
        
        Args:
            normalized_values: Normalized solubility values
            
        Returns:
            Original scale solubility values
        """
        if self.normalize_targets:
            return normalized_values * self.std_solubility + self.mean_solubility
        return normalized_values
    
    def get_statistics(self) -> Dict[str, float]:
        """
        Get dataset statistics
        
        Returns:
            Dictionary with statistics
        """
        return {
            'num_samples': len(self),
            'mean_solubility': float(self.mean_solubility),
            'std_solubility': float(self.std_solubility),
            'min_solubility': float(self.solubilities.min()),
            'max_solubility': float(self.solubilities.max()),
            'mean_seq_length': np.mean([len(seq) for seq in self.sequences]),
            'max_seq_length': max([len(seq) for seq in self.sequences]),
            'min_seq_length': min([len(seq) for seq in self.sequences])
        }


class ESolCollator:
    """
    Custom collator for ESol dataset to handle variable length sequences
    """
    
    def __init__(self, pad_token_id: int = 1):
        self.pad_token_id = pad_token_id
    
    def __call__(self, batch: list) -> Dict[str, torch.Tensor]:
        """
        Collate batch of samples
        
        Args:
            batch: List of samples from dataset
            
        Returns:
            Batched tensors
        """
        # Stack tensors
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        solubilities = torch.stack([item['solubility'] for item in batch])
        
        # Keep metadata as lists
        genes = [item['gene'] for item in batch]
        sequences = [item['sequence'] for item in batch]
        seq_lengths = torch.tensor([item['seq_length'] for item in batch])
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'solubility': solubilities,
            'genes': genes,
            'sequences': sequences,
            'seq_lengths': seq_lengths
        }


def create_esol_dataloaders(
    train_path: str,
    test_path: str,
    tokenizer_name: str = 'facebook/esm2_t6_8M_UR50D',
    batch_size: int = 16,
    max_length: int = 512,
    num_workers: int = 4,
    normalize_targets: bool = False
):
    """
    Create train and test dataloaders for ESol dataset
    
    Args:
        train_path: Path to training CSV
        test_path: Path to test CSV
        tokenizer_name: Tokenizer to use
        batch_size: Batch size
        max_length: Maximum sequence length
        num_workers: Number of data loading workers
        normalize_targets: Whether to normalize targets
        
    Returns:
        train_loader, test_loader, train_dataset, test_dataset
    """
    from torch.utils.data import DataLoader
    
    # Create datasets
    train_dataset = ESolDataset(
        train_path,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        is_training=True,
        normalize_targets=normalize_targets
    )
    
    test_dataset = ESolDataset(
        test_path,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        is_training=False,
        normalize_targets=normalize_targets
    )
    
    # Use same normalization statistics from training
    if normalize_targets:
        test_dataset.mean_solubility = train_dataset.mean_solubility
        test_dataset.std_solubility = train_dataset.std_solubility
        test_dataset.solubilities = (
            test_dataset.solubilities - train_dataset.mean_solubility
        ) / (train_dataset.std_solubility + 1e-6)
    
    # Create collator
    collator = ESolCollator()
    
    # Create dataloaders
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
    
    logger.info(f"Created dataloaders: train={len(train_loader)} batches, test={len(test_loader)} batches")
    
    return train_loader, test_loader, train_dataset, test_dataset