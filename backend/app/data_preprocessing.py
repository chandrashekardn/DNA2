"""
Data Preprocessing Module for DNA Sequences
Handles loading real sequences and data augmentation
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional, Union
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import random
import logging
from pathlib import Path
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
from collections import Counter

logger = logging.getLogger(__name__)

class DNASequencePreprocessor:
    """
    Advanced DNA sequence preprocessing with quality control and augmentation
    """
    
    def __init__(self, 
                 min_length: int = 50,
                 max_length: int = 131072,
                 quality_threshold: float = 0.8,
                 n_threshold: float = 0.1):
        self.min_length = min_length
        self.max_length = max_length
        self.quality_threshold = quality_threshold
        self.n_threshold = n_threshold
        self.valid_nucleotides = set('ATCGN')
        
    def validate_sequence(self, sequence: str) -> Tuple[bool, List[str]]:
        """Validate DNA sequence quality and composition"""
        errors = []
        
        # Check sequence length
        if len(sequence) < self.min_length:
            errors.append(f"Sequence too short: {len(sequence)} < {self.min_length}")
        if len(sequence) > self.max_length:
            errors.append(f"Sequence too long: {len(sequence)} > {self.max_length}")
            
        # Check for invalid characters
        invalid_chars = set(sequence.upper()) - self.valid_nucleotides
        if invalid_chars:
            errors.append(f"Invalid nucleotides found: {invalid_chars}")
            
        # Check N content
        n_content = sequence.upper().count('N') / len(sequence) if len(sequence) > 0 else 0
        if n_content > self.n_threshold:
            errors.append(f"Too many N's: {n_content:.2%} > {self.n_threshold:.2%}")
            
        # Check for low complexity regions
        complexity = self._calculate_complexity(sequence)
        if complexity < 0.3:  # Very low complexity threshold
            errors.append(f"Low complexity sequence: {complexity:.3f}")
            
        return len(errors) == 0, errors
    
    def _calculate_complexity(self, sequence: str) -> float:
        """Calculate sequence complexity using Shannon entropy"""
        if len(sequence) == 0:
            return 0.0
            
        # Count nucleotide frequencies
        counts = Counter(sequence.upper())
        total = len(sequence)
        
        # Calculate Shannon entropy
        entropy = -sum((count/total) * np.log2(count/total) 
                      for count in counts.values() if count > 0)
        
        # Normalize to 0-1 range (max entropy for DNA is log2(4) = 2)
        return entropy / 2.0
    
    def clean_sequence(self, sequence: str) -> str:
        """Clean and normalize DNA sequence"""
        # Convert to uppercase and remove non-nucleotide characters
        cleaned = ''.join(c for c in sequence.upper() if c in self.valid_nucleotides)
        return cleaned
    
    def load_fasta_file(self, file_path: Union[str, Path]) -> List[Dict[str, str]]:
        """Load sequences from FASTA file"""
        sequences = []
        
        try:
            for record in SeqIO.parse(file_path, "fasta"):
                sequence_data = {
                    'id': record.id,
                    'description': record.description,
                    'sequence': str(record.seq),
                    'length': len(record.seq)
                }
                sequences.append(sequence_data)
                
        except Exception as e:
            logger.error(f"Error loading FASTA file {file_path}: {e}")
            raise
            
        logger.info(f"Loaded {len(sequences)} sequences from {file_path}")
        return sequences
    
    def load_real_sequences(self, 
                          file_paths: List[Union[str, Path]], 
                          filter_quality: bool = True) -> List[Dict[str, str]]:
        """Load and process real DNA sequences from multiple files"""
        all_sequences = []
        
        for file_path in file_paths:
            try:
                sequences = self.load_fasta_file(file_path)
                all_sequences.extend(sequences)
            except Exception as e:
                logger.warning(f"Skipping file {file_path}: {e}")
                continue
        
        # Filter sequences by quality if requested
        if filter_quality:
            valid_sequences = []
            for seq_data in all_sequences:
                sequence = seq_data['sequence']
                is_valid, errors = self.validate_sequence(sequence)
                
                if is_valid:
                    seq_data['sequence'] = self.clean_sequence(sequence)
                    seq_data['gc_content'] = self._calculate_gc_content(seq_data['sequence'])
                    seq_data['complexity'] = self._calculate_complexity(seq_data['sequence'])
                    valid_sequences.append(seq_data)
                else:
                    logger.debug(f"Filtered out sequence {seq_data['id']}: {errors}")
            
            logger.info(f"Filtered {len(all_sequences)} -> {len(valid_sequences)} sequences")
            return valid_sequences
        
        return all_sequences
    
    def _calculate_gc_content(self, sequence: str) -> float:
        """Calculate GC content percentage"""
        gc_count = sequence.count('G') + sequence.count('C')
        return gc_count / len(sequence) if len(sequence) > 0 else 0.0
    
    def create_sequence_windows(self, 
                              sequences: List[str], 
                              window_size: int = 4096,
                              stride: int = 2048) -> List[str]:
        """Create sliding windows from long sequences"""
        windowed_sequences = []
        
        for sequence in sequences:
            if len(sequence) <= window_size:
                windowed_sequences.append(sequence)
            else:
                # Create sliding windows
                for start in range(0, len(sequence) - window_size + 1, stride):
                    window = sequence[start:start + window_size]
                    windowed_sequences.append(window)
        
        logger.info(f"Created {len(windowed_sequences)} windows from {len(sequences)} sequences")
        return windowed_sequences
    
    def augment_sequences(self, 
                         sequences: List[str], 
                         augmentation_factor: int = 2) -> List[str]:
        """Apply data augmentation to sequences"""
        augmented = sequences.copy()
        
        for _ in range(augmentation_factor - 1):
            for seq in sequences:
                # Apply random augmentations
                aug_type = random.choice(['mutation', 'reverse_complement', 'truncate'])
                
                if aug_type == 'mutation':
                    augmented_seq = self._mutate_sequence(seq, mutation_rate=0.05)
                elif aug_type == 'reverse_complement':
                    augmented_seq = self._reverse_complement(seq)
                else:  # truncate
                    augmented_seq = self._random_truncate(seq)
                
                if len(augmented_seq) >= self.min_length:
                    augmented.append(augmented_seq)
        
        logger.info(f"Augmented {len(sequences)} -> {len(augmented)} sequences")
        return augmented
    
    def _mutate_sequence(self, sequence: str, mutation_rate: float = 0.05) -> str:
        """Introduce random mutations to sequence"""
        nucleotides = ['A', 'T', 'C', 'G']
        mutated = list(sequence)
        
        num_mutations = int(len(sequence) * mutation_rate)
        positions = random.sample(range(len(sequence)), min(num_mutations, len(sequence)))
        
        for pos in positions:
            original = mutated[pos]
            if original in nucleotides:
                # Choose different nucleotide
                choices = [n for n in nucleotides if n != original]
                mutated[pos] = random.choice(choices)
        
        return ''.join(mutated)
    
    def _reverse_complement(self, sequence: str) -> str:
        """Generate reverse complement of DNA sequence"""
        complement_map = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C', 'N': 'N'}
        
        # Generate complement
        complement = ''.join(complement_map.get(base, base) for base in sequence)
        
        # Return reverse complement
        return complement[::-1]
    
    def _random_truncate(self, sequence: str, min_ratio: float = 0.7) -> str:
        """Randomly truncate sequence while maintaining minimum length"""
        if len(sequence) <= self.min_length:
            return sequence
            
        min_length = max(self.min_length, int(len(sequence) * min_ratio))
        new_length = random.randint(min_length, len(sequence))
        
        max_start = len(sequence) - new_length
        start = random.randint(0, max_start)
        
        return sequence[start:start + new_length]
    
    async def process_sequences_batch(self, 
                                    sequences: List[str],
                                    batch_size: int = 100) -> List[Dict[str, any]]:
        """Process sequences in batches for better performance"""
        processed_sequences = []
        
        def process_batch(batch):
            batch_results = []
            for seq in batch:
                is_valid, errors = self.validate_sequence(seq)
                if is_valid:
                    cleaned_seq = self.clean_sequence(seq)
                    result = {
                        'sequence': cleaned_seq,
                        'length': len(cleaned_seq),
                        'gc_content': self._calculate_gc_content(cleaned_seq),
                        'complexity': self._calculate_complexity(cleaned_seq),
                        'sequence_hash': hashlib.md5(cleaned_seq.encode()).hexdigest()
                    }
                    batch_results.append(result)
            return batch_results
        
        # Process in parallel batches
        with ThreadPoolExecutor(max_workers=4) as executor:
            batch_futures = []
            
            for i in range(0, len(sequences), batch_size):
                batch = sequences[i:i + batch_size]
                future = executor.submit(process_batch, batch)
                batch_futures.append(future)
            
            # Collect results
            for future in batch_futures:
                batch_results = future.result()
                processed_sequences.extend(batch_results)
        
        logger.info(f"Processed {len(processed_sequences)} valid sequences")
        return processed_sequences
    
    def merge_real_synthetic_data(self, 
                                real_sequences: List[Dict[str, any]], 
                                synthetic_sequences: List[str],
                                ratio: float = 0.3) -> List[Dict[str, any]]:
        """Merge real and synthetic sequences with specified ratio"""
        
        # Process synthetic sequences
        synthetic_processed = []
        for seq in synthetic_sequences:
            is_valid, _ = self.validate_sequence(seq)
            if is_valid:
                cleaned_seq = self.clean_sequence(seq)
                synthetic_data = {
                    'sequence': cleaned_seq,
                    'length': len(cleaned_seq),
                    'gc_content': self._calculate_gc_content(cleaned_seq),
                    'complexity': self._calculate_complexity(cleaned_seq),
                    'sequence_hash': hashlib.md5(cleaned_seq.encode()).hexdigest(),
                    'source': 'synthetic'
                }
                synthetic_processed.append(synthetic_data)
        
        # Add source label to real sequences
        for seq in real_sequences:
            seq['source'] = 'real'
        
        # Calculate how many synthetic sequences to include
        num_synthetic = int(len(real_sequences) * ratio / (1 - ratio))
        selected_synthetic = random.sample(
            synthetic_processed, 
            min(num_synthetic, len(synthetic_processed))
        )
        
        # Merge datasets
        merged_data = real_sequences + selected_synthetic
        random.shuffle(merged_data)
        
        logger.info(f"Merged dataset: {len(real_sequences)} real + "
                   f"{len(selected_synthetic)} synthetic = {len(merged_data)} total")
        
        return merged_data

# Global preprocessor instance
preprocessor = DNASequencePreprocessor()