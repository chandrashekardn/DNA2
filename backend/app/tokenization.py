"""
Adaptive k-mer Tokenization Module
Implements adaptive k-mer slicing using entropy & GC content for optimal DNA tokenization
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Set
import logging
from collections import Counter, defaultdict
from scipy.stats import entropy
import pickle
from pathlib import Path
import torch
from transformers import PreTrainedTokenizer
import json

logger = logging.getLogger(__name__)

class AdaptiveKmerTokenizer:
    """
    Advanced k-mer tokenizer that adapts k-mer size based on sequence complexity
    Uses entropy and GC content to determine optimal tokenization strategy
    """
    
    def __init__(self,
                 k_range: Tuple[int, int] = (3, 8),
                 max_vocab_size: int = 10000,
                 min_frequency: int = 2,
                 entropy_threshold: float = 1.5,
                 gc_weight: float = 0.3,
                 special_tokens: Optional[Dict[str, str]] = None):
        
        self.k_range = k_range
        self.max_vocab_size = max_vocab_size
        self.min_frequency = min_frequency
        self.entropy_threshold = entropy_threshold
        self.gc_weight = gc_weight
        
        # Special tokens
        self.special_tokens = special_tokens or {
            'pad': '<PAD>',
            'unk': '<UNK>',
            'cls': '<CLS>',
            'sep': '<SEP>',
            'mask': '<MASK>'
        }
        
        # Vocabulary and mappings
        self.vocab = {}
        self.inverse_vocab = {}
        self.kmer_frequencies = defaultdict(int)
        self.kmer_entropies = {}
        self.kmer_gc_contents = {}
        
        # Adaptive parameters
        self.sequence_complexities = {}
        self.optimal_k_values = {}
        
        # Fitted flag
        self.is_fitted = False
        
        logger.info(f"Initialized AdaptiveKmerTokenizer with k_range={k_range}")
    
    def _calculate_sequence_entropy(self, sequence: str, k: int = 4) -> float:
        """Calculate Shannon entropy of k-mers in sequence"""
        if len(sequence) < k:
            return 0.0
            
        # Generate k-mers
        kmers = [sequence[i:i+k] for i in range(len(sequence) - k + 1)]
        if not kmers:
            return 0.0
        
        # Count frequencies
        kmer_counts = Counter(kmers)
        total_kmers = len(kmers)
        
        # Calculate probabilities and entropy
        probabilities = [count / total_kmers for count in kmer_counts.values()]
        return entropy(probabilities, base=2)
    
    def _calculate_gc_content(self, sequence: str) -> float:
        """Calculate GC content of sequence"""
        if len(sequence) == 0:
            return 0.0
        gc_count = sequence.count('G') + sequence.count('C')
        return gc_count / len(sequence)
    
    def _get_optimal_k(self, sequence: str) -> int:
        """Determine optimal k-mer size for a sequence based on complexity"""
        sequence_entropy_scores = {}
        sequence_gc = self._calculate_gc_content(sequence)
        
        # Test different k values
        for k in range(self.k_range[0], self.k_range[1] + 1):
            seq_entropy = self._calculate_sequence_entropy(sequence, k)
            
            # Combine entropy and GC content for scoring
            # High entropy sequences benefit from larger k-mers
            # Extreme GC content sequences may need smaller k-mers for better representation
            gc_penalty = abs(sequence_gc - 0.5) * self.gc_weight
            adjusted_score = seq_entropy - gc_penalty
            
            sequence_entropy_scores[k] = adjusted_score
        
        # Select k with highest adjusted score
        optimal_k = max(sequence_entropy_scores, key=sequence_entropy_scores.get)
        
        # Store for analysis
        sequence_id = hash(sequence) % 100000  # Simple sequence identifier
        self.sequence_complexities[sequence_id] = {
            'entropy_scores': sequence_entropy_scores,
            'gc_content': sequence_gc,
            'optimal_k': optimal_k
        }
        
        return optimal_k
    
    def _generate_kmers(self, sequence: str, k: int, stride: int = 1) -> List[str]:
        """Generate k-mers from sequence with specified stride"""
        if len(sequence) < k:
            return [sequence]
        
        kmers = []
        for i in range(0, len(sequence) - k + 1, stride):
            kmer = sequence[i:i+k]
            if len(kmer) == k:  # Ensure full k-mer
                kmers.append(kmer)
        
        return kmers
    
    def _extract_all_kmers(self, sequences: List[str]) -> Dict[str, int]:
        """Extract all k-mers from sequences with adaptive k selection"""
        all_kmers = defaultdict(int)
        
        logger.info("Extracting adaptive k-mers from sequences...")
        
        for i, sequence in enumerate(sequences):
            if i % 1000 == 0:
                logger.info(f"Processed {i}/{len(sequences)} sequences")
            
            # Get optimal k for this sequence
            optimal_k = self._get_optimal_k(sequence)
            self.optimal_k_values[i] = optimal_k
            
            # Generate k-mers with adaptive stride
            # Use smaller stride for complex sequences
            complexity = self.sequence_complexities.get(hash(sequence) % 100000, {})
            base_entropy = complexity.get('entropy_scores', {}).get(optimal_k, 1.0)
            
            # Adaptive stride: lower stride for higher entropy sequences
            stride = max(1, optimal_k // 2) if base_entropy > self.entropy_threshold else 1
            
            kmers = self._generate_kmers(sequence, optimal_k, stride)
            
            # Count k-mers and calculate additional statistics
            for kmer in kmers:
                all_kmers[kmer] += 1
                
                # Store k-mer statistics
                if kmer not in self.kmer_entropies:
                    self.kmer_entropies[kmer] = self._calculate_sequence_entropy(kmer, min(3, len(kmer)))
                    self.kmer_gc_contents[kmer] = self._calculate_gc_content(kmer)
        
        logger.info(f"Extracted {len(all_kmers)} unique k-mers")
        return dict(all_kmers)
    
    def _filter_vocabulary(self, kmer_counts: Dict[str, int]) -> Dict[str, int]:
        """Filter vocabulary based on frequency and other criteria"""
        # Filter by minimum frequency
        filtered_kmers = {
            kmer: count for kmer, count in kmer_counts.items() 
            if count >= self.min_frequency
        }
        
        # Sort by frequency (descending)
        sorted_kmers = sorted(filtered_kmers.items(), key=lambda x: x[1], reverse=True)
        
        # Limit vocabulary size (keeping special tokens space)
        max_regular_tokens = self.max_vocab_size - len(self.special_tokens)
        top_kmers = dict(sorted_kmers[:max_regular_tokens])
        
        logger.info(f"Filtered vocabulary: {len(kmer_counts)} -> {len(top_kmers)} k-mers")
        return top_kmers
    
    def fit(self, sequences: List[str]) -> 'AdaptiveKmerTokenizer':
        """Fit the tokenizer on sequences"""
        logger.info(f"Fitting tokenizer on {len(sequences)} sequences...")
        
        # Extract k-mers with adaptive strategy
        kmer_counts = self._extract_all_kmers(sequences)
        self.kmer_frequencies = kmer_counts
        
        # Filter vocabulary
        filtered_kmers = self._filter_vocabulary(kmer_counts)
        
        # Build vocabulary with special tokens first
        self.vocab = {}
        
        # Add special tokens
        for i, (token_name, token) in enumerate(self.special_tokens.items()):
            self.vocab[token] = i
        
        # Add k-mer tokens
        start_idx = len(self.special_tokens)
        for i, kmer in enumerate(filtered_kmers.keys()):
            self.vocab[kmer] = start_idx + i
        
        # Create inverse mapping
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
        self.is_fitted = True
        
        logger.info(f"Vocabulary built with {len(self.vocab)} tokens")
        logger.info(f"K-mer size distribution: {Counter(self.optimal_k_values.values())}")
        
        return self
    
    def encode(self, 
               sequence: str, 
               max_length: Optional[int] = None,
               add_special_tokens: bool = True,
               return_tensors: Optional[str] = None) -> Dict[str, List[int]]:
        """Encode sequence into token IDs"""
        if not self.is_fitted:
            raise ValueError("Tokenizer must be fitted before encoding")
        
        tokens = self.tokenize(sequence, add_special_tokens=add_special_tokens)
        
        # Convert to token IDs
        token_ids = []
        unk_id = self.vocab.get(self.special_tokens['unk'], 0)
        
        for token in tokens:
            token_id = self.vocab.get(token, unk_id)
            token_ids.append(token_id)
        
        # Handle max_length
        if max_length is not None:
            pad_id = self.vocab.get(self.special_tokens['pad'], 0)
            
            if len(token_ids) > max_length:
                # Truncate (keeping CLS and SEP if present)
                if add_special_tokens and len(token_ids) > 2:
                    token_ids = [token_ids[0]] + token_ids[1:max_length-1] + [token_ids[-1]]
                else:
                    token_ids = token_ids[:max_length]
            elif len(token_ids) < max_length:
                # Pad
                token_ids.extend([pad_id] * (max_length - len(token_ids)))
        
        # Create attention mask
        pad_id = self.vocab.get(self.special_tokens['pad'], 0)
        attention_mask = [1 if token_id != pad_id else 0 for token_id in token_ids]
        
        result = {
            'input_ids': token_ids,
            'attention_mask': attention_mask
        }
        
        # Convert to tensors if requested
        if return_tensors == 'pt':
            result = {k: torch.tensor(v) for k, v in result.items()}
        elif return_tensors == 'np':
            result = {k: np.array(v) for k, v in result.items()}
        
        return result
    
    def tokenize(self, sequence: str, add_special_tokens: bool = True) -> List[str]:
        """Tokenize sequence into k-mer tokens"""
        if not self.is_fitted:
            raise ValueError("Tokenizer must be fitted before tokenizing")
        
        # Get optimal k for this sequence
        optimal_k = self._get_optimal_k(sequence)
        
        # Generate k-mers
        complexity = self.sequence_complexities.get(hash(sequence) % 100000, {})
        base_entropy = complexity.get('entropy_scores', {}).get(optimal_k, 1.0)
        stride = max(1, optimal_k // 2) if base_entropy > self.entropy_threshold else 1
        
        kmers = self._generate_kmers(sequence, optimal_k, stride)
        
        # Handle empty case
        if not kmers:
            kmers = [self.special_tokens['unk']]
        
        # Add special tokens
        if add_special_tokens:
            tokens = [self.special_tokens['cls']] + kmers + [self.special_tokens['sep']]
        else:
            tokens = kmers
        
        return tokens
    
    def decode(self, 
               token_ids: List[int], 
               skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to sequence"""
        if not self.is_fitted:
            raise ValueError("Tokenizer must be fitted before decoding")
        
        tokens = []
        special_token_ids = set(self.vocab[token] for token in self.special_tokens.values())
        
        for token_id in token_ids:
            if skip_special_tokens and token_id in special_token_ids:
                continue
            
            token = self.inverse_vocab.get(token_id, self.special_tokens['unk'])
            tokens.append(token)
        
        # Reconstruct sequence from overlapping k-mers
        return self._reconstruct_sequence(tokens)
    
    def _reconstruct_sequence(self, tokens: List[str]) -> str:
        """Reconstruct sequence from k-mer tokens with overlap handling"""
        if not tokens:
            return ""
        
        if len(tokens) == 1:
            return tokens[0]
        
        # Simple reconstruction assuming overlapping k-mers
        result = tokens[0]
        
        for i in range(1, len(tokens)):
            current_token = tokens[i]
            
            # Find overlap with previous result
            max_overlap = min(len(result), len(current_token))
            overlap_found = False
            
            for overlap_len in range(max_overlap, 0, -1):
                if result[-overlap_len:] == current_token[:overlap_len]:
                    result += current_token[overlap_len:]
                    overlap_found = True
                    break
            
            if not overlap_found:
                result += current_token
        
        return result
    
    def get_vocab(self) -> Dict[str, int]:
        """Get vocabulary mapping"""
        return self.vocab.copy()
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size"""
        return len(self.vocab)
    
    def save_pretrained(self, save_directory: str):
        """Save tokenizer to directory"""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save vocabulary
        vocab_file = save_path / "vocab.json"
        with open(vocab_file, 'w') as f:
            json.dump(self.vocab, f, indent=2)
        
        # Save tokenizer config
        config = {
            'k_range': self.k_range,
            'max_vocab_size': self.max_vocab_size,
            'min_frequency': self.min_frequency,
            'entropy_threshold': self.entropy_threshold,
            'gc_weight': self.gc_weight,
            'special_tokens': self.special_tokens,
            'kmer_frequencies': dict(self.kmer_frequencies),
            'kmer_entropies': self.kmer_entropies,
            'kmer_gc_contents': self.kmer_gc_contents,
            'sequence_complexities': self.sequence_complexities,
            'optimal_k_values': self.optimal_k_values
        }
        
        config_file = save_path / "tokenizer_config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Tokenizer saved to {save_directory}")
    
    @classmethod
    def from_pretrained(cls, model_directory: str) -> 'AdaptiveKmerTokenizer':
        """Load tokenizer from directory"""
        model_path = Path(model_directory)
        
        # Load config
        config_file = model_path / "tokenizer_config.json"
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        # Create tokenizer instance
        tokenizer = cls(
            k_range=tuple(config['k_range']),
            max_vocab_size=config['max_vocab_size'],
            min_frequency=config['min_frequency'],
            entropy_threshold=config['entropy_threshold'],
            gc_weight=config['gc_weight'],
            special_tokens=config['special_tokens']
        )
        
        # Load vocabulary
        vocab_file = model_path / "vocab.json"
        with open(vocab_file, 'r') as f:
            tokenizer.vocab = json.load(f)
        
        tokenizer.inverse_vocab = {v: k for k, v in tokenizer.vocab.items()}
        
        # Load additional data
        tokenizer.kmer_frequencies = defaultdict(int, config['kmer_frequencies'])
        tokenizer.kmer_entropies = config['kmer_entropies']
        tokenizer.kmer_gc_contents = config['kmer_gc_contents']
        tokenizer.sequence_complexities = {
            int(k): v for k, v in config['sequence_complexities'].items()
        }
        tokenizer.optimal_k_values = {
            int(k): v for k, v in config['optimal_k_values'].items()
        }
        
        tokenizer.is_fitted = True
        
        logger.info(f"Tokenizer loaded from {model_directory}")
        return tokenizer
    
    def get_statistics(self) -> Dict[str, any]:
        """Get tokenization statistics"""
        if not self.is_fitted:
            return {}
        
        k_distribution = Counter(self.optimal_k_values.values())
        
        return {
            'vocab_size': len(self.vocab),
            'unique_kmers': len([k for k in self.vocab.keys() if k not in self.special_tokens.values()]),
            'k_size_distribution': dict(k_distribution),
            'avg_kmer_frequency': np.mean(list(self.kmer_frequencies.values())),
            'avg_kmer_entropy': np.mean(list(self.kmer_entropies.values())),
            'avg_gc_content': np.mean(list(self.kmer_gc_contents.values())),
            'sequences_processed': len(self.optimal_k_values)
        }

class DNABERTTokenizer:
    """
    Wrapper for DNABERT-style tokenization for compatibility
    """
    
    def __init__(self, k: int = 6):
        self.k = k
        self.vocab = {}
        self.inverse_vocab = {}
        self.special_tokens = {
            'pad': '[PAD]',
            'unk': '[UNK]',
            'cls': '[CLS]',
            'sep': '[SEP]',
            'mask': '[MASK]'
        }
        
    def _generate_all_kmers(self, k: int) -> List[str]:
        """Generate all possible k-mers"""
        nucleotides = ['A', 'T', 'C', 'G']
        
        if k == 1:
            return nucleotides
        
        kmers = []
        for base in nucleotides:
            for suffix in self._generate_all_kmers(k - 1):
                kmers.append(base + suffix)
        
        return kmers
    
    def build_vocab(self):
        """Build vocabulary with all possible k-mers"""
        # Add special tokens
        for i, token in enumerate(self.special_tokens.values()):
            self.vocab[token] = i
        
        # Add all possible k-mers
        all_kmers = self._generate_all_kmers(self.k)
        start_idx = len(self.special_tokens)
        
        for i, kmer in enumerate(all_kmers):
            self.vocab[kmer] = start_idx + i
        
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
        logger.info(f"Built DNABERT vocabulary with {len(self.vocab)} tokens (k={self.k})")
    
    def tokenize(self, sequence: str) -> List[str]:
        """Tokenize sequence into k-mers"""
        if not self.vocab:
            self.build_vocab()
        
        kmers = []
        for i in range(len(sequence) - self.k + 1):
            kmer = sequence[i:i+self.k]
            if all(c in 'ATCG' for c in kmer):
                kmers.append(kmer)
            else:
                kmers.append(self.special_tokens['unk'])
        
        return kmers
    
    def encode(self, sequence: str, max_length: Optional[int] = None) -> Dict[str, List[int]]:
        """Encode sequence to token IDs"""
        tokens = [self.special_tokens['cls']] + self.tokenize(sequence) + [self.special_tokens['sep']]
        
        unk_id = self.vocab[self.special_tokens['unk']]
        token_ids = [self.vocab.get(token, unk_id) for token in tokens]
        
        if max_length is not None:
            pad_id = self.vocab[self.special_tokens['pad']]
            if len(token_ids) > max_length:
                token_ids = token_ids[:max_length]
            else:
                token_ids.extend([pad_id] * (max_length - len(token_ids)))
        
        attention_mask = [1 if tid != self.vocab[self.special_tokens['pad']] else 0 for tid in token_ids]
        
        return {
            'input_ids': token_ids,
            'attention_mask': attention_mask
        }
    
    def get_vocab_size(self) -> int:
        return len(self.vocab)

# Global tokenizer instances
adaptive_tokenizer = AdaptiveKmerTokenizer()
dnabert_tokenizer = DNABERTTokenizer()

def get_adaptive_tokenizer() -> AdaptiveKmerTokenizer:
    """Get global adaptive tokenizer"""
    return adaptive_tokenizer

def get_dnabert_tokenizer() -> DNABERTTokenizer:
    """Get global DNABERT tokenizer"""
    return dnabert_tokenizer