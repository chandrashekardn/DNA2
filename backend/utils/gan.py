"""
GAN (Generative Adversarial Network) for Synthetic DNA Generation
Implements a sophisticated GAN architecture for generating realistic DNA sequences
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from typing import List, Dict, Tuple, Optional
import logging
from collections import Counter
import matplotlib.pyplot as plt
from pathlib import Path
import json

logger = logging.getLogger(__name__)

class DNADataset(Dataset):
    """Dataset class for DNA sequences"""
    
    def __init__(self, sequences: List[str], max_length: int = 1024):
        self.sequences = sequences
        self.max_length = max_length
        self.nucleotide_to_idx = {'A': 0, 'T': 1, 'C': 2, 'G': 3, 'N': 4}
        self.idx_to_nucleotide = {v: k for k, v in self.nucleotide_to_idx.items()}
        self.vocab_size = len(self.nucleotide_to_idx)
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = self.sequences[idx][:self.max_length]
        
        # Convert sequence to indices
        indices = [self.nucleotide_to_idx.get(nucleotide, 4) for nucleotide in sequence]
        
        # Pad or truncate to max_length
        if len(indices) < self.max_length:
            indices.extend([4] * (self.max_length - len(indices)))  # Pad with N
        else:
            indices = indices[:self.max_length]
            
        return torch.tensor(indices, dtype=torch.long)

class Generator(nn.Module):
    """
    Generator network for creating synthetic DNA sequences
    Uses LSTM-based architecture with attention mechanism
    """
    
    def __init__(self, 
                 noise_dim: int = 100,
                 vocab_size: int = 5,
                 embed_dim: int = 128,
                 hidden_dim: int = 512,
                 num_layers: int = 3,
                 sequence_length: int = 1024,
                 dropout: float = 0.3):
        super(Generator, self).__init__()
        
        self.noise_dim = noise_dim
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        
        # Noise projection
        self.noise_projection = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            embed_dim + hidden_dim,  # Input: embedding + noise projection
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Output layer
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, vocab_size)
        )
        
    def forward(self, noise: torch.Tensor, initial_sequence: Optional[torch.Tensor] = None):
        batch_size = noise.shape[0]
        device = noise.device
        
        # Project noise
        noise_projected = self.noise_projection(noise)  # [batch_size, hidden_dim]
        
        # Initialize sequence
        if initial_sequence is None:
            # Start with start token (using 'A' as start token)
            current_token = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        else:
            current_token = initial_sequence
            
        generated_sequence = []
        hidden = None
        
        # Generate sequence token by token
        for step in range(self.sequence_length):
            # Embed current token
            token_embedded = self.embedding(current_token)  # [batch_size, 1, embed_dim]
            
            # Combine with noise projection
            noise_expanded = noise_projected.unsqueeze(1)  # [batch_size, 1, hidden_dim]
            lstm_input = torch.cat([token_embedded, noise_expanded], dim=-1)
            
            # LSTM forward pass
            lstm_output, hidden = self.lstm(lstm_input, hidden)
            
            # Apply attention if we have enough sequence
            if len(generated_sequence) > 0:
                # Concatenate previous outputs for attention
                sequence_so_far = torch.cat([torch.cat(generated_sequence, dim=1), lstm_output], dim=1)
                attended_output, _ = self.attention(
                    sequence_so_far, sequence_so_far, sequence_so_far
                )
                lstm_output = attended_output[:, -1:, :]  # Take last attended output
            
            # Generate next token probabilities
            token_logits = self.output_projection(lstm_output)  # [batch_size, 1, vocab_size]
            
            # Sample next token
            token_probs = torch.softmax(token_logits, dim=-1)
            current_token = torch.multinomial(token_probs.squeeze(1), num_samples=1)
            
            generated_sequence.append(current_token)
        
        # Concatenate all generated tokens
        full_sequence = torch.cat(generated_sequence, dim=1)  # [batch_size, sequence_length]
        return full_sequence

class Discriminator(nn.Module):
    """
    Discriminator network for distinguishing real from synthetic DNA sequences
    Uses CNN + LSTM architecture for sequence analysis
    """
    
    def __init__(self,
                 vocab_size: int = 5,
                 embed_dim: int = 128,
                 hidden_dim: int = 512,
                 num_layers: int = 2,
                 kernel_sizes: List[int] = [3, 5, 7],
                 num_filters: int = 64,
                 dropout: float = 0.3):
        super(Discriminator, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Convolutional layers for motif detection
        self.conv_layers = nn.ModuleList()
        for kernel_size in kernel_sizes:
            conv_layer = nn.Sequential(
                nn.Conv1d(embed_dim, num_filters, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            self.conv_layers.append(conv_layer)
        
        # LSTM for sequence modeling
        lstm_input_dim = len(kernel_sizes) * num_filters
        self.lstm = nn.LSTM(
            lstm_input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Global pooling
        self.global_pool = nn.AdaptiveMaxPool1d(1)
        
        # Classification layers
        lstm_output_dim = hidden_dim * 2  # Bidirectional
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, sequences: torch.Tensor):
        # Embed sequences
        embedded = self.embedding(sequences)  # [batch_size, seq_len, embed_dim]
        
        # Transpose for convolution
        embedded_transposed = embedded.transpose(1, 2)  # [batch_size, embed_dim, seq_len]
        
        # Apply convolutional layers
        conv_outputs = []
        for conv_layer in self.conv_layers:
            conv_out = conv_layer(embedded_transposed)  # [batch_size, num_filters, seq_len]
            conv_outputs.append(conv_out)
        
        # Concatenate conv outputs
        conv_combined = torch.cat(conv_outputs, dim=1)  # [batch_size, total_filters, seq_len]
        conv_combined = conv_combined.transpose(1, 2)  # [batch_size, seq_len, total_filters]
        
        # LSTM processing
        lstm_output, _ = self.lstm(conv_combined)  # [batch_size, seq_len, hidden_dim*2]
        
        # Global pooling
        pooled = self.global_pool(lstm_output.transpose(1, 2)).squeeze(-1)  # [batch_size, hidden_dim*2]
        
        # Classification
        probability = self.classifier(pooled)  # [batch_size, 1]
        return probability.squeeze(-1)

class DNAGAN:
    """
    Main GAN class for synthetic DNA generation
    """
    
    def __init__(self,
                 noise_dim: int = 100,
                 vocab_size: int = 5,
                 sequence_length: int = 1024,
                 learning_rate: float = 0.0002,
                 beta1: float = 0.5,
                 device: str = 'cpu'):
        
        self.noise_dim = noise_dim
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.device = device
        
        # Initialize networks
        self.generator = Generator(
            noise_dim=noise_dim,
            vocab_size=vocab_size,
            sequence_length=sequence_length
        ).to(device)
        
        self.discriminator = Discriminator(
            vocab_size=vocab_size
        ).to(device)
        
        # Optimizers
        self.g_optimizer = optim.Adam(
            self.generator.parameters(),
            lr=learning_rate,
            betas=(beta1, 0.999)
        )
        
        self.d_optimizer = optim.Adam(
            self.discriminator.parameters(),
            lr=learning_rate,
            betas=(beta1, 0.999)
        )
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Training history
        self.training_history = {
            'generator_losses': [],
            'discriminator_losses': [],
            'real_scores': [],
            'fake_scores': []
        }
        
        # Nucleotide mappings
        self.idx_to_nucleotide = {0: 'A', 1: 'T', 2: 'C', 3: 'G', 4: 'N'}
    
    def train_step(self, real_sequences: torch.Tensor, batch_size: int):
        """Single training step"""
        
        # Train Discriminator
        self.d_optimizer.zero_grad()
        
        # Real sequences
        real_labels = torch.ones(batch_size, device=self.device)
        real_scores = self.discriminator(real_sequences)
        d_loss_real = self.criterion(real_scores, real_labels)
        
        # Fake sequences
        noise = torch.randn(batch_size, self.noise_dim, device=self.device)
        fake_sequences = self.generator(noise)
        fake_labels = torch.zeros(batch_size, device=self.device)
        fake_scores = self.discriminator(fake_sequences.detach())
        d_loss_fake = self.criterion(fake_scores, fake_labels)
        
        # Total discriminator loss
        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        self.d_optimizer.step()
        
        # Train Generator
        self.g_optimizer.zero_grad()
        
        fake_scores = self.discriminator(fake_sequences)
        g_loss = self.criterion(fake_scores, real_labels)  # Generator wants fake to be classified as real
        g_loss.backward()
        self.g_optimizer.step()
        
        # Record metrics
        self.training_history['generator_losses'].append(g_loss.item())
        self.training_history['discriminator_losses'].append(d_loss.item())
        self.training_history['real_scores'].append(real_scores.mean().item())
        self.training_history['fake_scores'].append(fake_scores.mean().item())
        
        return {
            'g_loss': g_loss.item(),
            'd_loss': d_loss.item(),
            'real_score': real_scores.mean().item(),
            'fake_score': fake_scores.mean().item()
        }
    
    def train(self, 
              dataset: Dataset, 
              epochs: int = 100, 
              batch_size: int = 32,
              save_interval: int = 10,
              sample_interval: int = 10,
              save_path: Optional[str] = None):
        """Train the GAN"""
        
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        logger.info(f"Starting GAN training for {epochs} epochs...")
        
        for epoch in range(epochs):
            epoch_g_losses = []
            epoch_d_losses = []
            
            for batch_idx, real_sequences in enumerate(dataloader):
                real_sequences = real_sequences.to(self.device)
                current_batch_size = real_sequences.size(0)
                
                # Train step
                metrics = self.train_step(real_sequences, current_batch_size)
                epoch_g_losses.append(metrics['g_loss'])
                epoch_d_losses.append(metrics['d_loss'])
            
            # Log epoch metrics
            avg_g_loss = np.mean(epoch_g_losses)
            avg_d_loss = np.mean(epoch_d_losses)
            
            logger.info(f"Epoch [{epoch+1}/{epochs}] - "
                       f"G Loss: {avg_g_loss:.4f}, D Loss: {avg_d_loss:.4f}")
            
            # Save model and generate samples
            if (epoch + 1) % save_interval == 0 and save_path:
                self.save_model(f"{save_path}/gan_epoch_{epoch+1}.pt")
                
            if (epoch + 1) % sample_interval == 0:
                self.generate_sample_sequences(num_samples=5)
    
    def generate_sequences(self, num_sequences: int = 100) -> List[str]:
        """Generate synthetic DNA sequences"""
        self.generator.eval()
        
        generated_sequences = []
        
        with torch.no_grad():
            # Generate in batches to avoid memory issues
            batch_size = min(32, num_sequences)
            
            for i in range(0, num_sequences, batch_size):
                current_batch_size = min(batch_size, num_sequences - i)
                
                noise = torch.randn(current_batch_size, self.noise_dim, device=self.device)
                fake_sequences = self.generator(noise)
                
                # Convert to nucleotide strings
                for sequence_indices in fake_sequences:
                    sequence_str = ''.join([
                        self.idx_to_nucleotide[idx.item()] 
                        for idx in sequence_indices
                    ])
                    generated_sequences.append(sequence_str)
        
        self.generator.train()
        return generated_sequences
    
    def generate_sample_sequences(self, num_samples: int = 5):
        """Generate and display sample sequences"""
        sequences = self.generate_sequences(num_samples)
        
        logger.info("Generated sample sequences:")
        for i, seq in enumerate(sequences):
            logger.info(f"Sample {i+1}: {seq[:100]}...")  # Show first 100 nucleotides
    
    def save_model(self, path: str):
        """Save the GAN models"""
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
            'training_history': self.training_history,
            'config': {
                'noise_dim': self.noise_dim,
                'vocab_size': self.vocab_size,
                'sequence_length': self.sequence_length
            }
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load the GAN models"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        self.training_history = checkpoint['training_history']
        
        logger.info(f"Model loaded from {path}")
    
    def evaluate_generation_quality(self, 
                                   real_sequences: List[str], 
                                   num_synthetic: int = 1000) -> Dict[str, float]:
        """Evaluate the quality of generated sequences"""
        synthetic_sequences = self.generate_sequences(num_synthetic)
        
        # Calculate statistics for real sequences
        real_stats = self._calculate_sequence_stats(real_sequences)
        synthetic_stats = self._calculate_sequence_stats(synthetic_sequences)
        
        # Calculate quality metrics
        quality_metrics = {}
        
        # GC content similarity
        gc_diff = abs(real_stats['avg_gc_content'] - synthetic_stats['avg_gc_content'])
        quality_metrics['gc_content_similarity'] = max(0, 1 - gc_diff)
        
        # Length distribution similarity
        length_diff = abs(real_stats['avg_length'] - synthetic_stats['avg_length'])
        quality_metrics['length_similarity'] = max(0, 1 - length_diff / max(real_stats['avg_length'], 1))
        
        # Nucleotide distribution similarity
        nucleotide_diff = sum(
            abs(real_stats['nucleotide_dist'][nuc] - synthetic_stats['nucleotide_dist'].get(nuc, 0))
            for nuc in real_stats['nucleotide_dist']
        )
        quality_metrics['nucleotide_dist_similarity'] = max(0, 1 - nucleotide_diff / 2)
        
        # Overall quality score
        quality_metrics['overall_quality'] = np.mean([
            quality_metrics['gc_content_similarity'],
            quality_metrics['length_similarity'],
            quality_metrics['nucleotide_dist_similarity']
        ])
        
        return quality_metrics
    
    def _calculate_sequence_stats(self, sequences: List[str]) -> Dict[str, any]:
        """Calculate statistics for a set of sequences"""
        if not sequences:
            return {}
        
        lengths = [len(seq) for seq in sequences]
        gc_contents = [(seq.count('G') + seq.count('C')) / len(seq) for seq in sequences if len(seq) > 0]
        
        # Nucleotide distribution
        all_nucleotides = ''.join(sequences)
        nucleotide_counts = Counter(all_nucleotides)
        total_nucleotides = len(all_nucleotides)
        nucleotide_dist = {
            nuc: count / total_nucleotides 
            for nuc, count in nucleotide_counts.items()
        }
        
        return {
            'avg_length': np.mean(lengths),
            'std_length': np.std(lengths),
            'avg_gc_content': np.mean(gc_contents),
            'std_gc_content': np.std(gc_contents),
            'nucleotide_dist': nucleotide_dist
        }

# Global GAN instance
gan_model = None

def initialize_gan(device: str = 'cpu', **kwargs) -> DNAGAN:
    """Initialize the GAN model"""
    global gan_model
    gan_model = DNAGAN(device=device, **kwargs)
    return gan_model

def get_gan_model() -> Optional[DNAGAN]:
    """Get the global GAN model instance"""
    return gan_model

def train_gan_on_sequences(sequences: List[str], **kwargs) -> DNAGAN:
    """Train GAN on provided sequences"""
    if gan_model is None:
        initialize_gan(**kwargs)
    
    # Create dataset
    dataset = DNADataset(sequences)
    
    # Train the GAN
    gan_model.train(dataset, **kwargs)
    
    return gan_model