"""
Model Module - Caduceus/DNABERT Model Integration
Loads transformer models for DNA sequence analysis with multi-label classification
"""

import torch
import torch.nn as nn
import numpy as np
from transformers import (
    AutoModel, AutoTokenizer, AutoConfig,
    BertModel, BertConfig,
    PreTrainedModel, PreTrainedTokenizer
)
from transformers.modeling_outputs import BaseModelOutput
from typing import Dict, List, Optional, Tuple, Union
import logging
import json
from pathlib import Path
import warnings
from .tokenization import AdaptiveKmerTokenizer, DNABERTTokenizer

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)

class DNATransformerConfig:
    """Configuration for DNA Transformer models"""
    
    def __init__(self,
                 model_name: str = "dnabert",
                 vocab_size: int = 4096,
                 hidden_size: int = 768,
                 num_hidden_layers: int = 12,
                 num_attention_heads: int = 12,
                 intermediate_size: int = 3072,
                 max_position_embeddings: int = 4096,
                 num_diseases: int = 8,
                 dropout: float = 0.1,
                 layer_norm_eps: float = 1e-12):
        
        self.model_name = model_name
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_diseases = num_diseases
        self.dropout = dropout
        self.layer_norm_eps = layer_norm_eps

class DNABERTModel(nn.Module):
    """
    DNABERT-like model for DNA sequence classification
    Based on BERT architecture with modifications for genomic data
    """
    
    def __init__(self, config: DNATransformerConfig):
        super(DNABERTModel, self).__init__()
        self.config = config
        
        # Create BERT configuration
        bert_config = BertConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            max_position_embeddings=config.max_position_embeddings,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.dropout,
            layer_norm_eps=config.layer_norm_eps
        )
        
        # BERT backbone
        self.bert = BertModel(bert_config)
        
        # Classification head for multi-disease prediction
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, config.num_diseases)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights using BERT-style initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=0.02)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                return_embeddings: bool = False) -> Dict[str, torch.Tensor]:
        
        # BERT forward pass
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Get pooled representation [CLS] token
        pooled_output = outputs.pooler_output  # [batch_size, hidden_size]
        
        # Classification predictions
        logits = self.classifier(pooled_output)  # [batch_size, num_diseases]
        
        result = {
            'logits': logits,
            'probabilities': torch.sigmoid(logits)
        }
        
        if return_embeddings:
            result['embeddings'] = outputs.last_hidden_state
            result['pooled_embeddings'] = pooled_output
        
        return result

class CaduceusModel(nn.Module):
    """
    Caduceus-inspired model with enhanced architecture for DNA analysis
    Incorporates bidirectional processing and advanced attention mechanisms
    """
    
    def __init__(self, config: DNATransformerConfig):
        super(CaduceusModel, self).__init__()
        self.config = config
        
        # Embedding layers
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
        
        # Transformer layers
        self.transformer_layers = nn.ModuleList([
            CaduceusTransformerLayer(config) for _ in range(config.num_hidden_layers)
        ])
        
        # Bidirectional processing
        self.reverse_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # Classification head
        self.pooler = nn.Linear(config.hidden_size, config.hidden_size)
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size * 2, config.hidden_size),  # *2 for bidirectional
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, config.num_diseases)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.ones_(module.weight)
                torch.nn.init.zeros_(module.bias)
    
    def _reverse_complement_indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Convert sequence indices to reverse complement indices"""
        # Simple mapping for nucleotides (assuming standard ATCG encoding)
        # A(0)->T(1), T(1)->A(0), C(2)->G(3), G(3)->C(2), others unchanged
        complement_map = torch.tensor([1, 0, 3, 2, 4], device=input_ids.device, dtype=input_ids.dtype)
        
        # Apply complement mapping and reverse
        complement_ids = complement_map[input_ids.clamp(0, 4)]
        return torch.flip(complement_ids, dims=[-1])
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                return_embeddings: bool = False) -> Dict[str, torch.Tensor]:
        
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        
        # Create position indices
        position_ids = torch.arange(seq_length, device=device).unsqueeze(0).expand(batch_size, -1)
        
        # Forward strand embeddings
        token_embeds = self.token_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        forward_embeddings = token_embeds + position_embeds
        forward_embeddings = self.layer_norm(forward_embeddings)
        forward_embeddings = self.dropout(forward_embeddings)
        
        # Reverse complement strand
        rc_input_ids = self._reverse_complement_indices(input_ids)
        rc_token_embeds = self.reverse_embeddings(rc_input_ids)
        rc_position_embeds = self.position_embeddings(position_ids)
        reverse_embeddings = rc_token_embeds + rc_position_embeds
        reverse_embeddings = self.layer_norm(reverse_embeddings)
        reverse_embeddings = self.dropout(reverse_embeddings)
        
        # Process through transformer layers
        forward_hidden = forward_embeddings
        reverse_hidden = reverse_embeddings
        
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        for layer in self.transformer_layers:
            forward_hidden = layer(forward_hidden, attention_mask)
            reverse_hidden = layer(reverse_hidden, attention_mask)
        
        # Combine forward and reverse representations
        # Use [CLS] token (position 0) for classification
        forward_pooled = forward_hidden[:, 0]  # [batch_size, hidden_size]
        reverse_pooled = reverse_hidden[:, 0]  # [batch_size, hidden_size]
        
        # Apply pooler transformation
        forward_pooled = torch.tanh(self.pooler(forward_pooled))
        reverse_pooled = torch.tanh(self.pooler(reverse_pooled))
        
        # Concatenate bidirectional representations
        combined_pooled = torch.cat([forward_pooled, reverse_pooled], dim=-1)
        
        # Classification
        logits = self.classifier(combined_pooled)
        
        result = {
            'logits': logits,
            'probabilities': torch.sigmoid(logits)
        }
        
        if return_embeddings:
            result['embeddings'] = torch.cat([forward_hidden, reverse_hidden], dim=-1)
            result['pooled_embeddings'] = combined_pooled
            result['forward_embeddings'] = forward_hidden
            result['reverse_embeddings'] = reverse_hidden
        
        return result

class CaduceusTransformerLayer(nn.Module):
    """Single transformer layer for Caduceus model"""
    
    def __init__(self, config: DNATransformerConfig):
        super(CaduceusTransformerLayer, self).__init__()
        
        # Self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            dropout=config.dropout,
            batch_first=True
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.intermediate_size, config.hidden_size),
            nn.Dropout(config.dropout)
        )
        
        # Layer normalization
        self.ln1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ln2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention with residual connection
        residual = hidden_states
        hidden_states = self.ln1(hidden_states)
        
        attn_output, _ = self.attention(
            hidden_states, hidden_states, hidden_states,
            attn_mask=attention_mask
        )
        hidden_states = residual + attn_output
        
        # Feed-forward with residual connection
        residual = hidden_states
        hidden_states = self.ln2(hidden_states)
        ffn_output = self.ffn(hidden_states)
        hidden_states = residual + ffn_output
        
        return hidden_states

class DNAModelManager:
    """
    Manager class for loading and using DNA transformer models
    Supports both DNABERT and Caduceus architectures
    """
    
    def __init__(self, 
                 model_type: str = "caduceus",
                 device: str = "cpu",
                 config: Optional[DNATransformerConfig] = None):
        
        self.model_type = model_type.lower()
        self.device = device
        self.config = config or DNATransformerConfig()
        
        self.model = None
        self.tokenizer = None
        
        # Disease labels for multi-label classification
        self.disease_labels = [
            "Cardiovascular Disease",
            "Type 2 Diabetes", 
            "Alzheimer's Disease",
            "Breast Cancer",
            "Colorectal Cancer",
            "Huntington's Disease",
            "Cystic Fibrosis",
            "Sickle Cell Disease"
        ]
        
        logger.info(f"Initialized DNAModelManager with {model_type} architecture")
    
    def load_model(self, model_path: Optional[str] = None) -> None:
        """Load the DNA transformer model"""
        
        if model_path and Path(model_path).exists():
            # Load from checkpoint
            logger.info(f"Loading model from {model_path}")
            self._load_from_checkpoint(model_path)
        else:
            # Initialize new model
            logger.info(f"Initializing new {self.model_type} model")
            self._initialize_new_model()
        
        # Load tokenizer
        self._load_tokenizer()
        
        # Move to device
        self.model = self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Model loaded successfully on {self.device}")
    
    def _initialize_new_model(self):
        """Initialize a new model"""
        if self.model_type == "caduceus":
            self.model = CaduceusModel(self.config)
        elif self.model_type == "dnabert":
            self.model = DNABERTModel(self.config)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def _load_from_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Initialize model
        self._initialize_new_model()
        
        # Load state dict
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load config if available
        if 'config' in checkpoint:
            self.config = checkpoint['config']
    
    def _load_tokenizer(self):
        """Load appropriate tokenizer"""
        if self.model_type == "caduceus":
            # Use adaptive tokenizer for Caduceus
            from .tokenization import get_adaptive_tokenizer
            self.tokenizer = get_adaptive_tokenizer()
        else:
            # Use DNABERT-style tokenizer
            from .tokenization import get_dnabert_tokenizer
            self.tokenizer = get_dnabert_tokenizer()
            if not self.tokenizer.vocab:
                self.tokenizer.build_vocab()
        
        # Update config vocab size
        self.config.vocab_size = self.tokenizer.get_vocab_size()
    
    def predict(self, 
                sequences: Union[str, List[str]],
                batch_size: int = 16,
                max_length: int = 4096,
                return_embeddings: bool = False) -> Dict[str, any]:
        """
        Predict disease probabilities for DNA sequences
        """
        if not self.model or not self.tokenizer:
            raise ValueError("Model and tokenizer must be loaded first")
        
        # Ensure sequences is a list
        if isinstance(sequences, str):
            sequences = [sequences]
        
        all_predictions = []
        all_embeddings = [] if return_embeddings else None
        
        # Process in batches
        for i in range(0, len(sequences), batch_size):
            batch_sequences = sequences[i:i + batch_size]
            batch_predictions = self._predict_batch(
                batch_sequences, 
                max_length, 
                return_embeddings
            )
            
            all_predictions.extend(batch_predictions['predictions'])
            
            if return_embeddings:
                all_embeddings.extend(batch_predictions['embeddings'])
        
        result = {
            'predictions': all_predictions,
            'disease_labels': self.disease_labels
        }
        
        if return_embeddings:
            result['embeddings'] = all_embeddings
        
        return result
    
    def _predict_batch(self, 
                      sequences: List[str], 
                      max_length: int,
                      return_embeddings: bool) -> Dict[str, any]:
        """Predict for a batch of sequences"""
        
        # Tokenize sequences
        batch_encodings = []
        for sequence in sequences:
            if hasattr(self.tokenizer, 'encode'):
                encoding = self.tokenizer.encode(
                    sequence, 
                    max_length=max_length, 
                    return_tensors='pt'
                )
            else:
                # Fallback for simple tokenizers
                encoding = self.tokenizer.encode(sequence, max_length=max_length)
                encoding = {k: torch.tensor([v]) for k, v in encoding.items()}
            
            batch_encodings.append(encoding)
        
        # Stack batch
        input_ids = torch.stack([enc['input_ids'].squeeze(0) for enc in batch_encodings])
        attention_mask = torch.stack([enc['attention_mask'].squeeze(0) for enc in batch_encodings])
        
        # Move to device
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_embeddings=return_embeddings
            )
        
        # Format results
        probabilities = outputs['probabilities'].cpu().numpy()
        
        predictions = []
        for i, prob_array in enumerate(probabilities):
            pred_dict = {}
            for j, disease in enumerate(self.disease_labels):
                pred_dict[disease] = float(prob_array[j])
            predictions.append(pred_dict)
        
        result = {'predictions': predictions}
        
        if return_embeddings:
            embeddings = outputs['embeddings'].cpu().numpy()
            result['embeddings'] = embeddings.tolist()
        
        return result
    
    def save_model(self, save_path: str):
        """Save model checkpoint"""
        if not self.model:
            raise ValueError("No model to save")
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'model_type': self.model_type,
            'disease_labels': self.disease_labels
        }
        
        torch.save(checkpoint, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def get_model_info(self) -> Dict[str, any]:
        """Get model information"""
        return {
            'model_type': self.model_type,
            'device': self.device,
            'vocab_size': self.config.vocab_size,
            'hidden_size': self.config.hidden_size,
            'num_layers': self.config.num_hidden_layers,
            'num_diseases': len(self.disease_labels),
            'disease_labels': self.disease_labels,
            'max_sequence_length': self.config.max_position_embeddings
        }

# Global model manager
model_manager = None

def load_caduceus_model(device: str = "cpu", model_path: Optional[str] = None) -> DNAModelManager:
    """Load Caduceus model"""
    global model_manager
    config = DNATransformerConfig(model_name="caduceus")
    model_manager = DNAModelManager(model_type="caduceus", device=device, config=config)
    model_manager.load_model(model_path)
    return model_manager

def load_dnabert_model(device: str = "cpu", model_path: Optional[str] = None) -> DNAModelManager:
    """Load DNABERT model"""
    global model_manager
    config = DNATransformerConfig(model_name="dnabert")
    model_manager = DNAModelManager(model_type="dnabert", device=device, config=config)
    model_manager.load_model(model_path)
    return model_manager

def get_model_manager() -> Optional[DNAModelManager]:
    """Get the global model manager"""
    return model_manager