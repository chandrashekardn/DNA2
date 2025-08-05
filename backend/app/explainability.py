"""
SHAP Explainability Module
Provides interpretable explanations for DNA sequence disease predictions
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from collections import defaultdict, Counter
import shap
from .model import DNAModelManager, get_model_manager
from .tokenization import get_adaptive_tokenizer, get_dnabert_tokenizer
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import warnings

# Suppress SHAP warnings
warnings.filterwarnings("ignore", category=UserWarning, module="shap")

logger = logging.getLogger(__name__)

class DNASHAPExplainer:
    """
    SHAP-based explainer for DNA sequence models
    Provides token-level and region-level explanations
    """
    
    def __init__(self, 
                 model_manager: DNAModelManager,
                 explainer_type: str = "partition",
                 max_eval_samples: int = 100,
                 batch_size: int = 16):
        
        self.model_manager = model_manager
        self.explainer_type = explainer_type
        self.max_eval_samples = max_eval_samples
        self.batch_size = batch_size
        
        self.explainer = None
        self.background_data = None
        
        # Get tokenizer
        if model_manager.model_type == "caduceus":
            self.tokenizer = get_adaptive_tokenizer()
        else:
            self.tokenizer = get_dnabert_tokenizer()
        
        logger.info(f"Initialized SHAP explainer for {model_manager.model_type} model")
    
    def _model_wrapper(self, token_sequences: np.ndarray) -> np.ndarray:
        """Wrapper function for SHAP explainer"""
        batch_size = min(self.batch_size, len(token_sequences))
        all_outputs = []
        
        for i in range(0, len(token_sequences), batch_size):
            batch = token_sequences[i:i + batch_size]
            batch_outputs = []
            
            for token_seq in batch:
                # Convert tokens back to sequence
                sequence = self._tokens_to_sequence(token_seq)
                
                # Get model prediction
                with torch.no_grad():
                    prediction = self.model_manager.predict([sequence])
                    # Extract probabilities as array
                    probs = [pred for pred in prediction['predictions'][0].values()]
                    batch_outputs.append(probs)
            
            all_outputs.extend(batch_outputs)
        
        return np.array(all_outputs)
    
    def _sequence_to_tokens(self, sequence: str) -> List[int]:
        """Convert sequence to token IDs"""
        if hasattr(self.tokenizer, 'encode'):
            encoding = self.tokenizer.encode(sequence, add_special_tokens=True)
            return encoding['input_ids']
        else:
            # Fallback for simple tokenizers
            encoding = self.tokenizer.encode(sequence)
            return encoding['input_ids']
    
    def _tokens_to_sequence(self, token_ids: Union[List[int], np.ndarray]) -> str:
        """Convert token IDs back to sequence"""
        if isinstance(token_ids, np.ndarray):
            token_ids = token_ids.tolist()
        
        if hasattr(self.tokenizer, 'decode'):
            return self.tokenizer.decode(token_ids, skip_special_tokens=True)
        else:
            # Simple reconstruction for basic tokenizers
            tokens = [self.tokenizer.inverse_vocab.get(tid, '<UNK>') for tid in token_ids]
            return ''.join([t for t in tokens if not t.startswith('<')])
    
    def fit_explainer(self, background_sequences: List[str], max_length: int = 512):
        """Fit SHAP explainer on background sequences"""
        logger.info(f"Fitting SHAP explainer on {len(background_sequences)} background sequences")
        
        # Limit background sequences for efficiency
        if len(background_sequences) > self.max_eval_samples:
            background_sequences = background_sequences[:self.max_eval_samples]
        
        # Tokenize background sequences
        background_tokens = []
        for seq in background_sequences:
            tokens = self._sequence_to_tokens(seq)
            # Pad or truncate to max_length
            if len(tokens) > max_length:
                tokens = tokens[:max_length]
            else:
                tokens.extend([0] * (max_length - len(tokens)))  # Pad with zeros
            
            background_tokens.append(tokens)
        
        self.background_data = np.array(background_tokens)
        
        # Initialize SHAP explainer
        if self.explainer_type == "partition":
            self.explainer = shap.PartitionExplainer(self._model_wrapper, self.background_data)
        elif self.explainer_type == "permutation":
            self.explainer = shap.PermutationExplainer(self._model_wrapper, self.background_data)
        else:
            # Default to partition explainer
            self.explainer = shap.PartitionExplainer(self._model_wrapper, self.background_data)
        
        logger.info("SHAP explainer fitted successfully")
    
    def explain_sequence(self, 
                        sequence: str, 
                        disease_idx: Optional[int] = None,
                        max_length: int = 512) -> Dict[str, Any]:
        """
        Generate SHAP explanations for a single sequence
        """
        if self.explainer is None:
            raise ValueError("Explainer must be fitted first")
        
        # Tokenize sequence
        tokens = self._sequence_to_tokens(sequence)
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
            sequence = sequence[:max_length]  # Truncate original sequence too
        else:
            tokens.extend([0] * (max_length - len(tokens)))
        
        # Get SHAP values
        token_array = np.array([tokens])
        
        try:
            shap_values = self.explainer(token_array)
            
            if hasattr(shap_values, 'values'):
                attributions = shap_values.values[0]  # Shape: [seq_len, num_diseases]
            else:
                attributions = shap_values[0]
            
        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            # Return empty explanation
            return {
                'sequence': sequence,
                'attributions': [],
                'important_regions': [],
                'token_attributions': {},
                'summary_stats': {}
            }
        
        # Process attributions
        disease_labels = self.model_manager.disease_labels
        
        if disease_idx is not None:
            # Focus on specific disease
            disease_attributions = attributions[:, disease_idx]
            focus_diseases = [disease_labels[disease_idx]]
        else:
            # Use average across all diseases
            disease_attributions = np.mean(attributions, axis=1)
            focus_diseases = disease_labels
        
        # Convert tokens back to sequence parts for interpretation
        token_contributions = self._process_token_attributions(
            tokens[:len(sequence)], disease_attributions, sequence
        )
        
        # Identify important regions
        important_regions = self._identify_important_regions(
            sequence, token_contributions, threshold=0.1
        )
        
        # Calculate summary statistics
        summary_stats = self._calculate_summary_stats(disease_attributions)
        
        explanation = {
            'sequence': sequence,
            'disease_focus': focus_diseases,
            'attributions': disease_attributions.tolist()[:len(sequence)],
            'token_attributions': token_contributions,
            'important_regions': important_regions,
            'summary_stats': summary_stats,
            'motif_analysis': self._analyze_motifs(sequence, token_contributions)
        }
        
        return explanation
    
    def _process_token_attributions(self, 
                                   token_ids: List[int], 
                                   attributions: np.ndarray,
                                   original_sequence: str) -> Dict[str, Any]:
        """Process token-level attributions"""
        
        token_contributions = []
        
        # Map tokens back to sequence positions
        if hasattr(self.tokenizer, 'tokenize'):
            # For adaptive tokenizer
            tokens = self.tokenizer.tokenize(original_sequence, add_special_tokens=False)
            
            # Align tokens with attributions
            for i, (token, attribution) in enumerate(zip(tokens, attributions)):
                if i < len(tokens) and token not in ['<CLS>', '<SEP>', '<PAD>']:
                    token_contributions.append({
                        'token': token,
                        'attribution': float(attribution),
                        'position': i,
                        'is_positive': attribution > 0,
                        'magnitude': abs(float(attribution))
                    })
        else:
            # Simple k-mer tokenization
            k = getattr(self.tokenizer, 'k', 6)
            for i in range(len(original_sequence) - k + 1):
                if i < len(attributions):
                    kmer = original_sequence[i:i+k]
                    attribution = attributions[i]
                    
                    token_contributions.append({
                        'token': kmer,
                        'attribution': float(attribution),
                        'position': i,
                        'is_positive': attribution > 0,
                        'magnitude': abs(float(attribution))
                    })
        
        return {
            'tokens': token_contributions,
            'top_positive': sorted(
                [t for t in token_contributions if t['is_positive']], 
                key=lambda x: x['magnitude'], reverse=True
            )[:10],
            'top_negative': sorted(
                [t for t in token_contributions if not t['is_positive']], 
                key=lambda x: x['magnitude'], reverse=True
            )[:10]
        }
    
    def _identify_important_regions(self, 
                                   sequence: str,
                                   token_contributions: Dict[str, Any],
                                   threshold: float = 0.1) -> List[Dict[str, Any]]:
        """Identify important genomic regions"""
        
        tokens = token_contributions['tokens']
        if not tokens:
            return []
        
        # Group tokens into regions based on attribution magnitude
        important_regions = []
        current_region = None
        
        for token in tokens:
            if token['magnitude'] > threshold:
                if current_region is None:
                    # Start new region
                    current_region = {
                        'start_position': token['position'],
                        'end_position': token['position'] + len(token['token']),
                        'tokens': [token],
                        'total_attribution': token['attribution'],
                        'effect_type': 'positive' if token['is_positive'] else 'negative'
                    }
                elif (token['position'] - current_region['end_position'] <= 10 and 
                      (token['is_positive'] == (current_region['effect_type'] == 'positive'))):
                    # Extend current region
                    current_region['end_position'] = token['position'] + len(token['token'])
                    current_region['tokens'].append(token)
                    current_region['total_attribution'] += token['attribution']
                else:
                    # Save current region and start new one
                    current_region['sequence'] = sequence[
                        current_region['start_position']:current_region['end_position']
                    ]
                    current_region['average_attribution'] = (
                        current_region['total_attribution'] / len(current_region['tokens'])
                    )
                    current_region['length'] = len(current_region['sequence'])
                    important_regions.append(current_region)
                    
                    # Start new region
                    current_region = {
                        'start_position': token['position'],
                        'end_position': token['position'] + len(token['token']),
                        'tokens': [token],
                        'total_attribution': token['attribution'],
                        'effect_type': 'positive' if token['is_positive'] else 'negative'
                    }
        
        # Add final region
        if current_region is not None:
            current_region['sequence'] = sequence[
                current_region['start_position']:current_region['end_position']
            ]
            current_region['average_attribution'] = (
                current_region['total_attribution'] / len(current_region['tokens'])
            )
            current_region['length'] = len(current_region['sequence'])
            important_regions.append(current_region)
        
        # Sort by attribution magnitude
        important_regions.sort(key=lambda x: abs(x['average_attribution']), reverse=True)
        
        return important_regions[:10]  # Return top 10 regions
    
    def _calculate_summary_stats(self, attributions: np.ndarray) -> Dict[str, float]:
        """Calculate summary statistics for attributions"""
        
        positive_attrs = attributions[attributions > 0]
        negative_attrs = attributions[attributions < 0]
        
        return {
            'total_positive_attribution': float(np.sum(positive_attrs)) if len(positive_attrs) > 0 else 0.0,
            'total_negative_attribution': float(np.sum(negative_attrs)) if len(negative_attrs) > 0 else 0.0,
            'mean_attribution': float(np.mean(attributions)),
            'std_attribution': float(np.std(attributions)),
            'max_positive': float(np.max(positive_attrs)) if len(positive_attrs) > 0 else 0.0,
            'max_negative': float(np.min(negative_attrs)) if len(negative_attrs) > 0 else 0.0,
            'num_positive_tokens': int(len(positive_attrs)),
            'num_negative_tokens': int(len(negative_attrs))
        }
    
    def _analyze_motifs(self, 
                       sequence: str,
                       token_contributions: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze important motifs and patterns"""
        
        # Common genomic motifs to search for
        motifs = {
            'CpG_sites': 'CG',
            'TATA_box': 'TATAAA',
            'Kozak_sequence': 'CCACC',  # Simplified
            'Poly_A_signal': 'AATAAA',
            'GC_rich_regions': 'GGGGCCCC',  # Example
            'AT_rich_regions': 'AAAATTTT'   # Example
        }
        
        motif_analysis = {}
        
        # Find motif occurrences and their attributions
        for motif_name, motif_seq in motifs.items():
            occurrences = []
            
            # Search for motif in sequence
            start = 0
            while True:
                pos = sequence.find(motif_seq, start)
                if pos == -1:
                    break
                
                # Find corresponding attribution
                # Average attribution over motif region
                relevant_tokens = [
                    token for token in token_contributions['tokens']
                    if token['position'] >= pos and token['position'] < pos + len(motif_seq)
                ]
                
                if relevant_tokens:
                    avg_attribution = np.mean([token['attribution'] for token in relevant_tokens])
                    
                    occurrences.append({
                        'position': pos,
                        'sequence': motif_seq,
                        'attribution': float(avg_attribution)
                    })
                
                start = pos + 1
            
            motif_analysis[motif_name] = {
                'occurrences': len(occurrences),
                'positions': [occ['position'] for occ in occurrences],
                'average_attribution': float(np.mean([occ['attribution'] for occ in occurrences])) if occurrences else 0.0,
                'max_attribution': float(np.max([occ['attribution'] for occ in occurrences])) if occurrences else 0.0
            }
        
        # Analyze k-mer importance
        kmer_importance = defaultdict(list)
        for token in token_contributions['tokens']:
            kmer_importance[token['token']].append(token['magnitude'])
        
        # Get top k-mers by average importance
        top_kmers = {}
        for kmer, importances in kmer_importance.items():
            if len(kmer) >= 3:  # Only consider k-mers of length 3+
                top_kmers[kmer] = {
                    'count': len(importances),
                    'average_importance': float(np.mean(importances)),
                    'max_importance': float(np.max(importances))
                }
        
        # Sort and take top 10
        sorted_kmers = sorted(
            top_kmers.items(), 
            key=lambda x: x[1]['average_importance'], 
            reverse=True
        )
        
        motif_analysis['top_kmers'] = dict(sorted_kmers[:10])
        
        return motif_analysis
    
    def explain_multiple_sequences(self, 
                                  sequences: List[str],
                                  disease_idx: Optional[int] = None,
                                  max_length: int = 512) -> List[Dict[str, Any]]:
        """Explain multiple sequences efficiently"""
        
        explanations = []
        
        for i, sequence in enumerate(sequences):
            logger.info(f"Explaining sequence {i+1}/{len(sequences)}")
            
            try:
                explanation = self.explain_sequence(
                    sequence, disease_idx=disease_idx, max_length=max_length
                )
                explanations.append(explanation)
                
            except Exception as e:
                logger.error(f"Failed to explain sequence {i}: {e}")
                # Add empty explanation
                explanations.append({
                    'sequence': sequence,
                    'error': str(e),
                    'attributions': [],
                    'important_regions': []
                })
        
        return explanations
    
    def generate_explanation_report(self, 
                                   explanation: Dict[str, Any],
                                   save_path: Optional[str] = None) -> str:
        """Generate a human-readable explanation report"""
        
        sequence = explanation['sequence']
        regions = explanation.get('important_regions', [])
        motifs = explanation.get('motif_analysis', {})
        summary = explanation.get('summary_stats', {})
        
        report_lines = [
            "DNA Sequence Explainability Report",
            "=" * 40,
            f"Sequence Length: {len(sequence)} nucleotides",
            f"GC Content: {(sequence.count('G') + sequence.count('C')) / len(sequence) * 100:.2f}%",
            "",
            "Summary Statistics:",
            f"  Total Positive Attribution: {summary.get('total_positive_attribution', 0):.4f}",
            f"  Total Negative Attribution: {summary.get('total_negative_attribution', 0):.4f}",
            f"  Mean Attribution: {summary.get('mean_attribution', 0):.4f}",
            "",
            f"Important Regions ({len(regions)} found):"
        ]
        
        for i, region in enumerate(regions[:5], 1):  # Show top 5 regions
            report_lines.extend([
                f"  Region {i}: Position {region['start_position']}-{region['end_position']}",
                f"    Sequence: {region['sequence']}",
                f"    Effect: {region['effect_type']}",
                f"    Attribution: {region['average_attribution']:.4f}",
                ""
            ])
        
        # Add motif analysis
        report_lines.extend([
            "Motif Analysis:",
        ])
        
        for motif_name, motif_data in motifs.items():
            if motif_name != 'top_kmers' and motif_data['occurrences'] > 0:
                report_lines.append(
                    f"  {motif_name}: {motif_data['occurrences']} occurrences, "
                    f"avg attribution: {motif_data['average_attribution']:.4f}"
                )
        
        # Add top k-mers
        if 'top_kmers' in motifs:
            report_lines.extend([
                "",
                "Most Important K-mers:"
            ])
            
            for kmer, data in list(motifs['top_kmers'].items())[:5]:
                report_lines.append(
                    f"  {kmer}: importance {data['average_importance']:.4f} "
                    f"(count: {data['count']})"
                )
        
        report_text = "\n".join(report_lines)
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Explanation report saved to {save_path}")
        
        return report_text

class ExplainabilityManager:
    """
    High-level manager for DNA sequence explainability
    """
    
    def __init__(self, model_manager: Optional[DNAModelManager] = None):
        self.model_manager = model_manager or get_model_manager()
        self.explainer = None
        
        if self.model_manager is None:
            logger.warning("No model manager provided. Load a model first.")
    
    def initialize_explainer(self, 
                           background_sequences: List[str],
                           explainer_type: str = "partition") -> DNASHAPExplainer:
        """Initialize and fit the SHAP explainer"""
        
        if self.model_manager is None:
            raise ValueError("Model manager must be set before initializing explainer")
        
        self.explainer = DNASHAPExplainer(
            model_manager=self.model_manager,
            explainer_type=explainer_type
        )
        
        self.explainer.fit_explainer(background_sequences)
        return self.explainer
    
    def explain_prediction(self, 
                          sequence: str,
                          disease_name: Optional[str] = None) -> Dict[str, Any]:
        """Generate explanation for a single prediction"""
        
        if self.explainer is None:
            raise ValueError("Explainer must be initialized first")
        
        # Convert disease name to index if provided
        disease_idx = None
        if disease_name:
            try:
                disease_idx = self.model_manager.disease_labels.index(disease_name)
            except ValueError:
                logger.warning(f"Disease '{disease_name}' not found in model labels")
        
        return self.explainer.explain_sequence(sequence, disease_idx=disease_idx)
    
    def generate_comprehensive_analysis(self,
                                      sequence: str,
                                      patient_id: Optional[str] = None) -> Dict[str, Any]:
        """Generate comprehensive analysis including predictions and explanations"""
        
        # Get model predictions
        predictions = self.model_manager.predict([sequence], return_embeddings=True)
        
        # Get explanations for top predicted diseases
        disease_probs = predictions['predictions'][0]
        top_diseases = sorted(disease_probs.items(), key=lambda x: x[1], reverse=True)[:3]
        
        explanations = {}
        for disease_name, prob in top_diseases:
            if prob > 0.1:  # Only explain diseases with significant probability
                explanation = self.explain_prediction(sequence, disease_name)
                explanations[disease_name] = explanation
        
        # Compile comprehensive analysis
        analysis = {
            'patient_id': patient_id,
            'sequence_info': {
                'length': len(sequence),
                'gc_content': (sequence.count('G') + sequence.count('C')) / len(sequence),
                'complexity': self._calculate_sequence_complexity(sequence)
            },
            'predictions': disease_probs,
            'top_predictions': dict(top_diseases),
            'explanations': explanations,
            'embeddings': predictions.get('embeddings', [])
        }
        
        return analysis
    
    def _calculate_sequence_complexity(self, sequence: str) -> float:
        """Calculate sequence complexity using Shannon entropy"""
        if len(sequence) == 0:
            return 0.0
        
        # Count nucleotide frequencies
        counts = Counter(sequence)
        total = len(sequence)
        
        # Calculate Shannon entropy
        entropy = -sum((count/total) * np.log2(count/total) 
                      for count in counts.values() if count > 0)
        
        # Normalize to 0-1 range
        return entropy / 2.0

# Global explainability manager
explainability_manager = ExplainabilityManager()

def get_explainability_manager() -> ExplainabilityManager:
    """Get the global explainability manager"""
    return explainability_manager

def initialize_explainer(background_sequences: List[str], 
                        model_manager: Optional[DNAModelManager] = None) -> DNASHAPExplainer:
    """Initialize the global explainer"""
    global explainability_manager
    
    if model_manager:
        explainability_manager.model_manager = model_manager
    
    return explainability_manager.initialize_explainer(background_sequences)