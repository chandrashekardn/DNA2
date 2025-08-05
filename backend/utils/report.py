"""
Report Generator Module
Creates comprehensive PDF and HTML reports with predictions and SHAP insights
"""

import os
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.io as pio
from jinja2 import Template
import pdfkit
from weasyprint import HTML, CSS

logger = logging.getLogger(__name__)

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class DNAAnalysisReportGenerator:
    """
    Comprehensive report generator for DNA analysis results
    Supports both PDF and HTML output formats
    """
    
    def __init__(self, 
                 output_dir: str = "/tmp/reports",
                 template_dir: Optional[str] = None):
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.template_dir = Path(template_dir) if template_dir else None
        
        # Initialize plot settings
        self.plot_config = {
            'figure_size': (12, 8),
            'dpi': 300,
            'color_palette': 'viridis',
            'font_size': 12
        }
        
        logger.info(f"Report generator initialized. Output directory: {self.output_dir}")
    
    def generate_comprehensive_report(self,
                                    analysis_data: Dict[str, Any],
                                    format_type: str = "html",
                                    filename: Optional[str] = None) -> str:
        """
        Generate comprehensive analysis report
        
        Args:
            analysis_data: Complete analysis results including predictions and explanations
            format_type: Output format ('html' or 'pdf')
            filename: Custom filename (optional)
            
        Returns:
            Path to generated report file
        """
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            patient_id = analysis_data.get('patient_id', 'unknown')
            filename = f"dna_analysis_report_{patient_id}_{timestamp}"
        
        # Prepare report data
        report_data = self._prepare_report_data(analysis_data)
        
        # Generate visualizations
        visualizations = self._generate_visualizations(analysis_data)
        
        # Generate report based on format
        if format_type.lower() == 'pdf':
            output_file = self._generate_pdf_report(report_data, visualizations, filename)
        else:
            output_file = self._generate_html_report(report_data, visualizations, filename)
        
        logger.info(f"Report generated: {output_file}")
        return str(output_file)
    
    def _prepare_report_data(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare and structure data for report generation"""
        
        sequence_info = analysis_data.get('sequence_info', {})
        predictions = analysis_data.get('predictions', {})
        explanations = analysis_data.get('explanations', {})
        
        # Calculate additional statistics
        sequence_length = sequence_info.get('length', 0)
        gc_content = sequence_info.get('gc_content', 0)
        complexity = sequence_info.get('complexity', 0)
        
        # Prepare prediction summary
        prediction_summary = []
        for disease, probability in predictions.items():
            risk_level = self._categorize_risk(probability)
            prediction_summary.append({
                'disease': disease,
                'probability': probability,
                'risk_level': risk_level,
                'percentage': f"{probability * 100:.1f}%"
            })
        
        # Sort by probability
        prediction_summary.sort(key=lambda x: x['probability'], reverse=True)
        
        # Prepare explanation summary
        explanation_summary = {}
        for disease, explanation in explanations.items():
            important_regions = explanation.get('important_regions', [])
            motif_analysis = explanation.get('motif_analysis', {})
            
            explanation_summary[disease] = {
                'num_important_regions': len(important_regions),
                'top_regions': important_regions[:3],  # Top 3 regions
                'significant_motifs': self._extract_significant_motifs(motif_analysis),
                'summary_stats': explanation.get('summary_stats', {})
            }
        
        return {
            'patient_id': analysis_data.get('patient_id', 'N/A'),
            'analysis_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'sequence_info': {
                'length': sequence_length,
                'gc_content_percent': f"{gc_content * 100:.2f}",
                'complexity_score': f"{complexity:.3f}",
                'classification': self._classify_sequence(sequence_length, gc_content)
            },
            'prediction_summary': prediction_summary,
            'explanation_summary': explanation_summary,
            'high_risk_diseases': [p for p in prediction_summary if p['risk_level'] == 'High'],
            'medium_risk_diseases': [p for p in prediction_summary if p['risk_level'] == 'Medium'],
            'model_info': {
                'model_type': 'Caduceus DNA Transformer',
                'analysis_version': '1.0',
                'confidence_threshold': 0.7
            }
        }
    
    def _categorize_risk(self, probability: float) -> str:
        """Categorize risk level based on probability"""
        if probability >= 0.7:
            return "High"
        elif probability >= 0.3:
            return "Medium"
        else:
            return "Low"
    
    def _classify_sequence(self, length: int, gc_content: float) -> str:
        """Classify sequence based on characteristics"""
        if length < 1000:
            length_class = "Short"
        elif length < 10000:
            length_class = "Medium"
        else:
            length_class = "Long"
        
        if gc_content < 0.4:
            gc_class = "AT-rich"
        elif gc_content > 0.6:
            gc_class = "GC-rich"
        else:
            gc_class = "Balanced"
        
        return f"{length_class}, {gc_class}"
    
    def _extract_significant_motifs(self, motif_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract significant motifs from analysis"""
        significant_motifs = []
        
        # Process standard motifs
        for motif_name, motif_data in motif_analysis.items():
            if motif_name == 'top_kmers':
                continue
            
            if isinstance(motif_data, dict) and motif_data.get('occurrences', 0) > 0:
                avg_attr = motif_data.get('average_attribution', 0)
                if abs(avg_attr) > 0.01:  # Significance threshold
                    significant_motifs.append({
                        'name': motif_name.replace('_', ' ').title(),
                        'occurrences': motif_data['occurrences'],
                        'attribution': avg_attr,
                        'effect': 'Positive' if avg_attr > 0 else 'Negative'
                    })
        
        # Add top k-mers
        top_kmers = motif_analysis.get('top_kmers', {})
        for kmer, kmer_data in list(top_kmers.items())[:5]:  # Top 5 k-mers
            significant_motifs.append({
                'name': f"K-mer: {kmer}",
                'occurrences': kmer_data['count'],
                'attribution': kmer_data['average_importance'],
                'effect': 'Important'
            })
        
        return sorted(significant_motifs, key=lambda x: abs(x['attribution']), reverse=True)
    
    def _generate_visualizations(self, analysis_data: Dict[str, Any]) -> Dict[str, str]:
        """Generate all visualizations and return file paths"""
        
        visualizations = {}
        
        # 1. Disease Risk Chart
        viz_path = self._create_disease_risk_chart(analysis_data)
        if viz_path:
            visualizations['disease_risk_chart'] = viz_path
        
        # 2. Sequence Attribution Heatmap
        viz_path = self._create_attribution_heatmap(analysis_data)
        if viz_path:
            visualizations['attribution_heatmap'] = viz_path
        
        # 3. Important Regions Plot
        viz_path = self._create_important_regions_plot(analysis_data)
        if viz_path:
            visualizations['important_regions'] = viz_path
        
        # 4. Motif Analysis Chart
        viz_path = self._create_motif_analysis_chart(analysis_data)
        if viz_path:
            visualizations['motif_analysis'] = viz_path
        
        # 5. Sequence Composition Chart
        viz_path = self._create_sequence_composition_chart(analysis_data)
        if viz_path:
            visualizations['sequence_composition'] = viz_path
        
        return visualizations
    
    def _create_disease_risk_chart(self, analysis_data: Dict[str, Any]) -> Optional[str]:
        """Create disease risk probability chart"""
        
        predictions = analysis_data.get('predictions', {})
        if not predictions:
            return None
        
        # Prepare data
        diseases = list(predictions.keys())
        probabilities = list(predictions.values())
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.plot_config['figure_size'], dpi=self.plot_config['dpi'])
        
        # Create horizontal bar chart
        colors = ['red' if p >= 0.7 else 'orange' if p >= 0.3 else 'green' for p in probabilities]
        bars = ax.barh(diseases, probabilities, color=colors, alpha=0.7)
        
        # Customize chart
        ax.set_xlabel('Disease Risk Probability', fontsize=self.plot_config['font_size'])
        ax.set_title('Disease Risk Assessment', fontsize=self.plot_config['font_size'] + 2, fontweight='bold')
        ax.set_xlim(0, 1)
        
        # Add percentage labels
        for bar, prob in zip(bars, probabilities):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{prob*100:.1f}%', ha='left', va='center', fontsize=10)
        
        # Add risk level legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.7, label='High Risk (≥70%)'),
            Patch(facecolor='orange', alpha=0.7, label='Medium Risk (30-70%)'),
            Patch(facecolor='green', alpha=0.7, label='Low Risk (<30%)')
        ]
        ax.legend(handles=legend_elements, loc='lower right')
        
        plt.tight_layout()
        
        # Save chart
        chart_path = self.output_dir / f"disease_risk_chart_{uuid.uuid4().hex[:8]}.png"
        plt.savefig(chart_path, dpi=self.plot_config['dpi'], bbox_inches='tight')
        plt.close()
        
        return str(chart_path)
    
    def _create_attribution_heatmap(self, analysis_data: Dict[str, Any]) -> Optional[str]:
        """Create sequence attribution heatmap"""
        
        explanations = analysis_data.get('explanations', {})
        if not explanations:
            return None
        
        # Get the first explanation for visualization
        first_disease = list(explanations.keys())[0]
        explanation = explanations[first_disease]
        
        attributions = explanation.get('attributions', [])
        if not attributions:
            return None
        
        # Prepare data for heatmap
        # Reshape attributions for better visualization
        seq_len = len(attributions)
        if seq_len > 1000:
            # Downsample for large sequences
            step = seq_len // 1000
            attributions = attributions[::step]
            seq_len = len(attributions)
        
        # Create 2D array for heatmap (reshape into rows)
        rows = min(20, seq_len // 20 + 1)
        cols = seq_len // rows + 1
        
        heatmap_data = np.zeros((rows, cols))
        for i, attr in enumerate(attributions):
            row = i // cols
            col = i % cols
            if row < rows:
                heatmap_data[row, col] = attr
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(15, 6), dpi=self.plot_config['dpi'])
        
        im = ax.imshow(heatmap_data, cmap='RdBu_r', aspect='auto')
        
        ax.set_title(f'Sequence Attribution Heatmap - {first_disease}', 
                    fontsize=self.plot_config['font_size'] + 2, fontweight='bold')
        ax.set_xlabel('Sequence Position (grouped)', fontsize=self.plot_config['font_size'])
        ax.set_ylabel('Sequence Segments', fontsize=self.plot_config['font_size'])
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Attribution Score', fontsize=self.plot_config['font_size'])
        
        plt.tight_layout()
        
        # Save heatmap
        heatmap_path = self.output_dir / f"attribution_heatmap_{uuid.uuid4().hex[:8]}.png"
        plt.savefig(heatmap_path, dpi=self.plot_config['dpi'], bbox_inches='tight')
        plt.close()
        
        return str(heatmap_path)
    
    def _create_important_regions_plot(self, analysis_data: Dict[str, Any]) -> Optional[str]:
        """Create important regions visualization"""
        
        explanations = analysis_data.get('explanations', {})
        if not explanations:
            return None
        
        fig, axes = plt.subplots(len(explanations), 1, 
                                figsize=(12, 3 * len(explanations)), 
                                dpi=self.plot_config['dpi'])
        
        if len(explanations) == 1:
            axes = [axes]
        
        for idx, (disease, explanation) in enumerate(explanations.items()):
            regions = explanation.get('important_regions', [])[:5]  # Top 5 regions
            
            if not regions:
                continue
            
            ax = axes[idx]
            
            # Plot regions
            positions = [r['start_position'] for r in regions]
            attributions = [abs(r['average_attribution']) for r in regions]
            colors = ['red' if r['effect_type'] == 'positive' else 'blue' for r in regions]
            
            bars = ax.bar(range(len(positions)), attributions, color=colors, alpha=0.7)
            
            # Customize
            ax.set_title(f'Important Regions - {disease}', fontweight='bold')
            ax.set_xlabel('Region Rank')
            ax.set_ylabel('Attribution Magnitude')
            ax.set_xticks(range(len(positions)))
            ax.set_xticklabels([f'Pos {pos}' for pos in positions], rotation=45)
            
            # Add value labels
            for bar, attr in zip(bars, attributions):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                       f'{attr:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        # Save plot
        regions_path = self.output_dir / f"important_regions_{uuid.uuid4().hex[:8]}.png"
        plt.savefig(regions_path, dpi=self.plot_config['dpi'], bbox_inches='tight')
        plt.close()
        
        return str(regions_path)
    
    def _create_motif_analysis_chart(self, analysis_data: Dict[str, Any]) -> Optional[str]:
        """Create motif analysis chart"""
        
        explanations = analysis_data.get('explanations', {})
        if not explanations:
            return None
        
        # Collect all motif data
        all_motifs = {}
        
        for disease, explanation in explanations.items():
            motif_analysis = explanation.get('motif_analysis', {})
            
            for motif_name, motif_data in motif_analysis.items():
                if motif_name == 'top_kmers':
                    continue
                    
                if isinstance(motif_data, dict) and motif_data.get('occurrences', 0) > 0:
                    if motif_name not in all_motifs:
                        all_motifs[motif_name] = {
                            'occurrences': 0,
                            'avg_attribution': 0,
                            'diseases': []
                        }
                    
                    all_motifs[motif_name]['occurrences'] += motif_data['occurrences']
                    all_motifs[motif_name]['avg_attribution'] += motif_data.get('average_attribution', 0)
                    all_motifs[motif_name]['diseases'].append(disease)
        
        if not all_motifs:
            return None
        
        # Average attributions
        for motif_data in all_motifs.values():
            motif_data['avg_attribution'] /= len(motif_data['diseases'])
        
        # Create chart
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=self.plot_config['dpi'])
        
        # Motif occurrences
        motif_names = list(all_motifs.keys())
        occurrences = [all_motifs[m]['occurrences'] for m in motif_names]
        
        ax1.bar(motif_names, occurrences, alpha=0.7, color='skyblue')
        ax1.set_title('Motif Occurrences', fontweight='bold')
        ax1.set_xlabel('Motif Type')
        ax1.set_ylabel('Number of Occurrences')
        ax1.tick_params(axis='x', rotation=45)
        
        # Motif attributions
        attributions = [all_motifs[m]['avg_attribution'] for m in motif_names]
        colors = ['red' if attr > 0 else 'blue' for attr in attributions]
        
        ax2.bar(motif_names, attributions, alpha=0.7, color=colors)
        ax2.set_title('Average Motif Attribution', fontweight='bold')
        ax2.set_xlabel('Motif Type')
        ax2.set_ylabel('Average Attribution Score')
        ax2.tick_params(axis='x', rotation=45)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        plt.tight_layout()
        
        # Save chart
        motif_path = self.output_dir / f"motif_analysis_{uuid.uuid4().hex[:8]}.png"
        plt.savefig(motif_path, dpi=self.plot_config['dpi'], bbox_inches='tight')
        plt.close()
        
        return str(motif_path)
    
    def _create_sequence_composition_chart(self, analysis_data: Dict[str, Any]) -> Optional[str]:
        """Create sequence composition chart"""
        
        # This would need the actual sequence, but for now create a placeholder
        # based on GC content
        sequence_info = analysis_data.get('sequence_info', {})
        gc_content = float(sequence_info.get('gc_content_percent', '50').replace('%', ''))
        
        # Estimate nucleotide composition
        at_content = 100 - gc_content
        composition = {
            'A': at_content / 2,
            'T': at_content / 2,
            'G': gc_content / 2,
            'C': gc_content / 2
        }
        
        # Create pie chart
        fig, ax = plt.subplots(figsize=(8, 8), dpi=self.plot_config['dpi'])
        
        nucleotides = list(composition.keys())
        percentages = list(composition.values())
        colors = ['lightcoral', 'lightskyblue', 'lightgreen', 'khaki']
        
        wedges, texts, autotexts = ax.pie(percentages, labels=nucleotides, colors=colors,
                                         autopct='%1.1f%%', startangle=90)
        
        ax.set_title('Sequence Nucleotide Composition', 
                    fontsize=self.plot_config['font_size'] + 2, fontweight='bold')
        
        # Add statistics
        stats_text = f"GC Content: {gc_content:.1f}%\nAT Content: {at_content:.1f}%"
        ax.text(1.2, 0.5, stats_text, transform=ax.transAxes, fontsize=12,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        
        # Save chart
        composition_path = self.output_dir / f"sequence_composition_{uuid.uuid4().hex[:8]}.png"
        plt.savefig(composition_path, dpi=self.plot_config['dpi'], bbox_inches='tight')
        plt.close()
        
        return str(composition_path)
    
    def _generate_html_report(self, 
                             report_data: Dict[str, Any],
                             visualizations: Dict[str, str],
                             filename: str) -> Path:
        """Generate HTML report"""
        
        # HTML template
        html_template = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>DNA Analysis Report - {{ report_data.patient_id }}</title>
            <style>
                body {
                    font-family: 'Arial', sans-serif;
                    line-height: 1.6;
                    color: #333;
                    max-width: 1200px;
                    margin: 0 auto;
                    padding: 20px;
                    background-color: #f8f9fa;
                }
                .header {
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 30px;
                    border-radius: 10px;
                    margin-bottom: 30px;
                    text-align: center;
                }
                .section {
                    background: white;
                    padding: 20px;
                    margin-bottom: 20px;
                    border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }
                .risk-high { color: #dc3545; font-weight: bold; }
                .risk-medium { color: #fd7e14; font-weight: bold; }
                .risk-low { color: #28a745; font-weight: bold; }
                .stats-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 20px;
                    margin-bottom: 20px;
                }
                .stat-card {
                    background: #f8f9fa;
                    padding: 15px;
                    border-radius: 8px;
                    text-align: center;
                }
                .visualization {
                    text-align: center;
                    margin: 20px 0;
                }
                .visualization img {
                    max-width: 100%;
                    border-radius: 8px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                }
                table {
                    width: 100%;
                    border-collapse: collapse;
                    margin: 20px 0;
                }
                th, td {
                    padding: 12px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }
                th {
                    background-color: #f8f9fa;
                    font-weight: bold;
                }
                .footer {
                    text-align: center;
                    margin-top: 40px;
                    padding: 20px;
                    background: #e9ecef;
                    border-radius: 10px;
                    font-size: 0.9em;
                    color: #666;
                }
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🧬 DNA Analysis Report</h1>
                <p>Patient ID: {{ report_data.patient_id }}</p>
                <p>Analysis Date: {{ report_data.analysis_date }}</p>
            </div>

            <div class="section">
                <h2>📊 Sequence Information</h2>
                <div class="stats-grid">
                    <div class="stat-card">
                        <h3>{{ report_data.sequence_info.length }}</h3>
                        <p>Nucleotides</p>
                    </div>
                    <div class="stat-card">
                        <h3>{{ report_data.sequence_info.gc_content_percent }}%</h3>
                        <p>GC Content</p>
                    </div>
                    <div class="stat-card">
                        <h3>{{ report_data.sequence_info.complexity_score }}</h3>
                        <p>Complexity Score</p>
                    </div>
                    <div class="stat-card">
                        <h3>{{ report_data.sequence_info.classification }}</h3>
                        <p>Classification</p>
                    </div>
                </div>
                
                {% if visualizations.sequence_composition %}
                <div class="visualization">
                    <img src="file://{{ visualizations.sequence_composition }}" alt="Sequence Composition">
                </div>
                {% endif %}
            </div>

            <div class="section">
                <h2>🩺 Disease Risk Assessment</h2>
                
                {% if report_data.high_risk_diseases %}
                <h3 style="color: #dc3545;">High Risk Diseases</h3>
                <table>
                    <thead>
                        <tr><th>Disease</th><th>Risk Probability</th><th>Risk Level</th></tr>
                    </thead>
                    <tbody>
                        {% for disease in report_data.high_risk_diseases %}
                        <tr>
                            <td>{{ disease.disease }}</td>
                            <td>{{ disease.percentage }}</td>
                            <td class="risk-high">{{ disease.risk_level }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
                {% endif %}
                
                {% if report_data.medium_risk_diseases %}
                <h3 style="color: #fd7e14;">Medium Risk Diseases</h3>
                <table>
                    <thead>
                        <tr><th>Disease</th><th>Risk Probability</th><th>Risk Level</th></tr>
                    </thead>
                    <tbody>
                        {% for disease in report_data.medium_risk_diseases %}
                        <tr>
                            <td>{{ disease.disease }}</td>
                            <td>{{ disease.percentage }}</td>
                            <td class="risk-medium">{{ disease.risk_level }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
                {% endif %}
                
                {% if visualizations.disease_risk_chart %}
                <div class="visualization">
                    <img src="file://{{ visualizations.disease_risk_chart }}" alt="Disease Risk Chart">
                </div>
                {% endif %}
            </div>

            {% if visualizations.attribution_heatmap %}
            <div class="section">
                <h2>🧠 Sequence Attribution Analysis</h2>
                <div class="visualization">
                    <img src="file://{{ visualizations.attribution_heatmap }}" alt="Attribution Heatmap">
                </div>
            </div>
            {% endif %}

            {% if visualizations.important_regions %}
            <div class="section">
                <h2>📍 Important Genomic Regions</h2>
                <div class="visualization">
                    <img src="file://{{ visualizations.important_regions }}" alt="Important Regions">
                </div>
            </div>
            {% endif %}

            {% if visualizations.motif_analysis %}
            <div class="section">
                <h2>🔍 Motif Analysis</h2>
                <div class="visualization">
                    <img src="file://{{ visualizations.motif_analysis }}" alt="Motif Analysis">
                </div>
            </div>
            {% endif %}

            <div class="footer">
                <p>Generated by Caduceus DNA Analysis System v{{ report_data.model_info.analysis_version }}</p>
                <p>This report is for research purposes only and should not be used for clinical decision making.</p>
            </div>
        </body>
        </html>
        """
        
        # Render template
        template = Template(html_template)
        html_content = template.render(report_data=report_data, visualizations=visualizations)
        
        # Save HTML file
        html_file = self.output_dir / f"{filename}.html"
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return html_file
    
    def _generate_pdf_report(self, 
                            report_data: Dict[str, Any],
                            visualizations: Dict[str, str],
                            filename: str) -> Path:
        """Generate PDF report using HTML template"""
        
        # First generate HTML
        html_file = self._generate_html_report(report_data, visualizations, filename)
        
        # Convert to PDF using weasyprint
        try:
            pdf_file = self.output_dir / f"{filename}.pdf"
            HTML(filename=str(html_file)).write_pdf(str(pdf_file))
            
            # Clean up temporary HTML file
            html_file.unlink()
            
            return pdf_file
            
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            logger.info("Returning HTML file instead")
            return html_file

class ReportManager:
    """High-level manager for report generation"""
    
    def __init__(self, output_dir: str = "/tmp/reports"):
        self.generator = DNAAnalysisReportGenerator(output_dir)
        
    def create_analysis_report(self,
                             analysis_results: Dict[str, Any],
                             format_type: str = "html",
                             patient_id: Optional[str] = None) -> str:
        """Create analysis report from results"""
        
        if patient_id:
            analysis_results['patient_id'] = patient_id
        
        return self.generator.generate_comprehensive_report(
            analysis_results, 
            format_type=format_type
        )
    
    def create_batch_reports(self,
                           batch_results: List[Dict[str, Any]],
                           format_type: str = "html") -> List[str]:
        """Create reports for multiple analyses"""
        
        report_files = []
        
        for i, results in enumerate(batch_results):
            try:
                report_file = self.create_analysis_report(
                    results, 
                    format_type=format_type,
                    patient_id=results.get('patient_id', f'batch_{i}')
                )
                report_files.append(report_file)
                
            except Exception as e:
                logger.error(f"Failed to generate report for batch item {i}: {e}")
                continue
        
        return report_files

# Global report manager
report_manager = ReportManager()

def get_report_manager() -> ReportManager:
    """Get the global report manager"""
    return report_manager

def create_dna_report(analysis_results: Dict[str, Any], 
                     format_type: str = "html",
                     patient_id: Optional[str] = None) -> str:
    """Quick function to create DNA analysis report"""
    return report_manager.create_analysis_report(
        analysis_results, 
        format_type=format_type, 
        patient_id=patient_id
    )