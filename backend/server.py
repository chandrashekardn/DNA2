from fastapi import FastAPI, APIRouter, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, validator
from motor.motor_asyncio import AsyncIOMotorClient
from beanie import Document, init_beanie
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any, Union
from enum import Enum
import os
import logging
import uuid
import asyncio
import numpy as np
from contextlib import asynccontextmanager
import torch
from collections import Counter
import warnings
import tempfile
import shutil

# Import our custom modules
from app.data_preprocessing import preprocessor
from app.tokenization import get_adaptive_tokenizer, get_dnabert_tokenizer
from app.model import load_caduceus_model, get_model_manager, DNAModelManager
from app.explainability import get_explainability_manager, initialize_explainer
from utils.gan import initialize_gan, train_gan_on_sequences, get_gan_model
from utils.report import get_report_manager, create_dna_report

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Load environment variables
ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model components
model_manager = None
explainer_manager = None
gan_model = None

class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class SequenceAnalysis(Document):
    sequence_id: str = Field(..., description="Unique identifier for the sequence")
    patient_id: Optional[str] = Field(None, description="Patient identifier if applicable")
    sequence_data: str = Field(..., description="Original DNA sequence")
    sequence_length: int = Field(..., description="Length of the sequence")
    sequence_type: str = Field(default="genomic", description="Type of sequence")
    gc_content: float = Field(..., description="GC content percentage")
    complexity_score: float = Field(..., description="Sequence complexity metric")
    preprocessing_method: str = Field(default="standard", description="Preprocessing method used")
    tokenization_method: str = Field(default="adaptive", description="Tokenization method used")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    class Settings:
        name = "sequence_analyses"

class DiseasePredictionResult(Document):
    prediction_id: str = Field(..., description="Unique identifier for the prediction")
    sequence_id: str = Field(..., description="Reference to sequence analysis")
    patient_id: Optional[str] = Field(None, description="Patient identifier")
    disease_name: str = Field(..., description="Name of the predicted disease")
    probability: float = Field(..., ge=0.0, le=1.0, description="Prediction probability")
    confidence_interval_lower: float = Field(..., description="Lower bound of confidence interval")
    confidence_interval_upper: float = Field(..., description="Upper bound of confidence interval")
    risk_category: RiskLevel = Field(..., description="Risk categorization")
    model_version: str = Field(..., description="Version of the model used")
    model_type: str = Field(default="caduceus", description="Type of model used")
    variant_effects: List[Dict[str, Any]] = Field(default_factory=list)
    explainability_data: Dict[str, Any] = Field(default_factory=dict)
    processing_time: float = Field(..., description="Time taken for prediction in seconds")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    class Settings:
        name = "disease_predictions"

class SyntheticSequence(Document):
    sequence_id: str = Field(..., description="Unique identifier for synthetic sequence")
    sequence_data: str = Field(..., description="Generated DNA sequence")
    sequence_length: int = Field(..., description="Length of the sequence")
    generation_method: str = Field(default="GAN", description="Method used for generation")
    generation_parameters: Dict[str, Any] = Field(default_factory=dict)
    quality_score: float = Field(..., description="Quality score of generated sequence")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    class Settings:
        name = "synthetic_sequences"

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize database
    mongo_url = os.environ['MONGO_URL']
    client = AsyncIOMotorClient(mongo_url)
    database = client[os.environ.get('DB_NAME', 'dna_analysis')]
    
    await init_beanie(
        database=database,
        document_models=[SequenceAnalysis, DiseasePredictionResult, SyntheticSequence]
    )
    
    # Load model components
    global model_manager, explainer_manager, gan_model
    
    logger.info("Loading Caduceus model components...")
    
    try:
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        
        # Load Caduceus model
        model_manager = load_caduceus_model(device=device)
        
        # Initialize tokenizer
        tokenizer = get_adaptive_tokenizer()
        
        # Initialize GAN
        gan_model = initialize_gan(device=device)
        
        # Initialize explainability manager
        explainer_manager = get_explainability_manager()
        explainer_manager.model_manager = model_manager
        
        logger.info("All model components loaded successfully")
        
    except Exception as e:
        logger.error(f"Error loading model components: {e}")
        # Continue without models for basic functionality
    
    yield
    
    # Cleanup
    client.close()

# Create FastAPI app
app = FastAPI(
    title="Caduceus DNA Disease Prediction API",
    description="Advanced DNA sequence analysis with Caduceus transformer, GAN synthesis, and SHAP explainability",
    version="2.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create API router
api_router = APIRouter(prefix="/api")

# Input/Output models
class DNASequenceInput(BaseModel):
    sequence: str = Field(..., description="DNA sequence using ATCG nucleotides")
    patient_id: Optional[str] = Field(None, description="Patient identifier")
    sequence_type: str = Field("genomic", description="Type of sequence: genomic, coding, regulatory")
    max_length: int = Field(4096, description="Maximum sequence length to process")
    use_preprocessing: bool = Field(True, description="Apply preprocessing steps")
    use_explainability: bool = Field(True, description="Generate explanations")
    
    @validator('sequence')
    def validate_dna_sequence(cls, v):
        valid_chars = set('ATCGN')
        if not all(c.upper() in valid_chars for c in v):
            raise ValueError('Sequence contains invalid nucleotides. Only A, T, C, G, N allowed.')
        if len(v) < 50:
            raise ValueError('Sequence too short. Minimum 50 nucleotides required.')
        if len(v) > 131072:
            raise ValueError('Sequence too long. Maximum 131k nucleotides supported.')
        return v.upper()

class GANGenerationRequest(BaseModel):
    num_sequences: int = Field(10, description="Number of sequences to generate", ge=1, le=1000)
    sequence_length: int = Field(1024, description="Length of generated sequences")
    use_training_sequences: bool = Field(False, description="Use provided training sequences")
    training_sequences: List[str] = Field(default_factory=list, description="Training sequences for GAN")

class ExplainabilityRequest(BaseModel):
    sequence: str = Field(..., description="DNA sequence to explain")
    disease_name: Optional[str] = Field(None, description="Focus on specific disease")
    background_sequences: List[str] = Field(default_factory=list, description="Background sequences for SHAP")

class ReportGenerationRequest(BaseModel):
    patient_id: Optional[str] = Field(None, description="Patient identifier")
    sequence: str = Field(..., description="DNA sequence")
    format_type: str = Field("html", description="Report format: html or pdf")
    include_explanations: bool = Field(True, description="Include explainability analysis")

class DiseasePrediction(BaseModel):
    disease_name: str
    probability: float
    confidence_interval: List[float]
    risk_category: str
    variant_effects: List[Dict[str, Any]]

class PredictionResponse(BaseModel):
    predictions: List[DiseasePrediction]
    sequence_analysis: Dict[str, Any]
    explainability: Optional[Dict[str, Any]]
    processing_time: float
    model_version: str
    model_type: str

def calculate_gc_content(sequence: str) -> float:
    """Calculate GC content of the DNA sequence."""
    gc_count = sequence.count('G') + sequence.count('C')
    return gc_count / len(sequence) if len(sequence) > 0 else 0.0

def calculate_sequence_complexity(sequence: str) -> float:
    """Calculate sequence complexity based on nucleotide distribution."""
    counts = Counter(sequence)
    total = len(sequence)
    if total == 0:
        return 0.0
    
    # Calculate Shannon entropy
    entropy = -sum((count/total) * np.log2(count/total) for count in counts.values() if count > 0)
    return entropy / 2.0  # Normalize to 0-1 range

async def store_sequence_analysis(sequence_input: DNASequenceInput, 
                                complexity_score: float) -> SequenceAnalysis:
    """Store sequence analysis in database"""
    
    sequence_analysis = SequenceAnalysis(
        sequence_id=str(uuid.uuid4()),
        patient_id=sequence_input.patient_id,
        sequence_data=sequence_input.sequence,
        sequence_length=len(sequence_input.sequence),
        sequence_type=sequence_input.sequence_type,
        gc_content=calculate_gc_content(sequence_input.sequence),
        complexity_score=complexity_score,
        preprocessing_method="adaptive" if sequence_input.use_preprocessing else "none",
        tokenization_method="adaptive_kmer"
    )
    
    await sequence_analysis.insert()
    return sequence_analysis

async def store_prediction_results(sequence_analysis: SequenceAnalysis,
                                 predictions: List[Dict[str, Any]],
                                 explainability_data: Dict[str, Any],
                                 processing_time: float,
                                 model_type: str):
    """Store prediction results in database"""
    
    for pred in predictions:
        prediction_result = DiseasePredictionResult(
            prediction_id=str(uuid.uuid4()),
            sequence_id=sequence_analysis.sequence_id,
            patient_id=sequence_analysis.patient_id,
            disease_name=pred['disease_name'],
            probability=pred['probability'],
            confidence_interval_lower=pred['confidence_interval'][0],
            confidence_interval_upper=pred['confidence_interval'][1],
            risk_category=RiskLevel(pred['risk_category'].lower()),
            model_version="caduceus-2.0",
            model_type=model_type,
            variant_effects=pred.get('variant_effects', []),
            explainability_data=explainability_data,
            processing_time=processing_time
        )
        
        await prediction_result.insert()

@api_router.post("/predict", response_model=PredictionResponse)
async def predict_disease_risk(
    input_data: DNASequenceInput,
    background_tasks: BackgroundTasks
):
    """Advanced disease risk prediction with Caduceus model"""
    
    start_time = asyncio.get_event_loop().time()
    
    try:
        if model_manager is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        # Preprocessing
        sequence = input_data.sequence
        if input_data.use_preprocessing:
            is_valid, errors = preprocessor.validate_sequence(sequence)
            if not is_valid:
                raise HTTPException(status_code=400, detail=f"Sequence validation failed: {errors}")
            
            sequence = preprocessor.clean_sequence(sequence)
        
        # Model prediction
        prediction_result = model_manager.predict(
            [sequence],
            return_embeddings=input_data.use_explainability
        )
        
        # Format predictions
        predictions = []
        disease_probs = prediction_result['predictions'][0]
        
        for disease_name, probability in disease_probs.items():
            risk_category = "High" if probability >= 0.7 else "Medium" if probability >= 0.3 else "Low"
            
            predictions.append({
                'disease_name': disease_name,
                'probability': probability,
                'confidence_interval': [max(0, probability - 0.1), min(1, probability + 0.1)],
                'risk_category': risk_category,
                'variant_effects': []
            })
        
        # Calculate processing time
        processing_time = asyncio.get_event_loop().time() - start_time
        
        # Generate explainability if requested
        explainability_data = None
        if input_data.use_explainability and explainer_manager:
            try:
                # Initialize explainer with some background sequences if not already done
                if not explainer_manager.explainer:
                    # Use a simple background for demo - in production, use proper background data
                    background_sequences = [sequence[:500], sequence[100:600], sequence[200:700]]
                    explainer_manager.initialize_explainer(background_sequences)
                
                # Generate explanation for top predicted disease
                top_disease = max(disease_probs.items(), key=lambda x: x[1])
                explanation = explainer_manager.explain_prediction(sequence, top_disease[0])
                
                explainability_data = {
                    'important_regions': explanation.get('important_regions', []),
                    'summary_statistics': explanation.get('summary_stats', {}),
                    'motif_analysis': explanation.get('motif_analysis', {}),
                    'focus_disease': top_disease[0]
                }
                
            except Exception as e:
                logger.warning(f"Explainability generation failed: {e}")
                explainability_data = {'error': str(e)}
        
        # Store results in database
        complexity_score = calculate_sequence_complexity(sequence)
        sequence_analysis = await store_sequence_analysis(input_data, complexity_score)
        
        background_tasks.add_task(
            store_prediction_results,
            sequence_analysis,
            predictions,
            explainability_data or {},
            processing_time,
            model_manager.model_type
        )
        
        # Prepare response
        response = PredictionResponse(
            predictions=[DiseasePrediction(**pred) for pred in predictions],
            sequence_analysis={
                'sequence_id': sequence_analysis.sequence_id,
                'length': len(sequence),
                'gc_content': calculate_gc_content(sequence),
                'complexity_score': complexity_score,
                'preprocessing_applied': input_data.use_preprocessing
            },
            explainability=explainability_data,
            processing_time=processing_time,
            model_version="caduceus-2.0",
            model_type=model_manager.model_type
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@api_router.post("/generate-synthetic")
async def generate_synthetic_sequences(request: GANGenerationRequest):
    """Generate synthetic DNA sequences using GAN"""
    
    try:
        if gan_model is None:
            raise HTTPException(status_code=503, detail="GAN model not loaded")
        
        # Train GAN if training sequences provided
        if request.use_training_sequences and request.training_sequences:
            logger.info("Training GAN on provided sequences...")
            
            # Validate training sequences
            valid_sequences = []
            for seq in request.training_sequences:
                is_valid, _ = preprocessor.validate_sequence(seq)
                if is_valid:
                    cleaned_seq = preprocessor.clean_sequence(seq)
                    valid_sequences.append(cleaned_seq)
            
            if len(valid_sequences) < 10:
                raise HTTPException(
                    status_code=400, 
                    detail="Need at least 10 valid training sequences"
                )
            
            # Train GAN
            train_gan_on_sequences(
                valid_sequences,
                epochs=50,
                batch_size=16,
                save_interval=25
            )
        
        # Generate synthetic sequences
        logger.info(f"Generating {request.num_sequences} synthetic sequences...")
        synthetic_sequences = gan_model.generate_sequences(request.num_sequences)
        
        # Store synthetic sequences
        stored_sequences = []
        for seq in synthetic_sequences:
            # Calculate quality metrics
            gc_content = calculate_gc_content(seq)
            complexity = calculate_sequence_complexity(seq)
            quality_score = min(1.0, (complexity + (0.5 - abs(gc_content - 0.5))) / 1.5)
            
            synthetic_seq = SyntheticSequence(
                sequence_id=str(uuid.uuid4()),
                sequence_data=seq,
                sequence_length=len(seq),
                generation_method="GAN",
                generation_parameters={
                    'requested_length': request.sequence_length,
                    'trained_on_custom_data': request.use_training_sequences,
                    'training_sequences_count': len(request.training_sequences)
                },
                quality_score=quality_score
            )
            
            await synthetic_seq.insert()
            stored_sequences.append({
                'sequence_id': synthetic_seq.sequence_id,
                'sequence': seq,
                'length': len(seq),
                'quality_score': quality_score,
                'gc_content': gc_content,
                'complexity': complexity
            })
        
        return {
            'generated_sequences': stored_sequences,
            'generation_summary': {
                'requested_count': request.num_sequences,
                'generated_count': len(stored_sequences),
                'average_quality': np.mean([s['quality_score'] for s in stored_sequences]),
                'average_length': np.mean([s['length'] for s in stored_sequences]),
                'average_gc_content': np.mean([s['gc_content'] for s in stored_sequences])
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Synthetic generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@api_router.post("/explain")
async def explain_sequence(request: ExplainabilityRequest):
    """Generate SHAP explanations for DNA sequence"""
    
    try:
        if explainer_manager is None or model_manager is None:
            raise HTTPException(status_code=503, detail="Explainer or model not loaded")
        
        # Initialize explainer if needed
        if not explainer_manager.explainer:
            background_sequences = request.background_sequences or [request.sequence[:500]]
            explainer_manager.initialize_explainer(background_sequences)
        
        # Generate explanation
        explanation = explainer_manager.explain_prediction(
            request.sequence, 
            request.disease_name
        )
        
        return {
            'sequence_length': len(request.sequence),
            'disease_focus': request.disease_name,
            'explanation': explanation,
            'interpretation': {
                'summary': f"Found {len(explanation.get('important_regions', []))} important regions",
                'top_region': explanation.get('important_regions', [{}])[0] if explanation.get('important_regions') else None,
                'dominant_effect': 'positive' if explanation.get('summary_stats', {}).get('total_positive_attribution', 0) > 0 else 'negative'
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Explanation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")

@api_router.post("/generate-report")
async def generate_analysis_report(request: ReportGenerationRequest):
    """Generate comprehensive analysis report"""
    
    try:
        # First get predictions
        sequence_input = DNASequenceInput(
            sequence=request.sequence,
            patient_id=request.patient_id,
            use_explainability=request.include_explanations
        )
        
        prediction_result = await predict_disease_risk(
            sequence_input,
            BackgroundTasks()
        )
        
        # Prepare analysis data for report
        analysis_data = {
            'patient_id': request.patient_id or 'Unknown',
            'sequence_info': {
                'length': prediction_result.sequence_analysis['length'],
                'gc_content': prediction_result.sequence_analysis['gc_content'],
                'complexity': prediction_result.sequence_analysis['complexity_score']
            },
            'predictions': {
                pred.disease_name: pred.probability 
                for pred in prediction_result.predictions
            },
            'explanations': {
                prediction_result.explainability['focus_disease']: prediction_result.explainability
            } if prediction_result.explainability else {}
        }
        
        # Generate report
        report_manager = get_report_manager()
        report_file = report_manager.create_analysis_report(
            analysis_data,
            format_type=request.format_type,
            patient_id=request.patient_id
        )
        
        return {
            'report_file': report_file,
            'format': request.format_type,
            'patient_id': request.patient_id,
            'generation_time': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Report generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")

@api_router.get("/download-report/{report_filename}")
async def download_report(report_filename: str):
    """Download generated report"""
    
    report_path = Path("/tmp/reports") / report_filename
    
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report file not found")
    
    return FileResponse(
        path=str(report_path),
        filename=report_filename,
        media_type="application/octet-stream"
    )

@api_router.get("/history/{patient_id}")
async def get_patient_history(patient_id: str):
    """Get prediction history for a patient"""
    
    try:
        predictions = await DiseasePredictionResult.find(
            DiseasePredictionResult.patient_id == patient_id
        ).sort(-DiseasePredictionResult.created_at).limit(50).to_list()
        
        return {"history": [pred.dict() for pred in predictions]}
        
    except Exception as e:
        logger.error(f"Error fetching history: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch patient history")

@api_router.get("/model-info")
async def get_model_info():
    """Get information about loaded models"""
    
    info = {
        'model_loaded': model_manager is not None,
        'explainer_loaded': explainer_manager is not None and explainer_manager.explainer is not None,
        'gan_loaded': gan_model is not None,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    if model_manager:
        info.update(model_manager.get_model_info())
    
    return info

@api_router.get("/")
async def root():
    return {
        "message": "Caduceus DNA Disease Prediction API v2.0",
        "status": "active",
        "features": [
            "Caduceus transformer model",
            "Adaptive k-mer tokenization",
            "GAN synthetic sequence generation", 
            "SHAP explainability",
            "Comprehensive reporting"
        ]
    }

# Include the router in the main app
app.include_router(api_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)