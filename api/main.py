"""
FastAPI REST API for Toxic Comment Classification.
Provides endpoints for real-time toxicity detection and model management.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from typing import List, Dict, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from src.models import BaselineClassifier, EnsembleClassifier
from src.explainability import explain_prediction

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Toxic Comment Classifier API",
    description="REST API for multi-label toxic comment detection using NLP models",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model storage
MODELS = {}
MODEL_METADATA = {}

# Label names
LABEL_NAMES = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
ALLOWED_MODELS = ("baseline", "transformer", "ensemble")


# ========== Pydantic Models ==========

class CommentRequest(BaseModel):
    """Request model for single comment classification."""
    text: str = Field(..., description="Comment text to classify", min_length=1)
    explain: bool = Field(False, description="Include explanation of prediction")
    model_name: str = Field("transformer", description="Model to use: baseline, transformer, or ensemble")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Classification probability threshold")
    
    class Config:
        schema_extra = {
            "example": {
                "text": "You are a wonderful person!",
                "explain": False,
                "model_name": "transformer",
                "threshold": 0.5,
            }
        }


class BatchCommentRequest(BaseModel):
    """Request model for batch classification."""
    texts: List[str] = Field(..., description="List of comments to classify", min_items=1)
    model_name: str = Field("transformer", description="Model to use")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Classification probability threshold")
    
    class Config:
        schema_extra = {
            "example": {
                "texts": ["Great work!", "This is terrible"],
                "model_name": "transformer",
                "threshold": 0.5,
            }
        }


class PredictionResponse(BaseModel):
    """Response model for single prediction."""
    text: str
    predictions: Dict[str, float]
    labels: Dict[str, int]
    is_toxic: bool
    max_toxicity_score: float
    max_toxicity_type: str
    model_used: str
    timestamp: str
    explanation: Optional[Dict] = None


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse]
    total_processed: int
    model_used: str
    timestamp: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: List[str]
    version: str
    timestamp: str


# ========== Helper Functions ==========

def load_model(model_name: str, model_path: str):
    """Load a model into memory."""
    try:
        logger.info(f"Loading {model_name} model from {model_path}...")
        
        if model_name == "baseline":
            model = BaselineClassifier.load_model(model_path)
        elif model_name == "transformer":
            from src.models import TransformerClassifier
            model = TransformerClassifier.load_model(model_path)
        elif model_name == "ensemble":
            # For ensemble, we need to load component models first
            baseline = MODELS.get("baseline")
            transformer = MODELS.get("transformer")
            
            if baseline is None or transformer is None:
                raise ValueError("Ensemble requires baseline and transformer models to be loaded first")
            
            from src.models.ensemble_model import create_ensemble
            model = create_ensemble(baseline, transformer)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        MODELS[model_name] = model
        MODEL_METADATA[model_name] = {
            "loaded_at": datetime.now().isoformat(),
            "path": model_path,
        }
        
        logger.info(f"✓ {model_name} model loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error loading {model_name} model: {e}")
        return False


def get_model(model_name: str):
    """Get a loaded model."""
    if model_name not in MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not loaded. Available models: {list(MODELS.keys())}"
        )
    return MODELS[model_name]


def process_prediction(
    text: str,
    model,
    model_name: str,
    threshold: float = 0.5,
    explain: bool = False,
) -> Dict:
    """Process a single prediction."""
    # Get prediction
    proba = model.predict_proba([text])[0]
    
    # Create response
    predictions = {label: float(proba[i]) for i, label in enumerate(LABEL_NAMES)}
    labels = {label: int(proba[i] >= threshold) for i, label in enumerate(LABEL_NAMES)}
    
    # Find max toxicity
    max_idx = int(proba.argmax())
    max_score = float(proba[max_idx])
    max_label = LABEL_NAMES[max_idx]
    
    is_toxic = any(labels.values())
    
    result = {
        "text": text[:200] + "..." if len(text) > 200 else text,
        "predictions": predictions,
        "labels": labels,
        "is_toxic": is_toxic,
        "max_toxicity_score": max_score,
        "max_toxicity_type": max_label,
        "model_used": model_name,
        "timestamp": datetime.now().isoformat(),
    }
    
    # Add explanation if requested
    if explain:
        try:
            explanation = explain_prediction(
                model=model,
                text=text,
                label_names=LABEL_NAMES,
                method="lime",
                num_features=5,
            )
            result["explanation"] = explanation
        except Exception as e:
            logger.error(f"Error generating explanation: {e}")
            result["explanation"] = {"error": str(e)}
    
    return result


# ========== API Endpoints ==========

@app.on_event("startup")
async def startup_event():
    """Load default available model on startup."""
    logger.info("Starting Toxic Comment Classifier API...")
    
    transformer_path = Path("models_saved/transformer")
    baseline_path = Path("models_saved/baseline")
    if transformer_path.exists():
        load_model("transformer", str(transformer_path))
    elif baseline_path.exists():
        load_model("baseline", str(baseline_path))
    else:
        logger.warning("No pre-trained model found. Models must be loaded via /models/load/{model_name}")


@app.get("/", response_model=Dict)
async def root():
    """Root endpoint."""
    return {
        "message": "Toxic Comment Classifier API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": list(MODELS.keys()),
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_comment(request: CommentRequest):
    """
    Classify a single comment for toxicity.
    
    Returns prediction probabilities and binary labels for all toxicity types.
    """
    try:
        model = get_model(request.model_name)
        
        result = process_prediction(
            text=request.text,
            model=model,
            model_name=request.model_name,
            threshold=request.threshold,
            explain=request.explain,
        )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchCommentRequest):
    """
    Classify multiple comments in a single request.
    
    Limited to 100 comments per request for performance.
    """
    try:
        if len(request.texts) > 100:
            raise HTTPException(
                status_code=400,
                detail="Maximum 100 comments per batch request"
            )
        
        model = get_model(request.model_name)
        
        predictions = []
        for text in request.texts:
            result = process_prediction(
                text=text,
                model=model,
                model_name=request.model_name,
                threshold=request.threshold,
                explain=False,
            )
            predictions.append(result)
        
        return {
            "predictions": predictions,
            "total_processed": len(predictions),
            "model_used": request.model_name,
            "timestamp": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models", response_model=Dict)
async def list_models():
    """List all loaded models and their metadata."""
    return {
        "loaded_models": list(MODELS.keys()),
        "metadata": MODEL_METADATA,
        "available_models": ["baseline", "transformer", "ensemble"],
    }


@app.post("/models/load/{model_name}")
async def load_model_endpoint(
    model_name: str,
    model_path: Optional[str] = None,
    background_tasks: BackgroundTasks = None,
):
    """
    Load a model into memory.
    
    Args:
        model_name: Name of model (baseline, transformer, ensemble)
        model_path: Custom path to model (optional)
    """
    if model_name not in ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model_name}'. Allowed models: {list(ALLOWED_MODELS)}"
        )

    if model_path is None:
        model_path = f"models_saved/{model_name}"
    
    if not Path(model_path).exists():
        raise HTTPException(
            status_code=404,
            detail=f"Model not found at path: {model_path}"
        )
    
    success = load_model(model_name, model_path)
    
    if success:
        return {
            "message": f"Model '{model_name}' loaded successfully",
            "model_name": model_name,
            "path": model_path,
        }
    else:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load model '{model_name}'"
        )


@app.delete("/models/{model_name}")
async def unload_model(model_name: str):
    """Unload a model from memory."""
    if model_name not in MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not loaded"
        )
    
    del MODELS[model_name]
    del MODEL_METADATA[model_name]
    
    return {
        "message": f"Model '{model_name}' unloaded successfully",
        "remaining_models": list(MODELS.keys()),
    }


@app.get("/labels", response_model=Dict)
async def get_labels():
    """Get information about toxicity labels."""
    return {
        "labels": LABEL_NAMES,
        "descriptions": {
            "toxic": "General toxicity",
            "severe_toxic": "Severe or extreme toxicity",
            "obscene": "Obscene or vulgar language",
            "threat": "Threats of violence",
            "insult": "Insulting language",
            "identity_hate": "Hate speech based on identity",
        },
    }


# ========== Main ==========

def start_server():
    """Start the API server."""
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    start_server()
