# System Architecture

## Overview

The Toxic Comment Classifier is built as a modular, scalable system following modern software engineering and MLOps principles.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                           Client Layer                               │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────────┐   │
│  │  Web Browser   │  │  Mobile App    │  │  External Systems  │   │
│  │  (Streamlit)   │  │  (Future)      │  │  (API Clients)     │   │
│  └────────┬───────┘  └────────┬───────┘  └─────────┬──────────┘   │
└───────────┼──────────────────┼─────────────────────┼──────────────┘
            │                  │                     │
            └──────────────────┼─────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                        API Gateway Layer                             │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │                    FastAPI Application                      │    │
│  │  • Authentication & Authorization                           │    │
│  │  • Rate Limiting                                           │    │
│  │  • Request Validation                                       │    │
│  │  • Response Formatting                                      │    │
│  └────────────────────────┬───────────────────────────────────┘    │
└───────────────────────────┼────────────────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────────────────┐
│                      Business Logic Layer                           │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────────┐   │
│  │ Preprocessing│  │  Model       │  │  Explainability       │   │
│  │  Pipeline    │  │  Inference   │  │  Engine               │   │
│  └──────┬──────┘  └──────┬───────┘  └───────────┬───────────┘   │
│         │                │                       │                │
│    ┌────▼────────────────▼──────────────────────▼─────┐          │
│    │          Model Management Service                 │          │
│    │  • Model Loading & Caching                        │          │
│    │  • Version Control                                │          │
│    │  • A/B Testing Logic                              │          │
│    └───────────────────────────────────────────────────┘          │
└────────────────────────────────────────────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────────────────┐
│                        Model Layer                                  │
│  ┌────────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │  Transformer   │  │   Baseline   │  │     Ensemble         │  │
│  │  (DistilBERT)  │  │   (TF-IDF)   │  │     Model            │  │
│  │  • Attention   │  │   • Fast     │  │  • Voting/Stacking  │  │
│  │  • 66M params  │  │   • 3ms      │  │  • Best of Both     │  │
│  └────────────────┘  └──────────────┘  └──────────────────────┘  │
└────────────────────────────────────────────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────────────────┐
│                     Supporting Services                             │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────────┐   │
│  │   MLflow    │  │  Monitoring  │  │   Bias Analysis        │   │
│  │  Tracking   │  │  & Logging   │  │   Service              │   │
│  └─────────────┘  └──────────────┘  └────────────────────────┘   │
└────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Preprocessing Pipeline (`src/preprocessing/`)

**Purpose**: Clean and prepare text data for model input

**Components**:
- `TextCleaner`: Handles text normalization, cleaning, lemmatization
- `DataLoader`: Manages data loading, splitting, and batch preparation

**Key Features**:
- Multiple cleaning modes (minimal, standard, aggressive)
- Contraction expansion
- URL/email removal
- Stopword filtering
- POS-aware lemmatization

**Flow**:
```
Raw Text → URL Removal → Contraction Expansion → Tokenization 
         → Lemmatization → Cleaned Text
```

### 2. Model Layer (`src/models/`)

#### TransformerClassifier
- **Architecture**: DistilBERT + Linear Classification Head
- **Input**: Tokenized text (max 256 tokens)
- **Output**: 6-dimensional probability vector
- **Training**: AdamW optimizer, linear LR schedule with warmup
- **Inference Time**: ~45ms per sample

#### BaselineClassifier
- **Architecture**: TF-IDF Vectorization + Multi-Output Logistic Regression
- **Features**: 50k TF-IDF features, 1-2 grams
- **Output**: 6-dimensional probability vector
- **Inference Time**: ~3ms per sample

#### EnsembleClassifier
- **Strategy**: Weighted voting or stacking
- **Weights**: Configurable (default: 30% baseline, 70% transformer)
- **Benefits**: Combines speed and accuracy

### 3. API Layer (`api/`)

**Technology**: FastAPI (async ASGI framework)

**Endpoints**:
```
GET  /                 - Root information
GET  /health          - Health check
GET  /labels          - Label descriptions
GET  /models          - List loaded models
POST /models/load     - Load model
DELETE /models/{name} - Unload model
POST /predict         - Single prediction
POST /predict/batch   - Batch prediction
```

**Features**:
- Automatic OpenAPI documentation (Swagger UI)
- Request validation with Pydantic
- CORS middleware
- Error handling and logging
- Model caching for performance

### 4. Web Application (`web_app/`)

**Technology**: Streamlit

**Features**:
- Single comment analysis with real-time results
- Batch processing (up to 50 comments)
- Interactive visualizations (gauge charts, bar charts)
- Explanation display
- Example comments
- Downloadable results (CSV)

### 5. Explainability (`src/explainability/`)

**Method**: LIME (Local Interpretable Model-agnostic Explanations)

**Process**:
1. Generate perturbed samples around input
2. Train simple model on local region
3. Extract feature importances
4. Visualize top contributing words

**Output**: Per-label explanation showing which words increase/decrease toxicity

### 6. Evaluation (`src/evaluation/`)

**Metrics Module**:
- Multi-label metrics (Hamming loss, subset accuracy)
- Per-label metrics (P, R, F1, AUC)
- Confusion matrices
- Model comparison

**Bias Analysis Module**:
- False positive/negative rate analysis
- Demographic parity calculation
- Identity term bias detection
- Fairness report generation

### 7. Experiment Tracking

**Technology**: MLflow

**Tracked Items**:
- Hyperparameters
- Training metrics
- Model artifacts
- Evaluation results
- System metrics (memory, CPU)

**Benefits**:
- Model versioning
- Reproducibility
- Experiment comparison
- Model registry

## Data Flow

### Training Pipeline

```
1. Data Loading
   └─> CSV → DataLoader → Train/Val/Test Split

2. Preprocessing
   └─> Text Cleaning → Tokenization → Feature Extraction

3. Model Training
   └─> Baseline Training (parallel)
       Transformer Training (parallel)
       └─> Model Saving

4. Evaluation
   └─> Metrics Calculation → Visualization → MLflow Logging

5. Ensemble Creation
   └─> Load Models → Configure Weights → Save Ensemble
```

### Inference Pipeline

```
1. Request Reception
   └─> API Endpoint → Request Validation

2. Preprocessing
   └─> Text Cleaning → Model-Specific Preparation

3. Model Inference
   └─> Load Model (cached) → Predict Probabilities

4. Post-processing
   └─> Threshold Application → Label Assignment

5. (Optional) Explanation
   └─> LIME Analysis → Feature Importance

6. Response Formation
   └─> JSON Serialization → Client Response
```

## Deployment Architecture

### Docker Deployment

```
┌─────────────────────────────────────────────┐
│          Docker Host                        │
│                                             │
│  ┌─────────────────────────────────────┐   │
│  │  API Container                      │   │
│  │  Port: 8000                         │   │
│  │  └─> Uvicorn + FastAPI              │   │
│  └─────────────┬───────────────────────┘   │
│                │                            │
│  ┌─────────────▼───────────────────────┐   │
│  │  Web App Container                  │   │
│  │  Port: 8501                         │   │
│  │  └─> Streamlit                      │   │
│  └─────────────┬───────────────────────┘   │
│                │                            │
│  ┌─────────────▼───────────────────────┐   │
│  │  MLflow Container                   │   │
│  │  Port: 5000                         │   │
│  │  └─> MLflow Tracking Server         │   │
│  └─────────────────────────────────────┘   │
│                                             │
│  Shared Volumes:                            │
│  • /models_saved                            │
│  • /data                                    │
│  • /mlruns                                  │
└─────────────────────────────────────────────┘
```

### Kubernetes Deployment (Future)

```yaml
Services:
  - API Service (LoadBalancer)
  - Web App Service (LoadBalancer)
  - MLflow Service (ClusterIP)

Deployments:
  - API (3 replicas)
  - Web App (2 replicas)
  - MLflow (1 replica)

Persistent Volumes:
  - Models PV (ReadOnlyMany)
  - MLruns PV (ReadWriteOnce)
```

## Security Architecture

### Authentication & Authorization
- API key validation (future)
- Rate limiting per client
- Input sanitization

### Data Security
- No PII storage
- Encrypted communication (HTTPS)
- Model access control

### Monitoring
- Request logging
- Error tracking
- Performance metrics
- Anomaly detection

## Scalability Considerations

### Horizontal Scaling
- Stateless API design
- Load balancer ready
- Model caching strategy

### Vertical Scaling
- GPU support for transformers
- Batch processing optimization
- Async inference

### Performance Optimization
- Model quantization (future)
- ONNX conversion (future)
- TensorRT optimization (future)

## Technology Stack

| Component | Technology | Justification |
|-----------|------------|---------------|
| ML Framework | PyTorch | Flexibility, transformer support |
| NLP Library | HuggingFace | Pre-trained models, easy fine-tuning |
| API Framework | FastAPI | Async, automatic docs, type safety |
| Web UI | Streamlit | Rapid prototyping, interactive |
| Experiment Tracking | MLflow | Industry standard, model registry |
| Containerization | Docker | Reproducibility, easy deployment |
| Testing | Pytest | Comprehensive, plugin ecosystem |
| CI/CD | GitHub Actions | Free, integrated with GitHub |
| Monitoring | Prometheus (future) | Time-series metrics |
| Logging | Python logging | Built-in, structured logs |

## Design Patterns

### Model Registry Pattern
- Centralized model storage
- Version control
- Lazy loading with caching

### Pipeline Pattern
- Sequential processing steps
- Easy to extend and modify
- Clear separation of concerns

### Strategy Pattern
- Pluggable preprocessing strategies
- Swappable models
- Flexible ensemble methods

### Factory Pattern
- Model creation
- Pipeline construction
- Configuration loading

## Future Enhancements

1. **Model Improvements**
   - Fine-tune larger models (BERT-large, RoBERTa)
   - Multi-lingual support
   - Context-aware classification

2. **Infrastructure**
   - Kubernetes deployment
   - Auto-scaling
   - Blue-green deployments

3. **Features**
   - Real-time streaming API
   - Browser extension
   - Slack/Discord bot integration

4. **Monitoring**
   - Drift detection
   - Performance dashboards
   - Alerting system

5. **Privacy**
   - Federated learning
   - Differential privacy
   - On-device inference
