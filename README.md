# Toxic Comment Classifier

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Multi-label text classification system for detecting toxic comments using transformer and traditional ML models.

## Project Overview

Multi-label classifier for the [Kaggle Toxic Comment Classification dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (159,571 comments, 6 toxicity labels). Implements and compares three approaches: DistilBERT fine-tuning, TF-IDF + Logistic Regression, and weighted ensemble.

## Implementation

**Models:**
- DistilBERT (distilbert-base-uncased, 66M parameters) fine-tuned for 3 epochs
- TF-IDF vectorization (50k features, 1-2 grams) + Multi-output Logistic Regression
- Weighted ensemble (30% baseline, 70% transformer)

**Features:**
- LIME-based prediction explanations
- Bias analysis measuring FPR/FNR and identity-term labeling disparities
- FastAPI REST API
- Streamlit web interface
- MLflow experiment tracking
- Unit test suite covering preprocessing, models, evaluation, and API handlers

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Interface                          │
│  ┌──────────────────┐              ┌─────────────────────────┐ │
│  │  Web Application │              │     REST API            │ │
│  │   (Streamlit)    │              │    (FastAPI)            │ │
│  └────────┬─────────┘              └───────────┬─────────────┘ │
└───────────┼────────────────────────────────────┼───────────────┘
            │                                    │
            └────────────────┬───────────────────┘
                             │
                    ┌────────▼─────────┐
                    │  Model Ensemble  │
                    │  ┌────────────┐  │
                    │  │ DistilBERT │  │
                    │  └────────────┘  │
                    │  ┌────────────┐  │
                    │  │  TF-IDF +  │  │
                    │  │  Logistic  │  │
                    │  │ Regression │  │
                    │  └────────────┘  │
                    └──────────────────┘
                             │
            ┌────────────────┼────────────────┐
            │                │                │
     ┌──────▼──────┐  ┌─────▼──────┐  ┌─────▼──────┐
     │Explainability│  │ Evaluation │  │    Bias    │
     │    (LIME)    │  │  Metrics   │  │  Analysis  │
     └──────────────┘  └────────────┘  └────────────┘
```

## 📦 Installation

### Prerequisites

- Python 3.9 or higher
- pip or conda
- (Optional) Docker for containerized deployment
- (Optional) CUDA-capable GPU for faster training

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/Sora1o1/Toxic-Comment-Classifier.git
cd Toxic-Comment-Classifier
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
pip install -e .
```

4. **Download NLTK data**
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

5. **Prepare data**
   - Place your `train.csv` in `data/raw/`
   - Format: columns should include `comment_text` and toxicity labels

## 🚀 Usage

### Training Models

Run the standalone baseline training and dataset bias scripts (outputs saved to `results/`):
```bash
python scripts/train_baseline.py --data-path data/raw/train.csv --output-dir results
python scripts/analyze_dataset_bias.py --data-path data/raw/train.csv --output-dir results
```

Or run the full MLflow pipeline (baseline, transformer, and ensemble):
```bash
python src/train.py --config configs/config.yaml
```

Train specific model:
```bash
python src/train.py --model transformer
python src/train.py --model baseline
python src/train.py --model ensemble
```

### Running the API

```bash
# Start the FastAPI server
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Or use the convenience script
python -m api.main
```

API will be available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

### Running the Web Application

```bash
streamlit run web_app/app.py
```

Access at: http://localhost:8501

### Using Docker

```bash
# Build and run with docker-compose
docker-compose up -d

# Services will be available at:
# API: http://localhost:8000
# Web App: http://localhost:8501
# MLflow: http://localhost:5000
```

## 📖 API Documentation

### Classify Single Comment

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "You are amazing!",
    "explain": false,
    "model_name": "transformer"
  }'
```

**Response:**
```json
{
  "text": "You are amazing!",
  "predictions": {
    "toxic": 0.02,
    "severe_toxic": 0.01,
    "obscene": 0.01,
    "threat": 0.00,
    "insult": 0.01,
    "identity_hate": 0.00
  },
  "labels": {
    "toxic": 0,
    "severe_toxic": 0,
    "obscene": 0,
    "threat": 0,
    "insult": 0,
    "identity_hate": 0
  },
  "is_toxic": false,
  "max_toxicity_score": 0.02,
  "max_toxicity_type": "toxic",
  "model_used": "transformer",
  "timestamp": "2024-12-02T23:30:00Z"
}
```

### Batch Classification

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Great work!", "This is terrible"],
    "model_name": "transformer"
  }'
```

## Results

### Measured Baseline Results (Jigsaw Dataset)

Evaluated via `scripts/train_baseline.py` on a stratified 70/10/20 split of `train.csv` (111,699 train / 15,957 val / 31,915 test comments, 6 labels; saved in [`results/baseline_metrics.csv`](results/baseline_metrics.csv)):

| Metric | Validation | Test |
|--------|------------|------|
| **Macro F1** | 0.5300 | **0.5333** |
| **Micro F1** | 0.6959 | **0.7045** |
| **Weighted F1** | — | **0.6976** |

**Per-Label Test F1 (TF-IDF + Logistic Regression):**
- `toxic`: 0.7551
- `severe_toxic`: 0.3843
- `obscene`: 0.7667
- `threat`: 0.2602
- `insult`: 0.6594
- `identity_hate`: 0.3744

> **Note:** DistilBERT and Ensemble models are implemented in `src/models/` and configured in `configs/config.yaml`, but full GPU training has not been run yet in this repository.

**Dataset:** 159,571 comments, 6 labels (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`)

## 🔬 Technical Details

### Model Architecture

**DistilBERT Classifier:**
- Base: `distilbert-base-uncased` (66M parameters)
- Classification head: Linear layer (768 → 6)
- Dropout: 0.3
- Optimization: AdamW with linear warmup
- Training: 3 epochs, batch size 16, learning rate 2e-5

**Baseline Classifier:**
- Vectorization: TF-IDF (max 50k features, 1-2 grams)
- Classifier: Multi-output Logistic Regression
- Regularization: L2 (C=4.0)
- Class weighting: Balanced

### Preprocessing Pipeline

1. URL and email removal
2. Contraction expansion
3. Lowercasing
4. Tokenization
5. Lemmatization (for baseline)
6. Minimal cleaning for transformers

### Evaluation Metrics

- **Multi-label metrics**: Hamming loss, subset accuracy
- **Per-label metrics**: Precision, recall, F1-score, ROC-AUC
- **Aggregations**: Macro, micro, and weighted averages
- **Confusion matrices**: Per-label analysis

## Bias Analysis

Code includes tools to measure:
- False positive/negative rates across identity-related terms (`src/evaluation/bias_analysis.py`)
- Demographic parity metrics across groups
- Dataset identity-term toxicity labeling disparities (`scripts/analyze_dataset_bias.py`)

**Measured Dataset Finding ([`results/bias_analysis.csv`](results/bias_analysis.csv)):**
- Comments containing demographic identity terms (10,585 of 159,571 comments; 6.63%) exhibit an average toxicity labeling rate of **6.79%**, compared to **3.44%** for comments without identity terms (**1.97x** disparity; overall rate 3.67%).

## 🧪 Testing

Run the test suite:
```bash
# All tests
pytest tests/

# With coverage
pytest tests/ --cov=src --cov-report=html

# Specific test file
pytest tests/test_preprocessing.py -v
```

Test files cover preprocessing, API endpoints, and model interfaces.

## 🔒 Security

- Input validation and sanitization
- Rate limiting on API endpoints
- CORS configuration
- Automated security scanning with Trivy
- No sensitive data in logs
- Model versioning prevents unauthorized updates

## 📈 MLflow Tracking

View experiments and model metrics:
```bash
mlflow ui --backend-store-uri mlruns/
```

Access at: http://localhost:5000

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

Please ensure:
- Code passes all tests
- Coverage remains above 85%
- Code is formatted with `black` and `isort`
- Docstrings follow Google style

## License

MIT License - see LICENSE file.

## Acknowledgments

- Dataset: [Kaggle Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
- Base model: HuggingFace distilbert-base-uncased
