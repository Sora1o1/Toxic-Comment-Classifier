# Getting Started Guide

This guide will help you get the Toxic Comment Classifier up and running in under 15 minutes.

## Prerequisites

Before you begin, ensure you have:

- **Python 3.9 or higher** installed
- **8GB RAM** minimum (16GB recommended)
- **5GB disk space** for models and dependencies
- **(Optional) NVIDIA GPU** with CUDA for faster training

## Installation Methods

### Method 1: Local Installation (Recommended for Development)

#### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/toxic-comment-classifier.git
cd toxic-comment-classifier
```

#### Step 2: Create Virtual Environment

**Using venv (Python standard):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

**Using conda:**
```bash
conda create -n toxic-classifier python=3.10
conda activate toxic-classifier
```

#### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

#### Step 4: Download Required Data

```bash
# Download NLTK data
python -c "import nltk; \
    nltk.download('punkt'); \
    nltk.download('stopwords'); \
    nltk.download('wordnet'); \
    nltk.download('averaged_perceptron_tagger'); \
    nltk.download('omw-1.4')"
```

#### Step 5: Prepare Your Data

Place your training data in the `data/raw/` directory:
```bash
# Your CSV should have these columns:
# - comment_text: the text to classify
# - toxic, severe_toxic, obscene, threat, insult, identity_hate: binary labels
cp /path/to/your/train.csv data/raw/train.csv
```

**Don't have data?** Download the [Kaggle Toxic Comment dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data).

#### Step 6: Verify Installation

```bash
pytest tests/ -v
```

✅ If all tests pass, you're ready to go!

---

### Method 2: Docker Installation (Recommended for Production)

#### Prerequisites
- Docker installed ([Get Docker](https://docs.docker.com/get-docker/))
- Docker Compose installed

#### Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/toxic-comment-classifier.git
cd toxic-comment-classifier

# Build and start services
docker-compose up -d

# Check status
docker-compose ps
```

**Access the services:**
- API: http://localhost:8000
- Web App: http://localhost:8501
- MLflow: http://localhost:5000

#### Stopping Services

```bash
docker-compose down
```

---

## Training Your First Model

### Quick Training (Baseline Model)

For a fast initial model (trains in ~5 minutes):

```bash
python src/train.py --model baseline
```

### Full Training (All Models)

To train all models including transformers (takes 30-60 minutes):

```bash
python src/train.py --model all
```

**Configuration Options:**
```bash
# Custom config file
python src/train.py --config configs/my_config.yaml

# Skip final evaluation
python src/train.py --skip-eval

# Train only transformer
python src/train.py --model transformer
```

### Monitoring Training

Watch training progress with MLflow:
```bash
mlflow ui --backend-store-uri mlruns/
```

Then open: http://localhost:5000

---

## Running the API

### Start the API Server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Test the API

**Using curl:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This is a test comment",
    "model_name": "transformer"
  }'
```

**Using Python:**
```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "text": "You are wonderful!",
        "model_name": "transformer"
    }
)

print(response.json())
```

### Explore API Documentation

Open your browser to:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Running the Web Application

### Start Streamlit

```bash
streamlit run web_app/app.py
```

The app will open automatically in your browser at: http://localhost:8501

### Using the Web Interface

1. **Select Model**: Choose between transformer, baseline, or ensemble
2. **Enter Text**: Type or paste a comment in the text area
3. **Analyze**: Click the "Analyze" button
4. **View Results**: See toxicity scores, charts, and explanations

**Batch Processing:**
- Go to the "Batch Analysis" tab
- Enter multiple comments (one per line)
- Download results as CSV

---

## Common Tasks

### 1. Making Predictions Programmatically

```python
from src.models import TransformerClassifier

# Load trained model
model = TransformerClassifier.load_model("models_saved/transformer")

# Make prediction
text = "This is an example comment"
probabilities = model.predict_proba([text])[0]
predictions = model.predict([text], threshold=0.5)[0]

print(f"Probabilities: {probabilities}")
print(f"Binary labels: {predictions}")
```

### 2. Explaining Predictions

```python
from src.explainability import explain_prediction

explanations = explain_prediction(
    model=model,
    text="Your comment here",
    label_names=["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"],
    method="lime",
    visualize=True
)
```

### 3. Evaluating on New Data

```python
from src.evaluation import evaluate_model

metrics = evaluate_model(
    model=model,
    texts=test_texts,
    labels=test_labels,
    label_names=["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
)
```

### 4. Running Bias Analysis

```python
from src.evaluation.bias_analysis import run_bias_analysis

bias_results = run_bias_analysis(
    model=model,
    texts=test_texts,
    y_true=test_labels,
    label_names=["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"],
    save_dir="docs"
)
```

---

## Configuration

### Modifying Hyperparameters

Edit `configs/config.yaml`:

```yaml
models:
  transformer:
    batch_size: 16          # Increase for faster training (requires more memory)
    learning_rate: 2.0e-5   # Learning rate
    num_epochs: 3           # Training epochs
    
  baseline:
    max_features: 50000     # TF-IDF features
    ngram_range: [1, 2]     # Unigrams and bigrams
```

### Environment Variables

Create a `.env` file:
```env
MODEL_PATH=models_saved
DATA_PATH=data/raw
MLFLOW_TRACKING_URI=mlruns
API_PORT=8000
WEBAPP_PORT=8501
```

---

## Troubleshooting

### Issue: Out of Memory During Training

**Solution**:
```yaml
# Reduce batch size in configs/config.yaml
models:
  transformer:
    batch_size: 8  # Instead of 16
```

### Issue: Model Not Found

**Solution**:
```bash
# Ensure models are trained and saved
ls models_saved/

# If empty, train models first
python src/train.py --model all
```

### Issue: NLTK Data Not Found

**Solution**:
```bash
python -c "import nltk; nltk.download('all')"
```

### Issue: Port Already in Use

**Solution**:
```bash
# API
uvicorn api.main:app --port 8001

# Web App
streamlit run web_app/app.py --server.port 8502
```

### Issue: CUDA Out of Memory (GPU)

**Solution**:
```python
# Force CPU usage
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
```

---

## Next Steps

Now that you have the system running:

1. **📚 Read the [Architecture Documentation](ARCHITECTURE.md)** to understand the system design
2. **🧪 Run the test suite** to verify everything works: `pytest tests/ -v`
3. **📊 Experiment with MLflow** to track different configurations
4. **🔍 Try the explainability features** to understand model decisions
5. **⚖️ Run bias analysis** to ensure fairness
6. **🚀 Deploy with Docker** for production use

---

## Getting Help

- **Documentation**: Check the `docs/` folder
- **Issues**: [GitHub Issues](https://github.com/yourusername/toxic-comment-classifier/issues)
- **Email**: your.email@example.com
- **API Docs**: http://localhost:8000/docs (when running)

---

## Development Workflow

### 1. Code Changes
```bash
# Make your changes
git checkout -b feature/my-feature

# Format code
black src/ api/ web_app/
isort src/ api/ web_app/

# Run tests
pytest tests/

# Commit
git add .
git commit -m "Add my feature"
```

### 2. Testing
```bash
# Run specific tests
pytest tests/test_preprocessing.py -v

# With coverage
pytest tests/ --cov=src --cov-report=html

# View coverage
open htmlcov/index.html
```

### 3. Building Documentation
```bash
# Install docs requirements
pip install mkdocs mkdocs-material

# Serve docs locally
mkdocs serve

# Build docs
mkdocs build
```

---

**🎉 Congratulations!** You're now ready to use the Toxic Comment Classifier!
