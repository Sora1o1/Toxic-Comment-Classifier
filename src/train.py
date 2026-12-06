"""
Main training script for toxic comment classifier.
Trains baseline, transformer, and ensemble models with MLflow tracking.
"""

import argparse
import logging
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlflow
import numpy as np

from src.preprocessing import TextCleaner, DataLoader, create_cleaning_pipeline
from src.models import BaselineClassifier, create_ensemble
from src.evaluation import evaluate_model, compare_models, MetricsCalculator
from src.evaluation.visualizations import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_label_distribution,
    plot_model_comparison,
)

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Configure console and file logging for training runs."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('training.log'),
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training pipeline."""
    _configure_logging()
    parser = argparse.ArgumentParser(description="Train Toxic Comment Classifier")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["baseline", "transformer", "ensemble", "all"],
        default="all",
        help="Which model to train",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip evaluation on test set",
    )
    args = parser.parse_args()
    
    # Load config
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    # Setup MLflow
    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    logger.info("=" * 80)
    logger.info("TOXIC COMMENT CLASSIFIER - TRAINING PIPELINE")
    logger.info("=" * 80)
    
    # ========== DATA LOADING AND PREPROCESSING ==========
    logger.info("\n[1/5] Loading and preprocessing data...")
    
    data_loader = DataLoader(
        data_path=config['data']['raw_path'],
        target_columns=config['data']['target_columns'],
        test_size=config['data']['test_size'],
        val_size=config['data']['val_size'],
        random_state=config['project']['random_seed'],
    )
    
    # Load data
    df = data_loader.load_data()
    
    # Print statistics
    stats = data_loader.get_statistics()
    logger.info(f"Dataset statistics: {stats['total_samples']} total samples")
    logger.info(f"Multi-label samples: {stats['multi_label_stats']['samples_with_multiple_labels']}")
    logger.info(f"Average labels per sample: {stats['multi_label_stats']['avg_labels_per_sample']:.2f}")
    
    # Split data
    train_df, val_df, test_df = data_loader.split_data()
    
    # Extract texts and labels
    train_texts, train_labels = data_loader.prepare_texts_and_labels(train_df)
    val_texts, val_labels = data_loader.prepare_texts_and_labels(val_df)
    test_texts, test_labels = data_loader.prepare_texts_and_labels(test_df)
    
    logger.info(f"Train: {len(train_texts)} samples")
    logger.info(f"Val: {len(val_texts)} samples")
    logger.info(f"Test: {len(test_texts)} samples")
    
    # Visualize label distribution
    Path("docs").mkdir(parents=True, exist_ok=True)
    plot_label_distribution(
        train_labels,
        config['data']['target_columns'],
        save_path="docs/label_distribution.png",
    )
    
    # Text cleaning for baseline model
    logger.info("Cleaning texts for baseline model...")
    text_cleaner = create_cleaning_pipeline(mode="standard")
    train_texts_cleaned = text_cleaner.clean_batch(train_texts, show_progress=True)
    val_texts_cleaned = text_cleaner.clean_batch(val_texts)
    test_texts_cleaned = text_cleaner.clean_batch(test_texts)
    
    # Minimal cleaning for transformer
    logger.info("Minimal cleaning for transformer model...")
    text_cleaner_minimal = create_cleaning_pipeline(mode="minimal")
    train_texts_transformer = text_cleaner_minimal.clean_batch(train_texts, show_progress=True)
    val_texts_transformer = text_cleaner_minimal.clean_batch(val_texts)
    test_texts_transformer = text_cleaner_minimal.clean_batch(test_texts)
    
    trained_models = {}
    
    # ========== BASELINE MODEL ==========
    if args.model in ["baseline", "all"]:
        logger.info("\n[2/5] Training Baseline Model...")
        
        with mlflow.start_run(run_name="baseline_model"):
            # Log parameters
            mlflow.log_params(config['models']['baseline'])
            mlflow.log_param("model_type", "baseline")
            
            # Train model
            baseline_model = BaselineClassifier(
                max_features=config['models']['baseline']['max_features'],
                ngram_range=tuple(config['models']['baseline']['ngram_range']),
            )
            baseline_model.fit(train_texts_cleaned, train_labels)
            
            # Save model
            baseline_path = Path(config['training']['output_dir']) / "baseline"
            baseline_model.save_model(str(baseline_path))
            mlflow.log_artifact(str(baseline_path))
            
            # Evaluate
            logger.info("Evaluating baseline model on validation set...")
            baseline_metrics = evaluate_model(
                model=baseline_model,
                texts=val_texts_cleaned,
                labels=val_labels,
                label_names=config['data']['target_columns'],
            )
            
            # Log metrics
            mlflow.log_metrics({
                "val_macro_f1": baseline_metrics['macro_f1'],
                "val_micro_f1": baseline_metrics['micro_f1'],
                "val_hamming_loss": baseline_metrics['hamming_loss'],
            })
            
            trained_models['baseline'] = baseline_model
            logger.info("✓ Baseline model training completed!")
    
    # ========== TRANSFORMER MODEL ==========
    if args.model in ["transformer", "all"]:
        from src.models import TransformerClassifier
        from src.models.transformer_model import TransformerTrainer

        logger.info("\n[3/5] Training Transformer Model...")
        
        with mlflow.start_run(run_name="transformer_model"):
            # Log parameters
            mlflow.log_params(config['models']['transformer'])
            mlflow.log_param("model_type", "transformer")
            
            # Create model
            transformer_model = TransformerClassifier(
                model_name=config['models']['transformer']['model_name'],
                num_labels=len(config['data']['target_columns']),
            )
            
            # Create trainer
            trainer = TransformerTrainer(
                model=transformer_model,
                train_texts=train_texts_transformer,
                train_labels=train_labels,
                val_texts=val_texts_transformer,
                val_labels=val_labels,
                batch_size=config['models']['transformer']['batch_size'],
                learning_rate=config['models']['transformer']['learning_rate'],
                num_epochs=config['models']['transformer']['num_epochs'],
                warmup_steps=config['models']['transformer']['warmup_steps'],
                max_grad_norm=config['models']['transformer']['max_grad_norm'],
            )
            
            # Train
            history = trainer.train()
            
            # Save model
            transformer_path = Path(config['training']['output_dir']) / "transformer"
            transformer_model.save_model(str(transformer_path))
            mlflow.log_artifact(str(transformer_path))
            
            # Evaluate
            logger.info("Evaluating transformer model on validation set...")
            transformer_metrics = evaluate_model(
                model=transformer_model,
                texts=val_texts_transformer,
                labels=val_labels,
                label_names=config['data']['target_columns'],
                device=trainer.device,
            )
            
            # Log metrics
            mlflow.log_metrics({
                "val_macro_f1": transformer_metrics['macro_f1'],
                "val_micro_f1": transformer_metrics['micro_f1'],
                "val_hamming_loss": transformer_metrics['hamming_loss'],
            })
            
            trained_models['transformer'] = transformer_model
            logger.info("✓ Transformer model training completed!")
    
    # ========== ENSEMBLE MODEL ==========
    if args.model == "all" or args.model == "ensemble":
        logger.info("\n[4/5] Creating Ensemble Model...")
        
        # Load models if not already trained
        if 'baseline' not in trained_models:
            baseline_path = Path(config['training']['output_dir']) / "baseline"
            trained_models['baseline'] = BaselineClassifier.load_model(str(baseline_path))
        
        if 'transformer' not in trained_models:
            from src.models import TransformerClassifier

            transformer_path = Path(config['training']['output_dir']) / "transformer"
            trained_models['transformer'] = TransformerClassifier.load_model(str(transformer_path))
        
        with mlflow.start_run(run_name="ensemble_model"):
            # Create ensemble
            ensemble_model = create_ensemble(
                baseline_model=trained_models['baseline'],
                transformer_model=trained_models['transformer'],
                baseline_weight=config['models']['ensemble']['weights'][0],
                transformer_weight=config['models']['ensemble']['weights'][1],
                method=config['models']['ensemble']['method'],
            )
            
            # Log parameters
            mlflow.log_param("model_type", "ensemble")
            mlflow.log_param("method", config['models']['ensemble']['method'])
            mlflow.log_param("weights", config['models']['ensemble']['weights'])
            
            # Save ensemble config
            ensemble_path = Path(config['training']['output_dir']) / "ensemble"
            ensemble_model.save_model(str(ensemble_path))
            mlflow.log_artifact(str(ensemble_path))
            
            # Evaluate (use cleaned text for baseline, transformer text for transformer)
            logger.info("Evaluating ensemble model on validation set...")
            
            # We need to handle different preprocessing for each model in ensemble
            # For simplicity, use transformer preprocessing
            ensemble_metrics = evaluate_model(
                model=ensemble_model,
                texts=val_texts_transformer,
                labels=val_labels,
                label_names=config['data']['target_columns'],
                device='cuda' if 'transformer' in trained_models else 'cpu',
            )
            
            # Log metrics
            mlflow.log_metrics({
                "val_macro_f1": ensemble_metrics['macro_f1'],
                "val_micro_f1": ensemble_metrics['micro_f1'],
                "val_hamming_loss": ensemble_metrics['hamming_loss'],
            })
            
            trained_models['ensemble'] = ensemble_model
            logger.info("✓ Ensemble model created!")
    
    # ========== MODEL COMPARISON ==========
    if not args.skip_eval and len(trained_models) > 1:
        logger.info("\n[5/5] Final Model Comparison on Test Set...")
        
        # Prepare models dict with appropriate preprocessing
        models_to_compare = {}
        
        if 'baseline' in trained_models:
            # Wrapper for baseline with standard preprocessing
            class BaselineWrapper:
                def __init__(self, model, cleaner):
                    self.model = model
                    self.cleaner = cleaner

                def predict_proba(self, texts, **kwargs):
                    cleaned = self.cleaner.clean_batch(texts)
                    return self.model.predict_proba(cleaned)

            models_to_compare['Baseline (TF-IDF + LR)'] = BaselineWrapper(
                trained_models['baseline'], text_cleaner
            )
        
        if 'transformer' in trained_models:
            models_to_compare['Transformer (DistilBERT)'] = trained_models['transformer']
        
        if 'ensemble' in trained_models:
            models_to_compare['Ensemble'] = trained_models['ensemble']
        
        # Compare models
        comparison = compare_models(
            models=models_to_compare,
            texts=test_texts_transformer,  # Use transformer preprocessing for all
            labels=test_labels,
            label_names=config['data']['target_columns'],
        )
        
        # Plot comparison
        plot_model_comparison(
            comparison,
            metric='macro_f1',
            save_path="docs/model_comparison.png",
        )
        
        # Save best model info
        best_model = max(comparison.items(), key=lambda x: x[1]['macro_f1'])
        logger.info(f"\n🏆 Best Model: {best_model[0]} (Macro F1: {best_model[1]['macro_f1']:.4f})")
    
    logger.info("\n" + "=" * 80)
    logger.info("✓ TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)
    logger.info(f"Models saved to: {config['training']['output_dir']}")
    logger.info(f"MLflow tracking URI: {config['mlflow']['tracking_uri']}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
