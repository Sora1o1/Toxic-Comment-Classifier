"""
Transformer-based model for multi-label toxic comment classification.
Uses DistilBERT for efficient and accurate predictions.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel,
    AutoTokenizer,
    AdamW,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ToxicCommentDataset(Dataset):
    """PyTorch Dataset for toxic comments."""
    
    def __init__(
        self,
        texts: List[str],
        labels: np.ndarray,
        tokenizer,
        max_length: int = 256,
    ):
        """
        Initialize dataset.
        
        Args:
            texts: List of comment texts
            labels: Array of shape (n_samples, n_labels)
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict:
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.float),
        }


class TransformerClassifier(nn.Module):
    """
    Multi-label transformer classifier for toxic comments.
    Uses a pre-trained transformer with a classification head.
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 6,
        dropout: float = 0.3,
    ):
        """
        Initialize transformer classifier.
        
        Args:
            model_name: Name of pre-trained model from HuggingFace
            num_labels: Number of classification labels
            dropout: Dropout probability
        """
        super().__init__()
        
        self.model_name = model_name
        self.num_labels = num_labels
        
        # Load pre-trained transformer
        self.transformer = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Classification head
        hidden_size = self.transformer.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        
        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Ground truth labels (optional)
            
        Returns:
            Tuple of (logits, loss)
        """
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        
        # Classification
        logits = self.classifier(pooled_output)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss = self.criterion(logits, labels)
        
        return logits, loss
    
    def predict_proba(self, texts: List[str], batch_size: int = 16, device: str = "cpu") -> np.ndarray:
        """
        Predict probabilities for a list of texts.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for inference
            device: Device to run inference on
            
        Returns:
            Array of shape (n_samples, n_labels) with probabilities
        """
        self.eval()
        self.to(device)
        
        # Create dataset
        dummy_labels = np.zeros((len(texts), self.num_labels))
        dataset = ToxicCommentDataset(
            texts=texts,
            labels=dummy_labels,
            tokenizer=self.tokenizer,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        all_probs = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                logits, _ = self.forward(input_ids, attention_mask)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.append(probs)
        
        return np.vstack(all_probs)
    
    def predict(self, texts: List[str], threshold: float = 0.5, **kwargs) -> np.ndarray:
        """
        Predict binary labels for texts.
        
        Args:
            texts: List of text strings
            threshold: Classification threshold
            **kwargs: Additional arguments for predict_proba
            
        Returns:
            Array of shape (n_samples, n_labels) with binary predictions
        """
        probs = self.predict_proba(texts, **kwargs)
        return (probs >= threshold).astype(int)
    
    def save_model(self, path: str) -> None:
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        torch.save(self.state_dict(), path / "model.pt")
        
        # Save tokenizer
        self.tokenizer.save_pretrained(path / "tokenizer")
        
        # Save config
        config = {
            'model_name': self.model_name,
            'num_labels': self.num_labels,
        }
        torch.save(config, path / "config.pt")
        
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load_model(cls, path: str, device: str = "cpu") -> "TransformerClassifier":
        """Load model from disk."""
        path = Path(path)
        
        # Load config
        config = torch.load(path / "config.pt", map_location=device)
        
        # Create model
        model = cls(
            model_name=config['model_name'],
            num_labels=config['num_labels'],
        )
        
        # Load weights
        model.load_state_dict(torch.load(path / "model.pt", map_location=device))
        model.to(device)
        model.eval()
        
        logger.info(f"Model loaded from {path}")
        return model


class TransformerTrainer:
    """Trainer for transformer classifier."""
    
    def __init__(
        self,
        model: TransformerClassifier,
        train_texts: List[str],
        train_labels: np.ndarray,
        val_texts: Optional[List[str]] = None,
        val_labels: Optional[np.ndarray] = None,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        num_epochs: int = 3,
        warmup_steps: int = 500,
        max_grad_norm: float = 1.0,
        device: str = None,
    ):
        """
        Initialize trainer.
        
        Args:
            model: TransformerClassifier instance
            train_texts: Training texts
            train_labels: Training labels
            val_texts: Validation texts (optional)
            val_labels: Validation labels (optional)
            batch_size: Training batch size
            learning_rate: Learning rate
            num_epochs: Number of training epochs
            warmup_steps: Number of warmup steps for learning rate scheduler
            max_grad_norm: Maximum gradient norm for clipping
            device: Device to train on (auto-detect if None)
        """
        self.model = model
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.max_grad_norm = max_grad_norm
        
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Using device: {self.device}")
        self.model.to(self.device)
        
        # Create datasets
        self.train_dataset = ToxicCommentDataset(
            texts=train_texts,
            labels=train_labels,
            tokenizer=model.tokenizer,
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )
        
        if val_texts is not None and val_labels is not None:
            self.val_dataset = ToxicCommentDataset(
                texts=val_texts,
                labels=val_labels,
                tokenizer=model.tokenizer,
            )
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=batch_size,
                shuffle=False,
            )
        else:
            self.val_loader = None
        
        # Optimizer and scheduler
        self.optimizer = AdamW(model.parameters(), lr=learning_rate)
        
        total_steps = len(self.train_loader) * num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
        }
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            logits, loss = self.model(input_ids, attention_mask, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # Update weights
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def evaluate(self) -> float:
        """Evaluate on validation set."""
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                logits, loss = self.model(input_ids, attention_mask, labels)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def train(self) -> Dict:
        """
        Train the model.
        
        Returns:
            Training history dictionary
        """
        logger.info(f"Starting training for {self.num_epochs} epochs")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            
            # Train
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            logger.info(f"Train Loss: {train_loss:.4f}")
            
            # Validate
            if self.val_loader is not None:
                val_loss = self.evaluate()
                self.history['val_loss'].append(val_loss)
                logger.info(f"Val Loss: {val_loss:.4f}")
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    logger.info("New best model!")
        
        logger.info("Training completed!")
        return self.history
