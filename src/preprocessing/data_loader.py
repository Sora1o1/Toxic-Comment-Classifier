"""
Data loading and preparation utilities for toxic comment classification.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and prepare toxic comment data for training and evaluation."""
    
    def __init__(
        self,
        data_path: str,
        target_columns: List[str],
        text_column: str = "comment_text",
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
    ):
        """
        Initialize DataLoader.
        
        Args:
            data_path: Path to the CSV data file
            target_columns: List of target column names
            text_column: Name of the text column
            test_size: Proportion of data for test set
            val_size: Proportion of training data for validation set
            random_state: Random seed for reproducibility
        """
        if not (0 < test_size < 1):
            raise ValueError(f"test_size must be in (0, 1), got {test_size}")
        if not (0 <= val_size < 1):
            raise ValueError(f"val_size must be in [0, 1), got {val_size}")
        if test_size + val_size >= 1:
            raise ValueError(
                f"test_size + val_size must be < 1, got {test_size + val_size}"
            )

        self.data_path = Path(data_path)
        self.target_columns = target_columns
        self.text_column = text_column
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        
        self.df: Optional[pd.DataFrame] = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Returns:
            DataFrame with loaded data
        """
        logger.info(f"Loading data from {self.data_path}")
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        self.df = pd.read_csv(self.data_path)
        logger.info(f"Loaded {len(self.df)} samples")
        
        # Validate columns
        missing_cols = set(self.target_columns + [self.text_column]) - set(self.df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns in data: {missing_cols}")
        
        return self.df
    
    def get_statistics(self) -> Dict:
        """
        Get dataset statistics.
        
        Returns:
            Dictionary with dataset statistics
        """
        if self.df is None:
            self.load_data()
        
        stats = {
            "total_samples": int(len(self.df)),
            "missing_values": {k: int(v) for k, v in self.df.isnull().sum().to_dict().items()},
            "class_distribution": {},
            "multi_label_stats": {},
        }
        
        # Class distribution for each target
        for col in self.target_columns:
            stats["class_distribution"][col] = {
                int(k): int(v) for k, v in self.df[col].value_counts().to_dict().items()
            }
        
        # Multi-label statistics
        label_sums = self.df[self.target_columns].sum(axis=1)
        stats["multi_label_stats"]["samples_with_no_labels"] = int((label_sums == 0).sum())
        stats["multi_label_stats"]["samples_with_multiple_labels"] = int((label_sums > 1).sum())
        stats["multi_label_stats"]["avg_labels_per_sample"] = float(label_sums.mean())
        
        return stats
    
    def split_data(
        self,
        stratify: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            stratify: Whether to stratify split based on first target column
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        if self.df is None:
            self.load_data()
        
        # First split: train+val vs test
        stratify_col = self.df[self.target_columns[0]] if stratify else None
        
        train_val_df, test_df = train_test_split(
            self.df,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_col,
        )
        
        # Second split: train vs val
        if self.val_size == 0:
            train_df = train_val_df
            val_df = train_val_df.iloc[0:0].copy()
        else:
            stratify_col_train = train_val_df[self.target_columns[0]] if stratify else None
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=self.val_size / (1 - self.test_size),
                random_state=self.random_state,
                stratify=stratify_col_train,
            )
        
        logger.info(
            f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}"
        )
        
        return train_df, val_df, test_df
    
    def prepare_texts_and_labels(
        self,
        df: pd.DataFrame,
    ) -> Tuple[List[str], np.ndarray]:
        """
        Extract texts and labels from DataFrame.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (texts, labels)
        """
        texts = df[self.text_column].fillna("").astype(str).tolist()
        labels = df[self.target_columns].values.astype(np.float32)
        
        return texts, labels
    
    def handle_class_imbalance(
        self,
        df: pd.DataFrame,
        strategy: str = "oversample",
        target_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Handle class imbalance through oversampling or undersampling.
        
        Args:
            df: Input DataFrame
            strategy: "oversample" or "undersample"
            target_col: Specific target column to balance (default: first target)
            
        Returns:
            Balanced DataFrame
        """
        if target_col is None:
            target_col = self.target_columns[0]
        
        # Count positive and negative samples
        positive_df = df[df[target_col] == 1]
        negative_df = df[df[target_col] == 0]
        
        pos_count = len(positive_df)
        neg_count = len(negative_df)
        
        logger.info(f"Original distribution - Positive: {pos_count}, Negative: {neg_count}")
        
        if strategy == "oversample":
            # Oversample minority class
            if pos_count < neg_count:
                positive_df = positive_df.sample(
                    n=neg_count,
                    replace=True,
                    random_state=self.random_state,
                )
            else:
                negative_df = negative_df.sample(
                    n=pos_count,
                    replace=True,
                    random_state=self.random_state,
                )
        
        elif strategy == "undersample":
            # Undersample majority class
            if pos_count < neg_count:
                negative_df = negative_df.sample(
                    n=pos_count,
                    replace=False,
                    random_state=self.random_state,
                )
            else:
                positive_df = positive_df.sample(
                    n=neg_count,
                    replace=False,
                    random_state=self.random_state,
                )
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        # Combine and shuffle
        balanced_df = pd.concat([positive_df, negative_df], ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=self.random_state).reset_index(drop=True)
        
        logger.info(f"Balanced dataset size: {len(balanced_df)}")
        
        return balanced_df
    
    def save_processed_data(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        output_dir: str,
    ) -> None:
        """
        Save processed datasets to CSV files.
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            output_dir: Output directory path
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        train_df.to_csv(output_path / "train.csv", index=False)
        val_df.to_csv(output_path / "val.csv", index=False)
        test_df.to_csv(output_path / "test.csv", index=False)
        
        logger.info(f"Saved processed data to {output_path}")


def analyze_text_lengths(texts: List[str]) -> Dict:
    """
    Analyze text length distribution.
    
    Args:
        texts: List of text strings
        
    Returns:
        Dictionary with length statistics
    """
    if not texts:
        return {
            "min_length": 0,
            "max_length": 0,
            "mean_length": 0.0,
            "median_length": 0.0,
            "std_length": 0.0,
            "percentile_95": 0.0,
            "percentile_99": 0.0,
        }

    lengths = [len(str(text).split()) for text in texts]
    
    return {
        "min_length": int(min(lengths)),
        "max_length": int(max(lengths)),
        "mean_length": float(np.mean(lengths)),
        "median_length": float(np.median(lengths)),
        "std_length": float(np.std(lengths)),
        "percentile_95": float(np.percentile(lengths, 95)),
        "percentile_99": float(np.percentile(lengths, 99)),
    }
