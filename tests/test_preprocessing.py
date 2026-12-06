"""Tests for preprocessing module."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import (
    DataLoader,
    TextCleaner,
    analyze_text_lengths,
    create_cleaning_pipeline,
)

TARGET_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


class TestTextCleaner(unittest.TestCase):
    """Test cases for TextCleaner class."""

    def test_basic_cleaning(self):
        """Test basic text cleaning."""
        cleaner = TextCleaner(lowercase=True, remove_urls=True, lemmatize=False)
        text = "Check out this link: https://example.com"
        cleaned = cleaner.clean(text)

        self.assertNotIn("https://example.com", cleaned)
        self.assertTrue(cleaned.islower())

    def test_contraction_expansion(self):
        """Test contraction expansion."""
        cleaner = TextCleaner(expand_contractions=True, lemmatize=False)
        text = "I can't believe it's not working"
        cleaned = cleaner.clean(text)

        self.assertIn("cannot", cleaned)
        self.assertIn("it is", cleaned)
        self.assertNotIn("it's", cleaned)

    def test_email_removal(self):
        """Test email address removal."""
        cleaner = TextCleaner(remove_emails=True, lemmatize=False)
        text = "Contact me at test@example.com for more info"
        cleaned = cleaner.clean(text)

        self.assertNotIn("test@example.com", cleaned)

    def test_empty_text_handling(self):
        """Test handling of empty or None text."""
        cleaner = TextCleaner(lemmatize=False)

        self.assertEqual(cleaner.clean(""), "")
        self.assertEqual(cleaner.clean(None), "")

    def test_batch_cleaning(self):
        """Test batch cleaning."""
        cleaner = TextCleaner(lowercase=True, lemmatize=False)
        texts = ["Hello World", "Test Message", "Another Text"]
        cleaned = cleaner.clean_batch(texts)

        self.assertEqual(len(cleaned), len(texts))
        self.assertTrue(all(text.islower() for text in cleaned))

    def test_cleaning_pipelines(self):
        """Test predefined cleaning pipelines."""
        minimal = create_cleaning_pipeline("minimal")
        standard = create_cleaning_pipeline("standard")
        aggressive = create_cleaning_pipeline("aggressive")

        text = "This is a TEST!"

        minimal_result = minimal.clean(text)
        standard_result = standard.clean(text)
        aggressive_result = aggressive.clean(text)

        self.assertIn("!", minimal_result)
        self.assertNotIn("!", aggressive_result)
        self.assertIsInstance(standard_result, str)

    def test_invalid_pipeline_mode(self):
        """Test invalid cleaning pipeline mode raises ValueError."""
        with self.assertRaises(ValueError):
            create_cleaning_pipeline("unknown")


class TestDataLoader(unittest.TestCase):
    """Test cases for DataLoader class."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        df = pd.DataFrame(
            {
                "comment_text": ["Good comment", "Bad comment", "Neutral comment"] * 10,
                "toxic": [0, 1, 0] * 10,
                "severe_toxic": [0, 0, 0] * 10,
                "obscene": [0, 1, 0] * 10,
                "threat": [0, 0, 0] * 10,
                "insult": [0, 1, 0] * 10,
                "identity_hate": [0, 0, 0] * 10,
            }
        )
        self.sample_data_path = str(Path(self.temp_dir.name) / "test_data.csv")
        df.to_csv(self.sample_data_path, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_data_loading(self):
        """Test data loading."""
        loader = DataLoader(data_path=self.sample_data_path, target_columns=TARGET_COLUMNS)
        df = loader.load_data()
        self.assertEqual(len(df), 30)
        self.assertIn("comment_text", df.columns)

    def test_missing_file_raises(self):
        """Test missing CSV path raises FileNotFoundError."""
        loader = DataLoader(
            data_path=str(Path(self.temp_dir.name) / "missing.csv"),
            target_columns=TARGET_COLUMNS,
        )
        with self.assertRaises(FileNotFoundError):
            loader.load_data()

    def test_invalid_split_ratios(self):
        """Test invalid test_size and val_size raise ValueError."""
        with self.assertRaises(ValueError):
            DataLoader(data_path=self.sample_data_path, target_columns=TARGET_COLUMNS, test_size=1.2)
        with self.assertRaises(ValueError):
            DataLoader(data_path=self.sample_data_path, target_columns=TARGET_COLUMNS, test_size=0.6, val_size=0.5)

    def test_data_splitting(self):
        """Test data splitting."""
        loader = DataLoader(
            data_path=self.sample_data_path,
            target_columns=TARGET_COLUMNS,
            test_size=0.2,
            val_size=0.1,
        )
        loader.load_data()
        train_df, val_df, test_df = loader.split_data()

        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), 30)

    def test_prepare_texts_and_labels(self):
        """Test text and label extraction."""
        loader = DataLoader(data_path=self.sample_data_path, target_columns=TARGET_COLUMNS)
        df = loader.load_data()
        texts, labels = loader.prepare_texts_and_labels(df)

        self.assertEqual(len(texts), len(labels))
        self.assertIsInstance(texts, list)
        self.assertIsInstance(labels, np.ndarray)
        self.assertEqual(labels.shape[1], len(TARGET_COLUMNS))

    def test_statistics_json_serializable(self):
        """Test statistics calculation returns JSON-serializable native types."""
        loader = DataLoader(data_path=self.sample_data_path, target_columns=TARGET_COLUMNS)
        loader.load_data()
        stats = loader.get_statistics()

        self.assertIn("total_samples", stats)
        self.assertIn("class_distribution", stats)
        self.assertEqual(stats["total_samples"], 30)
        json.dumps(stats)

    def test_analyze_text_lengths(self):
        """Test length analysis on normal and empty inputs."""
        empty_stats = analyze_text_lengths([])
        self.assertEqual(empty_stats["min_length"], 0)
        self.assertEqual(empty_stats["mean_length"], 0.0)

        stats = analyze_text_lengths(["one two", "one two three four"])
        self.assertEqual(stats["min_length"], 2)
        self.assertEqual(stats["max_length"], 4)
        self.assertAlmostEqual(stats["mean_length"], 3.0)
