"""Tests for preprocessing module."""

import pytest
import numpy as np

from src.preprocessing import TextCleaner, DataLoader, create_cleaning_pipeline


class TestTextCleaner:
    """Test cases for TextCleaner class."""
    
    def test_basic_cleaning(self):
        """Test basic text cleaning."""
        cleaner = TextCleaner(lowercase=True, remove_urls=True)
        text = "Check out this link: https://example.com"
        cleaned = cleaner.clean(text)
        
        assert "https://example.com" not in cleaned
        assert cleaned.islower()
    
    def test_contraction_expansion(self):
        """Test contraction expansion."""
        cleaner = TextCleaner(expand_contractions=True)
        text = "I can't believe it's not working"
        cleaned = cleaner.clean(text)
        
        assert "cannot" in cleaned or "can not" in cleaned.lower()
        assert "it is" in cleaned or "it's" not in cleaned
    
    def test_email_removal(self):
        """Test email address removal."""
        cleaner = TextCleaner(remove_emails=True)
        text = "Contact me at test@example.com for more info"
        cleaned = cleaner.clean(text)
        
        assert "test@example.com" not in cleaned
    
    def test_empty_text_handling(self):
        """Test handling of empty or None text."""
        cleaner = TextCleaner()
        
        assert cleaner.clean("") == ""
        assert cleaner.clean(None) == ""
    
    def test_batch_cleaning(self):
        """Test batch cleaning."""
        cleaner = TextCleaner(lowercase=True)
        texts = ["Hello World", "Test Message", "Another Text"]
        cleaned = cleaner.clean_batch(texts)
        
        assert len(cleaned) == len(texts)
        assert all(text.islower() for text in cleaned)
    
    def test_cleaning_pipelines(self):
        """Test predefined cleaning pipelines."""
        minimal = create_cleaning_pipeline("minimal")
        standard = create_cleaning_pipeline("standard")
        aggressive = create_cleaning_pipeline("aggressive")
        
        text = "This is a TEST!"
        
        minimal_result = minimal.clean(text)
        standard_result = standard.clean(text)
        aggressive_result = aggressive.clean(text)
        
        # Minimal should do less cleaning
        assert "!" in minimal_result or "!" not in aggressive_result


class TestDataLoader:
    """Test cases for DataLoader class."""
    
    @pytest.fixture
    def sample_data_path(self, tmp_path):
        """Create a sample CSV file for testing."""
        import pandas as pd
        
        df = pd.DataFrame({
            'comment_text': ['Good comment', 'Bad comment', 'Neutral comment'] * 10,
            'toxic': [0, 1, 0] * 10,
            'severe_toxic': [0, 0, 0] * 10,
            'obscene': [0, 1, 0] * 10,
            'threat': [0, 0, 0] * 10,
            'insult': [0, 1, 0] * 10,
            'identity_hate': [0, 0, 0] * 10,
        })
        
        file_path = tmp_path / "test_data.csv"
        df.to_csv(file_path, index=False)
        return str(file_path)
    
    def test_data_loading(self, sample_data_path):
        """Test data loading."""
        target_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        loader = DataLoader(
            data_path=sample_data_path,
            target_columns=target_columns,
        )
        
        df = loader.load_data()
        assert len(df) == 30
        assert 'comment_text' in df.columns
    
    def test_data_splitting(self, sample_data_path):
        """Test data splitting."""
        target_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        loader = DataLoader(
            data_path=sample_data_path,
            target_columns=target_columns,
            test_size=0.2,
            val_size=0.1,
        )
        
        loader.load_data()
        train_df, val_df, test_df = loader.split_data()
        
        # Check splits exist
        assert len(train_df) > 0
        assert len(val_df) > 0
        assert len(test_df) > 0
        
        # Check total equals original
        total = len(train_df) + len(val_df) + len(test_df)
        assert total == 30
    
    def test_prepare_texts_and_labels(self, sample_data_path):
        """Test text and label extraction."""
        target_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        loader = DataLoader(
            data_path=sample_data_path,
            target_columns=target_columns,
        )
        
        df = loader.load_data()
        texts, labels = loader.prepare_texts_and_labels(df)
        
        assert len(texts) == len(labels)
        assert isinstance(texts, list)
        assert isinstance(labels, np.ndarray)
        assert labels.shape[1] == len(target_columns)
    
    def test_statistics(self, sample_data_path):
        """Test statistics calculation."""
        target_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        loader = DataLoader(
            data_path=sample_data_path,
            target_columns=target_columns,
        )
        
        loader.load_data()
        stats = loader.get_statistics()
        
        assert 'total_samples' in stats
        assert 'class_distribution' in stats
        assert stats['total_samples'] == 30
