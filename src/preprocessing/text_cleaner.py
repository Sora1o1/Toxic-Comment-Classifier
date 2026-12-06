"""
Enhanced text cleaning utilities for toxic comment classification.
Includes contraction expansion, lemmatization, and advanced preprocessing.
"""

import logging
import re
import string
from typing import List, Optional

import nltk
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)


class TextCleaner:
    """Advanced text cleaning and preprocessing for toxic comments."""
    
    # Comprehensive contraction mapping
    CONTRACTION_MAP = {
        "ain't": "is not", "aren't": "are not", "can't": "cannot",
        "can't've": "cannot have", "'cause": "because", "could've": "could have",
        "couldn't": "could not", "couldn't've": "could not have", "didn't": "did not",
        "doesn't": "does not", "don't": "do not", "hadn't": "had not",
        "hadn't've": "had not have", "hasn't": "has not", "haven't": "have not",
        "he'd": "he would", "he'd've": "he would have", "he'll": "he will",
        "he'll've": "he will have", "he's": "he is", "how'd": "how did",
        "how'd'y": "how do you", "how'll": "how will", "how's": "how is",
        "i'd": "i would", "i'd've": "i would have", "i'll": "i will",
        "i'll've": "i will have", "i'm": "i am", "i've": "i have",
        "isn't": "is not", "it'd": "it would", "it'd've": "it would have",
        "it'll": "it will", "it'll've": "it will have", "it's": "it is",
        "let's": "let us", "ma'am": "madam", "mayn't": "may not",
        "might've": "might have", "mightn't": "might not", "mightn't've": "might not have",
        "must've": "must have", "mustn't": "must not", "mustn't've": "must not have",
        "needn't": "need not", "needn't've": "need not have", "o'clock": "of the clock",
        "oughtn't": "ought not", "oughtn't've": "ought not have", "shan't": "shall not",
        "sha'n't": "shall not", "shan't've": "shall not have", "she'd": "she would",
        "she'd've": "she would have", "she'll": "she will", "she'll've": "she will have",
        "she's": "she is", "should've": "should have", "shouldn't": "should not",
        "shouldn't've": "should not have", "so've": "so have", "so's": "so as",
        "that'd": "that would", "that'd've": "that would have", "that's": "that is",
        "there'd": "there would", "there'd've": "there would have", "there's": "there is",
        "they'd": "they would", "they'd've": "they would have", "they'll": "they will",
        "they'll've": "they will have", "they're": "they are", "they've": "they have",
        "to've": "to have", "wasn't": "was not", "we'd": "we would",
        "we'd've": "we would have", "we'll": "we will", "we'll've": "we will have",
        "we're": "we are", "we've": "we have", "weren't": "were not",
        "what'll": "what will", "what'll've": "what will have", "what're": "what are",
        "what's": "what is", "what've": "what have", "when's": "when is",
        "when've": "when have", "where'd": "where did", "where's": "where is",
        "where've": "where have", "who'll": "who will", "who'll've": "who will have",
        "who's": "who is", "who've": "who have", "why's": "why is",
        "why've": "why have", "will've": "will have", "won't": "will not",
        "won't've": "will not have", "would've": "would have", "wouldn't": "would not",
        "wouldn't've": "would not have", "y'all": "you all", "y'all'd": "you all would",
        "y'all'd've": "you all would have", "y'all're": "you all are",
        "y'all've": "you all have", "you'd": "you would", "you'd've": "you would have",
        "you'll": "you will", "you'll've": "you will have", "you're": "you are",
        "you've": "you have"
    }
    
    def __init__(
        self,
        lowercase: bool = True,
        remove_urls: bool = True,
        remove_emails: bool = True,
        remove_numbers: bool = False,
        expand_contractions: bool = True,
        remove_punctuation: bool = False,
        remove_stopwords: bool = False,
        lemmatize: bool = True,
    ):
        """
        Initialize TextCleaner with configurable preprocessing options.
        
        Args:
            lowercase: Convert text to lowercase
            remove_urls: Remove URLs from text
            remove_emails: Remove email addresses
            remove_numbers: Remove numeric digits
            expand_contractions: Expand contractions (don't -> do not)
            remove_punctuation: Remove punctuation marks
            remove_stopwords: Remove common stopwords
            lemmatize: Apply lemmatization
        """
        self.lowercase = lowercase
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_numbers = remove_numbers
        self.expand_contractions = expand_contractions
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None
        self.stop_words = self._load_stopwords() if remove_stopwords else set()
        self.punctuation = set(string.punctuation)
        self._contraction_re = self._compile_contraction_regex()

    @classmethod
    def _compile_contraction_regex(cls) -> re.Pattern:
        """Compile a single regex matching all contraction keys longest-first."""
        keys = sorted(cls.CONTRACTION_MAP.keys(), key=len, reverse=True)
        pattern = r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b"
        return re.compile(pattern, flags=re.IGNORECASE)

    @staticmethod
    def _load_stopwords() -> set:
        """Load English stopwords, falling back to scikit-learn if NLTK data is absent."""
        try:
            return set(stopwords.words("english"))
        except LookupError:
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

            logger.warning("NLTK stopwords corpus not found; using scikit-learn English stopword list.")
            return set(ENGLISH_STOP_WORDS)
        
    def clean(self, text: str) -> str:
        """
        Apply all configured cleaning operations to text.
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        if self.remove_urls:
            text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        if self.remove_emails:
            text = re.sub(r'\S+@\S+', '', text)
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        # Expand contractions
        if self.expand_contractions:
            text = self._expand_contractions(text)
        
        # Remove numbers
        if self.remove_numbers:
            text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenization and advanced cleaning
        if self.lemmatize or self.remove_stopwords or self.remove_punctuation:
            try:
                tokens = word_tokenize(text)
            except LookupError:
                tokens = re.findall(r"\w+|[^\w\s]", text)
            tokens = self._process_tokens(tokens)
            text = ' '.join(tokens)
        
        return text
    
    def _expand_contractions(self, text: str) -> str:
        """Expand contractions in text."""
        return self._contraction_re.sub(
            lambda match: self.CONTRACTION_MAP[match.group(0).lower()],
            text,
        )
    
    def _process_tokens(self, tokens: List[str]) -> List[str]:
        """Process tokens with filtering and lemmatization."""
        processed = []
        
        # Get POS tags if lemmatizing
        if self.lemmatize:
            try:
                tagged = pos_tag(tokens)
            except LookupError:
                tagged = [(token, None) for token in tokens]
        else:
            tagged = [(token, None) for token in tokens]
        
        for token, pos in tagged:
            # Remove punctuation
            if self.remove_punctuation and token in self.punctuation:
                continue
            
            # Remove stopwords
            if self.remove_stopwords and token.lower() in self.stop_words:
                continue
            
            # Lemmatize
            if self.lemmatize and pos:
                try:
                    token = self._lemmatize_with_pos(token, pos)
                except LookupError:
                    pass
            
            processed.append(token)
        
        return processed
    
    def _lemmatize_with_pos(self, token: str, pos_tag: str) -> str:
        """Lemmatize token based on POS tag."""
        # Map POS tag to WordNet format
        if pos_tag.startswith('V'):  # Verb
            pos = 'v'
        elif pos_tag.startswith('J'):  # Adjective
            pos = 'a'
        elif pos_tag.startswith('R'):  # Adverb
            pos = 'r'
        else:  # Noun (default)
            pos = 'n'
        
        return self.lemmatizer.lemmatize(token, pos)
    
    def clean_batch(self, texts: List[str], show_progress: bool = False) -> List[str]:
        """
        Clean a batch of texts.
        
        Args:
            texts: List of text strings
            show_progress: Show progress bar (requires tqdm)
            
        Returns:
            List of cleaned texts
        """
        if show_progress:
            try:
                from tqdm import tqdm
                return [self.clean(text) for text in tqdm(texts, desc="Cleaning texts")]
            except ImportError:
                pass
        
        return [self.clean(text) for text in texts]


def create_cleaning_pipeline(mode: str = "minimal") -> TextCleaner:
    """
    Create a predefined text cleaning pipeline.
    
    Args:
        mode: Cleaning mode
            - "minimal": Minimal cleaning for transformer models
            - "standard": Standard cleaning for traditional ML
            - "aggressive": Aggressive cleaning with all options
    
    Returns:
        Configured TextCleaner instance
    """
    if mode == "minimal":
        # Minimal cleaning for pre-trained transformers
        return TextCleaner(
            lowercase=True,
            remove_urls=True,
            remove_emails=True,
            remove_numbers=False,
            expand_contractions=False,
            remove_punctuation=False,
            remove_stopwords=False,
            lemmatize=False,
        )
    
    elif mode == "standard":
        # Standard cleaning for traditional ML models
        return TextCleaner(
            lowercase=True,
            remove_urls=True,
            remove_emails=True,
            remove_numbers=False,
            expand_contractions=True,
            remove_punctuation=False,
            remove_stopwords=False,
            lemmatize=True,
        )
    
    elif mode == "aggressive":
        # Aggressive cleaning with all options
        return TextCleaner(
            lowercase=True,
            remove_urls=True,
            remove_emails=True,
            remove_numbers=True,
            expand_contractions=True,
            remove_punctuation=True,
            remove_stopwords=True,
            lemmatize=True,
        )
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose from 'minimal', 'standard', or 'aggressive'")
