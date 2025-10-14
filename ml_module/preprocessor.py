"""
Text preprocessing module for sentiment analysis
Handles cleaning, tokenization, and feature extraction
"""

import re
import string
from typing import Dict, List
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class TextPreprocessor:
    """
    Handles all text preprocessing steps:
    - Lowercase conversion
    - Remove URLs, emails
    - Handle contractions (don't → do not)
    - Tokenization
    - Remove stopwords (keep negations: not, no, never, neither, nor)
    - Lemmatization
    - Keep punctuation info (!!!, ???) as features
    """
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        # Keep negation words as they're important for sentiment
        self.negation_words = {'not', 'no', 'never', 'neither', 'nor', 'none', 'nobody', 'nothing', 'nowhere'}
        self.stop_words = self.stop_words - self.negation_words
        
        self.lemmatizer = WordNetLemmatizer()
        
        # Contractions mapping
        self.contractions = {
            "don't": "do not", "doesn't": "does not", "didn't": "did not",
            "won't": "will not", "wouldn't": "would not", "shouldn't": "should not",
            "couldn't": "could not", "can't": "cannot", "isn't": "is not",
            "aren't": "are not", "wasn't": "was not", "weren't": "were not",
            "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
            "i'm": "i am", "you're": "you are", "he's": "he is", "she's": "she is",
            "it's": "it is", "we're": "we are", "they're": "they are",
            "i've": "i have", "you've": "you have", "we've": "we have",
            "they've": "they have", "i'll": "i will", "you'll": "you will",
            "he'll": "he will", "she'll": "she will", "we'll": "we will",
            "they'll": "they will", "i'd": "i would", "you'd": "you would",
            "he'd": "he would", "she'd": "she would", "we'd": "we would",
            "they'd": "they would"
        }
    
    def _expand_contractions(self, text: str) -> str:
        """Expand contractions in text"""
        for contraction, expansion in self.contractions.items():
            text = re.sub(r'\b' + contraction + r'\b', expansion, text, flags=re.IGNORECASE)
        return text
    
    def _remove_urls_emails(self, text: str) -> str:
        """Remove URLs and email addresses"""
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        # Remove email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
        return text
    
    def _extract_punctuation_features(self, text: str) -> Dict[str, bool]:
        """Extract punctuation-based features"""
        return {
            'has_multiple_exclamation': bool(re.search(r'!{2,}', text)),
            'has_multiple_question': bool(re.search(r'\?{2,}', text)),
            'has_caps': bool(re.search(r'[A-Z]{2,}', text))
        }
    
    def _calculate_caps_ratio(self, text: str) -> float:
        """Calculate ratio of uppercase letters"""
        if not text:
            return 0.0
        uppercase_count = sum(1 for c in text if c.isupper())
        return uppercase_count / len(text)
    
    def _has_negation(self, text: str) -> bool:
        """Check if text contains negation words"""
        words = word_tokenize(text.lower())
        return any(word in self.negation_words for word in words)
    
    def preprocess(self, text: str) -> str:
        """
        Main preprocessing function
        
        Args:
            text: Input text to preprocess
            
        Returns:
            Cleaned and processed text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs and emails
        text = self._remove_urls_emails(text)
        
        # Expand contractions
        text = self._expand_contractions(text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords but keep negations
        tokens = [token for token in tokens if token not in self.stop_words]
        
        # Remove punctuation tokens but keep the text for feature extraction
        tokens = [token for token in tokens if token not in string.punctuation]
        
        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        # Join back to string
        cleaned_text = ' '.join(tokens)
        
        return cleaned_text
    
    def extract_features(self, text: str) -> Dict:
        """
        Extract additional features from text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary containing extracted features
        """
        if not text or not isinstance(text, str):
            return {
                'cleaned_text': '',
                'word_count': 0,
                'has_multiple_exclamation': False,
                'has_multiple_question': False,
                'caps_ratio': 0.0,
                'has_negation': False
            }
        
        # Clean the text
        cleaned_text = self.preprocess(text)
        
        # Extract punctuation features from original text
        punct_features = self._extract_punctuation_features(text)
        
        # Calculate word count
        word_count = len(cleaned_text.split()) if cleaned_text else 0
        
        # Calculate caps ratio
        caps_ratio = self._calculate_caps_ratio(text)
        
        # Check for negation
        has_negation = self._has_negation(text)
        
        return {
            'cleaned_text': cleaned_text,
            'word_count': word_count,
            'has_multiple_exclamation': punct_features['has_multiple_exclamation'],
            'has_multiple_question': punct_features['has_multiple_question'],
            'caps_ratio': caps_ratio,
            'has_negation': has_negation
        }
    
    def get_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """
        Extract keywords from text
        
        Args:
            text: Input text
            top_n: Number of top keywords to return
            
        Returns:
            List of keywords
        """
        if not text:
            return []
        
        # Clean the text
        cleaned_text = self.preprocess(text)
        
        if not cleaned_text:
            return []
        
        # Split into words and count frequency
        words = cleaned_text.split()
        
        # Remove very short words
        words = [word for word in words if len(word) > 2]
        
        # Count word frequency
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and return top N
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        keywords = [word for word, freq in sorted_words[:top_n]]
        
        return keywords
