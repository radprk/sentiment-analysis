"""
Main inference pipeline for sentiment analysis
Orchestrates all components: preprocessing, sentiment classification, topic extraction, and ambiguity detection
"""

import os
from typing import Dict, Any, Optional
from .preprocessor import TextPreprocessor
from .sentiment_classifier import SentimentClassifier
from .topic_extractor import TopicExtractor
from .ambiguity_detector import AmbiguityDetector

class FeedbackAnalyzer:
    """
    Main pipeline that orchestrates all components
    
    Methods:
    - analyze(feedback_text: str, rating: int) -> dict
        Returns: {
            'sentiment': str,
            'confidence': float,
            'sentiment_probabilities': dict,
            'topics': list[dict],
            'keywords': list[str],
            'needs_review': bool,
            'review_reasons': list[str],
            'metadata': {
                'word_count': int,
                'has_negation': bool,
                'processed_text': str
            }
        }
    """
    
    def __init__(self, models_path: str = "models"):
        """
        Initialize the feedback analyzer
        
        Args:
            models_path: Path to directory containing trained models
        """
        self.models_path = models_path
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.sentiment_classifier = SentimentClassifier()
        self.topic_extractor = TopicExtractor()
        self.ambiguity_detector = AmbiguityDetector()
        
        # Model loading status
        self.models_loaded = False
    
    def load_models(self, models_path: Optional[str] = None) -> bool:
        """
        Load trained models from disk
        
        Args:
            models_path: Optional path to models directory
            
        Returns:
            True if models loaded successfully, False otherwise
        """
        if models_path:
            self.models_path = models_path
        
        try:
            if os.path.exists(self.models_path):
                self.sentiment_classifier.load_model(self.models_path)
                self.models_loaded = True
                print("Models loaded successfully")
                return True
            else:
                print(f"Models directory not found: {self.models_path}")
                return False
        except Exception as e:
            print(f"Error loading models: {e}")
            return False
    
    def analyze(self, feedback_text: str, rating: Optional[int] = None) -> Dict[str, Any]:
        """
        Analyze feedback text for sentiment, topics, and ambiguity
        
        Args:
            feedback_text: The feedback text to analyze
            rating: Optional user rating (1-5)
            
        Returns:
            Dictionary containing complete analysis results
        """
        if not feedback_text or not isinstance(feedback_text, str):
            return self._get_empty_result("Empty or invalid input")
        
        # Step 1: Preprocess text
        preprocessed_features = self.preprocessor.extract_features(feedback_text)
        cleaned_text = preprocessed_features['cleaned_text']
        
        if not cleaned_text.strip():
            return self._get_empty_result("No meaningful content after preprocessing")
        
        # Step 2: Sentiment classification
        if self.models_loaded:
            sentiment_result = self.sentiment_classifier.predict(cleaned_text)
        else:
            # Fallback to rule-based sentiment if models not loaded
            sentiment_result = self._rule_based_sentiment(cleaned_text)
        
        # Step 3: Topic extraction
        topic_analysis = self.topic_extractor.analyze_text_topics(feedback_text)
        topics = topic_analysis['keyword_topics']
        keywords = topic_analysis['keywords']
        
        # Step 4: Ambiguity detection
        ambiguity_result = self.ambiguity_detector.detect(sentiment_result, feedback_text, rating)
        
        # Step 5: Compile results
        result = {
            'sentiment': sentiment_result['sentiment'],
            'confidence': sentiment_result['confidence'],
            'sentiment_probabilities': sentiment_result['probabilities'],
            'topics': topics,
            'keywords': keywords,
            'needs_review': ambiguity_result['needs_review'],
            'review_reasons': ambiguity_result['reasons'],
            'review_explanation': ambiguity_result['explanation'],
            'metadata': {
                'word_count': preprocessed_features['word_count'],
                'has_negation': preprocessed_features['has_negation'],
                'processed_text': cleaned_text,
                'has_multiple_exclamation': preprocessed_features['has_multiple_exclamation'],
                'has_multiple_question': preprocessed_features['has_multiple_question'],
                'caps_ratio': preprocessed_features['caps_ratio'],
                'rating': rating
            }
        }
        
        return result
    
    def analyze_batch(self, feedback_data: list) -> list:
        """
        Analyze multiple feedback entries
        
        Args:
            feedback_data: List of dictionaries with 'text' and optional 'rating' keys
            
        Returns:
            List of analysis results
        """
        results = []
        
        for item in feedback_data:
            if isinstance(item, dict):
                text = item.get('text', '')
                rating = item.get('rating', None)
            elif isinstance(item, str):
                text = item
                rating = None
            else:
                text = str(item)
                rating = None
            
            result = self.analyze(text, rating)
            results.append(result)
        
        return results
    
    def _get_empty_result(self, reason: str) -> Dict[str, Any]:
        """Return empty result for invalid inputs"""
        return {
            'sentiment': 'neutral',
            'confidence': 0.0,
            'sentiment_probabilities': {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34},
            'topics': [],
            'keywords': [],
            'needs_review': True,
            'review_reasons': ['invalid_input'],
            'review_explanation': reason,
            'metadata': {
                'word_count': 0,
                'has_negation': False,
                'processed_text': '',
                'has_multiple_exclamation': False,
                'has_multiple_question': False,
                'caps_ratio': 0.0,
                'rating': None
            }
        }
    
    def _rule_based_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Fallback rule-based sentiment analysis when models are not loaded
        
        Args:
            text: Preprocessed text
            
        Returns:
            Sentiment analysis result
        """
        if not text:
            return {
                'sentiment': 'neutral',
                'confidence': 0.33,
                'probabilities': {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
            }
        
        # Simple keyword-based sentiment
        positive_words = {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 
            'love', 'perfect', 'awesome', 'brilliant', 'outstanding', 'superb'
        }
        
        negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'disappointed',
            'frustrated', 'annoying', 'pathetic', 'useless', 'broken'
        }
        
        words = text.lower().split()
        
        positive_count = sum(1 for word in words if word in positive_words)
        negative_count = sum(1 for word in words if word in negative_words)
        
        if positive_count > negative_count:
            sentiment = 'positive'
            confidence = min(0.7, 0.5 + (positive_count - negative_count) * 0.1)
        elif negative_count > positive_count:
            sentiment = 'negative'
            confidence = min(0.7, 0.5 + (negative_count - positive_count) * 0.1)
        else:
            sentiment = 'neutral'
            confidence = 0.5
        
        # Create probability distribution
        if sentiment == 'positive':
            probabilities = {
                'positive': confidence,
                'negative': (1 - confidence) * 0.3,
                'neutral': (1 - confidence) * 0.7
            }
        elif sentiment == 'negative':
            probabilities = {
                'positive': (1 - confidence) * 0.3,
                'negative': confidence,
                'neutral': (1 - confidence) * 0.7
            }
        else:
            probabilities = {
                'positive': (1 - confidence) * 0.3,
                'negative': (1 - confidence) * 0.3,
                'neutral': confidence
            }
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'probabilities': probabilities
        }
    
    def get_analysis_summary(self, results: list) -> Dict[str, Any]:
        """
        Get summary statistics from batch analysis results
        
        Args:
            results: List of analysis results
            
        Returns:
            Summary statistics
        """
        if not results:
            return {}
        
        total_count = len(results)
        sentiment_counts = {}
        topic_counts = {}
        review_needed_count = 0
        confidence_scores = []
        
        for result in results:
            # Sentiment distribution
            sentiment = result.get('sentiment', 'unknown')
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
            
            # Topic distribution
            topics = result.get('topics', [])
            for topic_info in topics:
                topic = topic_info.get('topic', 'unknown')
                topic_counts[topic] = topic_counts.get(topic, 0) + 1
            
            # Review needed count
            if result.get('needs_review', False):
                review_needed_count += 1
            
            # Confidence scores
            confidence = result.get('confidence', 0)
            confidence_scores.append(confidence)
        
        # Calculate average confidence
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        
        return {
            'total_feedback': total_count,
            'sentiment_distribution': sentiment_counts,
            'topic_frequency': topic_counts,
            'review_needed_count': review_needed_count,
            'review_needed_percentage': (review_needed_count / total_count) * 100,
            'average_confidence': avg_confidence
        }
    
    def is_ready(self) -> bool:
        """
        Check if the analyzer is ready for use
        
        Returns:
            True if models are loaded and ready
        """
        return self.models_loaded
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models
        
        Returns:
            Dictionary containing model information
        """
        if not self.models_loaded:
            return {'status': 'not_loaded', 'message': 'No models loaded'}
        
        return {
            'status': 'loaded',
            'models_path': self.models_path,
            'sentiment_classes': self.sentiment_classifier.classes_.tolist() if self.sentiment_classifier.classes_ is not None else [],
            'available_topics': self.topic_extractor.get_all_topics()
        }
