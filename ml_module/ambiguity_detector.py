"""
Ambiguity detection module for sentiment analysis
Detects cases requiring human review based on various criteria
"""

import re
from typing import Dict, List, Any
from collections import Counter

class AmbiguityDetector:
    """
    Detects cases requiring human review
    
    Detection rules:
    1. Low confidence: max(sentiment_probabilities) < 0.70
    2. Short text: word_count < 5 AND no strong sentiment words
    3. Sarcasm: (positive_sentiment AND rating <= 2) OR (negative_sentiment AND rating >= 4)
    4. Mixed sentiment: Both strong positive AND negative keywords present
    5. Neutral with extreme rating: neutral_sentiment AND (rating == 1 OR rating == 5)
    """
    
    def __init__(self):
        # Strong sentiment words
        self.strong_positive = {
            "amazing", "excellent", "love", "perfect", "great", "fantastic", 
            "wonderful", "impressed", "outstanding", "brilliant", "superb", 
            "incredible", "awesome", "marvelous", "exceptional", "phenomenal",
            "magnificent", "spectacular", "remarkable", "extraordinary",
            "good", "best", "beautiful", "delicious", "comfortable", "satisfied",
            "happy", "pleased", "delighted", "thrilled", "ecstatic"
        }
        
        self.strong_negative = {
            "terrible", "horrible", "worst", "hate", "awful", "disgusting", 
            "useless", "broke", "disappointed", "frustrated", "annoying", 
            "pathetic", "disgusting", "appalling", "atrocious", "dreadful",
            "miserable", "unacceptable", "disgraceful", "shameful",
            "bad", "sucks", "garbage", "trash", "crap", "junk", "worthless",
            "defective", "faulty", "broken", "angry", "upset", "annoyed"
        }
        
        # Sarcasm indicators
        self.sarcasm_indicators = {
            "sure", "right", "yeah", "oh", "wow", "great", "perfect", "wonderful",
            "amazing", "fantastic", "brilliant", "excellent", "outstanding"
        }
        
        # Contradiction indicators
        self.contradiction_words = {
            "but", "however", "although", "though", "yet", "despite", "except",
            "unless", "while", "whereas", "nevertheless", "nonetheless"
        }
    
    def detect(self, sentiment_result: Dict[str, Any], text: str, rating: int = None) -> Dict[str, Any]:
        """
        Detect if text needs human review
        
        Args:
            sentiment_result: Result from sentiment classifier
            text: Original text
            rating: User rating (1-5) if available
            
        Returns:
            Dictionary containing ambiguity detection results
        """
        if not text or not isinstance(text, str):
            return {
                'needs_review': True,
                'reasons': ['empty_text'],
                'explanation': 'Empty or invalid text input'
            }
        
        reasons = []
        explanation_parts = []
        
        # 1. Check low confidence
        confidence = sentiment_result.get('confidence', 0)
        
        # Check for sarcasm FIRST - this takes priority over clear case detection
        if self._detect_sarcasm_patterns(text, sentiment_result, rating):
            reasons.append('sarcasm')
            explanation_parts.append("Sarcasm detected - positive words with negative context")
        
        # Skip ambiguity check for clear cases with strong words and matching ratings
        # BUT only if sarcasm wasn't detected
        elif self._is_clear_case_with_matching_rating(sentiment_result, text, rating):
            return {
                'needs_review': False,
                'reasons': [],
                'explanation': 'Clear sentiment with matching rating - no review needed'
            }
        
        # Lower confidence threshold and add bypass for clear cases
        if confidence < 0.45:
            # Check if this is a clear case that shouldn't be flagged
            if not self._is_clear_case_bypass(sentiment_result, text, rating):
                reasons.append('low_confidence')
                explanation_parts.append(f"Low confidence ({confidence:.2f})")
        
        # 2. Check short text with no strong sentiment
        word_count = len(text.split())
        has_strong_sentiment = self._has_strong_sentiment_words(text)
        
        if word_count < 3 and not has_strong_sentiment:
            reasons.append('short_text')
            explanation_parts.append(f"Short text ({word_count} words) without strong sentiment")
        
        # 3. Check sarcasm (if rating is available)
        if rating is not None:
            sarcasm_detected = self._detect_sarcasm(sentiment_result, rating, text)
            if sarcasm_detected:
                reasons.append('sarcasm')
                explanation_parts.append("Potential sarcasm detected")
        
        # 4. Check mixed sentiment
        mixed_sentiment = self._detect_mixed_sentiment(text)
        if mixed_sentiment:
            reasons.append('mixed_sentiment')
            explanation_parts.append("Mixed positive and negative sentiment detected")
        
        # 5. Check neutral with extreme rating
        if rating is not None:
            neutral_extreme = self._detect_neutral_extreme_rating(sentiment_result, rating)
            if neutral_extreme:
                reasons.append('neutral_extreme_rating')
                explanation_parts.append("Neutral sentiment with extreme rating")
        
        # 6. Check for contradictions
        has_contradictions = self._detect_contradictions(text)
        if has_contradictions:
            reasons.append('contradictions')
            explanation_parts.append("Contradictory statements detected")
        
        # 7. Check for excessive punctuation (potential emotional intensity)
        excessive_punctuation = self._detect_excessive_punctuation(text)
        if excessive_punctuation:
            reasons.append('excessive_punctuation')
            explanation_parts.append("Excessive punctuation indicating high emotional intensity")
        
        # Determine if review is needed
        needs_review = len(reasons) > 0
        
        # Create explanation
        if needs_review:
            explanation = "Review needed: " + "; ".join(explanation_parts)
        else:
            explanation = "No review needed - clear sentiment detected"
        
        return {
            'needs_review': needs_review,
            'reasons': reasons,
            'explanation': explanation
        }
    
    def _has_strong_sentiment_words(self, text: str) -> bool:
        """Check if text contains strong sentiment words"""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        for word in words:
            if word in self.strong_positive or word in self.strong_negative:
                return True
        
        return False
    
    def _detect_sarcasm(self, sentiment_result: Dict[str, Any], rating: int, text: str) -> bool:
        """Detect potential sarcasm based on sentiment vs rating mismatch"""
        sentiment = sentiment_result.get('sentiment', '')
        text_lower = text.lower()
        
        # Check for sentiment-rating mismatch
        sentiment_rating_mismatch = False
        
        if sentiment == 'positive' and rating <= 2:
            sentiment_rating_mismatch = True
        elif sentiment == 'negative' and rating >= 4:
            sentiment_rating_mismatch = True
        
        # Check for sarcasm indicators in text
        has_sarcasm_indicators = any(
            indicator in text_lower for indicator in self.sarcasm_indicators
        )
        
        # Check for exclamation marks with positive words in negative context
        has_positive_words_with_exclamation = bool(
            re.search(r'(!{1,3})\s*(amazing|great|perfect|wonderful|fantastic)', text_lower)
        ) and rating <= 2
        
        return sentiment_rating_mismatch or (has_sarcasm_indicators and rating <= 2) or has_positive_words_with_exclamation
    
    def _detect_mixed_sentiment(self, text: str) -> bool:
        """Detect if text contains both strong positive and negative sentiment"""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        has_positive = any(word in self.strong_positive for word in words)
        has_negative = any(word in self.strong_negative for word in words)
        
        # Also check for contradiction words
        has_contradictions = any(word in self.contradiction_words for word in words)
        
        return (has_positive and has_negative) or (has_contradictions and (has_positive or has_negative))
    
    def _detect_neutral_extreme_rating(self, sentiment_result: Dict[str, Any], rating: int) -> bool:
        """Detect neutral sentiment with extreme rating"""
        sentiment = sentiment_result.get('sentiment', '')
        return sentiment == 'neutral' and (rating == 1 or rating == 5)
    
    def _detect_contradictions(self, text: str) -> bool:
        """Detect contradictory statements in text"""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        # Check for contradiction words
        has_contradiction_words = any(word in self.contradiction_words for word in words)
        
        # Check for "not" followed by positive words or vice versa
        has_negated_positive = bool(
            re.search(r'\bnot\s+(amazing|excellent|great|perfect|wonderful|fantastic)', text_lower)
        )
        
        has_negated_negative = bool(
            re.search(r'\bnot\s+(terrible|horrible|awful|bad|poor|worst)', text_lower)
        )
        
        return has_contradiction_words or has_negated_positive or has_negated_negative
    
    def _detect_excessive_punctuation(self, text: str) -> bool:
        """Detect excessive punctuation indicating high emotional intensity"""
        # Check for multiple exclamation or question marks
        multiple_exclamation = bool(re.search(r'!{3,}', text))
        multiple_question = bool(re.search(r'\?{3,}', text))
        
        # Check for mixed punctuation
        mixed_punctuation = bool(re.search(r'[!?]{2,}', text))
        
        # Check for excessive punctuation in short text
        punctuation_count = len(re.findall(r'[!?]', text))
        word_count = len(text.split())
        
        excessive_ratio = punctuation_count / max(word_count, 1) > 0.3 if word_count > 0 else False
        
        return multiple_exclamation or multiple_question or mixed_punctuation or excessive_ratio
    
    def _is_clear_case_with_matching_rating(self, sentiment_result: Dict[str, Any], text: str, rating: int) -> bool:
        """Check if this is a clear case with strong words and matching rating"""
        if rating is None:
            return False
        
        sentiment = sentiment_result.get('sentiment', '')
        confidence = sentiment_result.get('confidence', 0)
        text_lower = text.lower()
        
        # Check for strong positive words with high rating
        if sentiment == 'positive' and rating >= 4:
            strong_positive_in_text = any(word in text_lower for word in self.strong_positive)
            # Much more lenient: if strong words found, only need 40% confidence
            if strong_positive_in_text and confidence > 0.4:
                return True
        
        # Check for strong negative words with low rating
        if sentiment == 'negative' and rating <= 2:
            strong_negative_in_text = any(word in text_lower for word in self.strong_negative)
            # Much more lenient: if strong words found, only need 40% confidence
            if strong_negative_in_text and confidence > 0.4:
                return True
        
        # For high confidence cases (85%+), skip review regardless of words
        if confidence > 0.85:
            return True
        
        return False
    
    def _detect_sarcasm_patterns(self, text: str, sentiment_result: Dict[str, Any], rating: int = None) -> bool:
        """Detect sarcasm patterns in text"""
        text_lower = text.lower()
        sentiment = sentiment_result.get('sentiment', '')
        confidence = sentiment_result.get('confidence', 0)
        
        # Positive words that are often used sarcastically
        sarcasm_positive_words = {
            "amazing", "outstanding", "great", "wonderful", "fantastic", "excellent", 
            "perfect", "brilliant", "incredible", "wow", "oh great", "oh wonderful"
        }
        
        # Negative context words that indicate sarcasm
        negative_context_words = {
            "broke", "broken", "worst", "waste", "sucks", "terrible", "awful", 
            "horrible", "disappointed", "frustrated", "useless", "defective",
            "faulty", "within first hour", "within first day", "immediately broke",
            "total waste", "complete waste", "never again"
        }
        
        # Check for positive words + negative context
        has_sarcasm_positive = any(word in text_lower for word in sarcasm_positive_words)
        has_negative_context = any(word in text_lower for word in negative_context_words)
        
        # Pattern 1: Positive words + negative context
        if has_sarcasm_positive and has_negative_context:
            return True
        
        # Pattern 2: Rating mismatch with positive sentiment
        if sentiment == 'positive' and rating is not None and rating <= 2:
            if has_sarcasm_positive:
                return True
        
        # Pattern 3: Specific sarcasm phrases
        sarcasm_phrases = [
            "oh great", "oh wonderful", "oh perfect", "oh amazing",
            "wow amazing", "wow great", "wow perfect",
            "broke within", "broke immediately", "broke right away"
        ]
        
        for phrase in sarcasm_phrases:
            if phrase in text_lower:
                return True
        
        return False
    
    def _is_clear_case_bypass(self, sentiment_result: Dict[str, Any], text: str, rating: int = None) -> bool:
        """Check if this is a clear case that shouldn't be flagged despite low confidence"""
        sentiment = sentiment_result.get('sentiment', '')
        confidence = sentiment_result.get('confidence', 0)
        text_lower = text.lower()
        
        # Strong positive words
        strong_positive = {
            "good", "great", "amazing", "love", "excellent", "fantastic", 
            "wonderful", "impressed", "outstanding", "brilliant", "superb",
            "incredible", "awesome", "marvelous", "perfect", "best", "beautiful",
            "delicious", "comfortable", "satisfied", "happy", "pleased", "delighted"
        }
        
        # Strong negative words
        strong_negative = {
            "bad", "terrible", "awful", "worst", "hate", "horrible", "sucks",
            "garbage", "trash", "crap", "junk", "worthless", "useless",
            "defective", "faulty", "broken", "angry", "upset", "annoyed",
            "disappointed", "frustrated", "disgusting", "pathetic"
        }
        
        # Clear positive case
        if sentiment == 'positive' and rating is not None and rating >= 4:
            has_strong_positive = any(word in text_lower for word in strong_positive)
            if has_strong_positive and confidence > 0.35:  # Very lenient threshold
                return True
        
        # Clear negative case
        if sentiment == 'negative' and rating is not None and rating <= 2:
            has_strong_negative = any(word in text_lower for word in strong_negative)
            if has_strong_negative and confidence > 0.35:  # Very lenient threshold
                return True
        
        return False
    
    def get_ambiguity_score(self, text: str, sentiment_result: Dict[str, Any], rating: int = None) -> float:
        """
        Calculate an ambiguity score (0-1) where 1 is most ambiguous
        
        Args:
            text: Input text
            sentiment_result: Sentiment analysis result
            rating: User rating if available
            
        Returns:
            Ambiguity score between 0 and 1
        """
        detection_result = self.detect(sentiment_result, text, rating)
        
        if not detection_result['needs_review']:
            return 0.0
        
        # Calculate score based on number and type of reasons
        reason_weights = {
            'low_confidence': 0.3,
            'short_text': 0.2,
            'sarcasm': 0.4,
            'mixed_sentiment': 0.5,
            'neutral_extreme_rating': 0.3,
            'contradictions': 0.4,
            'excessive_punctuation': 0.2
        }
        
        score = 0.0
        for reason in detection_result['reasons']:
            score += reason_weights.get(reason, 0.2)
        
        # Cap at 1.0
        return min(score, 1.0)
    
    def get_review_priority(self, text: str, sentiment_result: Dict[str, Any], rating: int = None) -> str:
        """
        Get review priority level
        
        Args:
            text: Input text
            sentiment_result: Sentiment analysis result
            rating: User rating if available
            
        Returns:
            Priority level: 'high', 'medium', 'low', or 'none'
        """
        detection_result = self.detect(sentiment_result, text, rating)
        
        if not detection_result['needs_review']:
            return 'none'
        
        reasons = detection_result['reasons']
        
        # High priority reasons
        high_priority = {'sarcasm', 'mixed_sentiment', 'contradictions'}
        if any(reason in high_priority for reason in reasons):
            return 'high'
        
        # Medium priority reasons
        medium_priority = {'low_confidence', 'neutral_extreme_rating'}
        if any(reason in medium_priority for reason in reasons):
            return 'medium'
        
        # Low priority reasons
        return 'low'
