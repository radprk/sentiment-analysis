"""
Topic extraction module using keyword matching and optional LDA
Multi-label topic classification for e-commerce feedback
"""

import re
from typing import List, Dict, Any, Optional
from collections import Counter
import numpy as np
from gensim import corpora, models
from gensim.models import LdaModel
import warnings
warnings.filterwarnings('ignore')

class TopicExtractor:
    """
    Multi-label topic classification using keyword matching + optional SVM
    
    Predefined topics with keywords:
    - Product Quality: [quality, defect, broken, perfect, excellent, poor, faulty]
    - Shipping: [delivery, shipping, arrived, late, fast, package, damaged]
    - Customer Service: [support, service, help, response, representative]
    - Pricing: [price, expensive, cheap, cost, value, worth, affordable]
    - Features: [feature, function, capability, option, works]
    - Durability: [durable, sturdy, fragile, broke, last, strong, weak]
    - Design: [design, look, color, style, aesthetic, beautiful, ugly]
    - Packaging: [package, box, packaging, wrapped, sealed]
    - Usability: [easy, difficult, simple, complicated, user-friendly, intuitive]
    - Performance: [performance, fast, slow, efficient, speed, battery]
    """
    
    def __init__(self):
        # Define topics with their keywords
        self.topic_keywords = {
            "Product Quality": [
                "quality", "defect", "broken", "perfect", "excellent", "poor", "faulty", 
                "flawless", "damaged", "working", "malfunction", "defective", "superior",
                "inferior", "substandard", "premium", "cheap", "durable", "reliable"
            ],
            "Shipping": [
                "delivery", "shipping", "shipped", "arrived", "late", "fast", "package", "damaged",
                "tracking", "postal", "courier", "express", "dispatch", "transit", "logistics",
                "carrier", "mail", "shipment", "order", "received", "delivered", "quick", "slow"
            ],
            "Customer Service": [
                "support", "service", "help", "response", "representative", "staff", 
                "assistant", "agent", "team", "contact", "customer", "care", "hotline",
                "chat", "phone", "email", "complaint", "issue", "problem", "resolve",
                "customer service", "great service", "excellent service", "poor service"
            ],
            "Pricing": [
                "price", "expensive", "cheap", "cost", "value", "worth", "affordable",
                "budget", "overpriced", "deal", "discount", "money", "dollar", "costly",
                "inexpensive", "premium", "economical", "purchase", "buy", "payment"
            ],
            "Features": [
                "feature", "function", "capability", "option", "works", "button", "setting",
                "mode", "tool", "utility", "functionality", "specification", "specs",
                "technology", "innovation", "advanced", "basic", "standard", "premium"
            ],
            "Durability": [
                "durable", "sturdy", "fragile", "broke", "last", "strong", "weak", "tough",
                "solid", "lasting", "endurance", "robust", "flimsy", "breakable", "resilient",
                "long-lasting", "temporary", "permanent", "construction", "build"
            ],
            "Design": [
                "design", "look", "color", "style", "aesthetic", "beautiful", "ugly",
                "appearance", "visual", "attractive", "modern", "classic", "elegant",
                "sleek", "fashionable", "trendy", "outdated", "contemporary", "artistic"
            ],
            "Packaging": [
                "package", "box", "packaging", "wrapped", "sealed", "container", "bubble",
                "protection", "unboxing", "presentation", "material", "plastic", "cardboard",
                "foam", "padding", "secure", "damaged", "intact", "opening", "contents"
            ],
            "Usability": [
                "easy", "difficult", "simple", "complicated", "user-friendly", "intuitive",
                "confusing", "straightforward", "complex", "convenient", "practical",
                "ergonomic", "comfortable", "awkward", "smooth", "clunky", "responsive",
                "interface", "navigation", "operation"
            ],
            "Performance": [
                "performance", "fast", "slow", "efficient", "speed", "battery", "power",
                "lag", "responsive", "optimized", "processing", "memory", "storage",
                "capacity", "bandwidth", "throughput", "latency", "stability", "reliability"
            ]
        }
        
        # Create reverse mapping for faster lookup
        self.keyword_to_topics = {}
        for topic, keywords in self.topic_keywords.items():
            for keyword in keywords:
                if keyword not in self.keyword_to_topics:
                    self.keyword_to_topics[keyword] = []
                self.keyword_to_topics[keyword].append(topic)
        
        # LDA model (optional)
        self.lda_model = None
        self.dictionary = None
        self.is_lda_trained = False
    
    def extract_topics(self, text: str, min_score: float = 0.05, max_topics: int = 3) -> List[Dict[str, Any]]:
        """
        Extract topics from text using keyword matching
        
        Args:
            text: Input text to analyze
            min_score: Minimum score threshold for topic inclusion
            max_topics: Maximum number of topics to return
            
        Returns:
            List of topic dictionaries with topic name and score
        """
        if not text or not isinstance(text, str):
            return []
        
        # Convert to lowercase for matching
        text_lower = text.lower()
        
        # Calculate scores for each topic
        topic_scores = {}
        
        for topic, keywords in self.topic_keywords.items():
            score = 0
            matches = 0
            matched_keywords = []
            
            for keyword in keywords:
                # Count occurrences of keyword (including partial matches)
                keyword_count = len(re.findall(r'\b' + re.escape(keyword) + r'\b', text_lower))
                if keyword_count > 0:
                    matches += 1
                    matched_keywords.append(keyword)
                    # Weight by keyword length (longer keywords are more specific)
                    weight = len(keyword) / 10.0
                    score += keyword_count * weight
            
            # Normalize score by number of keywords in topic
            if len(keywords) > 0:
                normalized_score = score / len(keywords)
                # Boost score if multiple keywords match
                if matches > 1:
                    normalized_score *= (1 + matches * 0.1)
                
                # Debug logging (disabled for production)
                # if matches > 0:
                #     print(f"DEBUG: Topic '{topic}' matched keywords: {matched_keywords}, score: {normalized_score:.3f}")
                
                topic_scores[topic] = normalized_score
        
        # Filter by minimum score and sort
        filtered_topics = [
            {'topic': topic, 'score': score}
            for topic, score in topic_scores.items()
            if score >= min_score
        ]
        
        # Sort by score (descending) and limit results
        filtered_topics.sort(key=lambda x: x['score'], reverse=True)
        
        return filtered_topics[:max_topics]
    
    def extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """
        Extract relevant keywords from text based on topic keywords
        
        Args:
            text: Input text
            top_n: Number of keywords to return
            
        Returns:
            List of relevant keywords found in text
        """
        if not text or not isinstance(text, str):
            return []
        
        text_lower = text.lower()
        found_keywords = []
        
        # Find all topic keywords present in text
        for keyword in self.keyword_to_topics.keys():
            if re.search(r'\b' + re.escape(keyword) + r'\b', text_lower):
                found_keywords.append(keyword)
        
        # Count frequency and return top N
        keyword_counts = Counter(found_keywords)
        return [keyword for keyword, count in keyword_counts.most_common(top_n)]
    
    def get_topic_keywords(self, topic: str) -> List[str]:
        """
        Get keywords for a specific topic
        
        Args:
            topic: Topic name
            
        Returns:
            List of keywords for the topic
        """
        return self.topic_keywords.get(topic, [])
    
    def get_all_topics(self) -> List[str]:
        """
        Get list of all available topics
        
        Returns:
            List of topic names
        """
        return list(self.topic_keywords.keys())
    
    def train_lda(self, corpus: List[str], num_topics: int = 10, passes: int = 10) -> Dict[str, Any]:
        """
        Train LDA model for topic discovery (optional)
        
        Args:
            corpus: List of documents
            num_topics: Number of topics to discover
            passes: Number of passes through the corpus
            
        Returns:
            Dictionary containing LDA model information
        """
        if not corpus:
            raise ValueError("Corpus cannot be empty")
        
        print(f"Training LDA model with {num_topics} topics...")
        
        # Tokenize documents
        tokenized_docs = []
        for doc in corpus:
            if doc and isinstance(doc, str):
                # Simple tokenization (you might want to use your preprocessor here)
                tokens = re.findall(r'\b\w+\b', doc.lower())
                tokenized_docs.append(tokens)
        
        if not tokenized_docs:
            raise ValueError("No valid documents found in corpus")
        
        # Create dictionary
        self.dictionary = corpora.Dictionary(tokenized_docs)
        
        # Filter extremes
        self.dictionary.filter_extremes(no_below=2, no_above=0.8)
        
        # Create corpus
        corpus_bow = [self.dictionary.doc2bow(doc) for doc in tokenized_docs]
        
        # Train LDA model
        self.lda_model = LdaModel(
            corpus=corpus_bow,
            id2word=self.dictionary,
            num_topics=num_topics,
            passes=passes,
            random_state=42
        )
        
        self.is_lda_trained = True
        
        # Get topic information
        topics_info = []
        for idx, topic in self.lda_model.print_topics(-1):
            topics_info.append({
                'topic_id': idx,
                'words': topic
            })
        
        return {
            'num_topics': num_topics,
            'vocabulary_size': len(self.dictionary),
            'corpus_size': len(corpus_bow),
            'topics': topics_info
        }
    
    def predict_lda_topics(self, text: str, top_n: int = 3) -> List[Dict[str, Any]]:
        """
        Predict topics using trained LDA model
        
        Args:
            text: Input text
            top_n: Number of top topics to return
            
        Returns:
            List of topic predictions with probabilities
        """
        if not self.is_lda_trained:
            raise ValueError("LDA model must be trained before making predictions")
        
        if not text or not isinstance(text, str):
            return []
        
        # Tokenize text
        tokens = re.findall(r'\b\w+\b', text.lower())
        
        # Convert to bag of words
        bow = self.dictionary.doc2bow(tokens)
        
        # Get topic probabilities
        topic_probs = self.lda_model[bow]
        
        # Sort by probability and return top N
        topic_probs.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for topic_id, prob in topic_probs[:top_n]:
            # Get topic words
            topic_words = self.lda_model.print_topic(topic_id)
            
            results.append({
                'topic_id': topic_id,
                'probability': float(prob),
                'words': topic_words
            })
        
        return results
    
    def save_lda_model(self, path: str):
        """
        Save trained LDA model to disk
        
        Args:
            path: Directory path to save model files
        """
        if not self.is_lda_trained:
            raise ValueError("Cannot save untrained LDA model")
        
        import os
        os.makedirs(path, exist_ok=True)
        
        # Save LDA model
        lda_path = os.path.join(path, 'lda_model.pkl')
        self.lda_model.save(lda_path)
        
        # Save dictionary
        dict_path = os.path.join(path, 'lda_dictionary.pkl')
        self.dictionary.save(dict_path)
        
        print(f"LDA model saved to {path}")
    
    def load_lda_model(self, path: str):
        """
        Load trained LDA model from disk
        
        Args:
            path: Directory path containing model files
        """
        import os
        
        # Load LDA model
        lda_path = os.path.join(path, 'lda_model.pkl')
        if not os.path.exists(lda_path):
            raise FileNotFoundError(f"LDA model not found at {lda_path}")
        self.lda_model = LdaModel.load(lda_path)
        
        # Load dictionary
        dict_path = os.path.join(path, 'lda_dictionary.pkl')
        if not os.path.exists(dict_path):
            raise FileNotFoundError(f"LDA dictionary not found at {dict_path}")
        self.dictionary = corpora.Dictionary.load(dict_path)
        
        self.is_lda_trained = True
        print(f"LDA model loaded from {path}")
    
    def analyze_text_topics(self, text: str, use_lda: bool = False) -> Dict[str, Any]:
        """
        Comprehensive topic analysis combining keyword matching and optional LDA
        
        Args:
            text: Input text to analyze
            use_lda: Whether to use LDA model if available
            
        Returns:
            Dictionary containing topic analysis results
        """
        results = {
            'keyword_topics': self.extract_topics(text),
            'keywords': self.extract_keywords(text),
            'lda_topics': []
        }
        
        if use_lda and self.is_lda_trained:
            try:
                results['lda_topics'] = self.predict_lda_topics(text)
            except Exception as e:
                print(f"LDA prediction failed: {e}")
                results['lda_topics'] = []
        
        return results
