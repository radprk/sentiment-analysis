"""
SVM-based sentiment classification module
Uses TF-IDF features and SVM for sentiment analysis
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

class SentimentClassifier:
    """
    SVM-based sentiment classification with TF-IDF features
    
    Training parameters:
    - TF-IDF:
        max_features=5000
        ngram_range=(1, 2)
        min_df=2
        max_df=0.8
        sublinear_tf=True
    
    - SVM:
        kernel='linear'
        probability=True
        class_weight='balanced'
        C=1.0
    """
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8,
            sublinear_tf=True,
            lowercase=True,
            stop_words=None  # We handle stopwords in preprocessing
        )
        
        self.classifier = SVC(
            kernel='linear',
            probability=True,
            class_weight='balanced',
            C=10.0,  # Stronger regularization
            random_state=42
        )
        
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.classes_ = None
    
    def train(self, X_train: List[str], y_train: List[str]) -> Dict[str, Any]:
        """
        Train the sentiment classifier
        
        Args:
            X_train: List of training texts
            y_train: List of training labels
            
        Returns:
            Dictionary containing training metrics
        """
        print("Training sentiment classifier...")
        
        # Fit the vectorizer
        print("Fitting TF-IDF vectorizer...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        
        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        self.classes_ = self.label_encoder.classes_
        
        # Train the classifier
        print("Training SVM classifier...")
        self.classifier.fit(X_train_tfidf, y_train_encoded)
        
        self.is_trained = True
        
        # Calculate training accuracy
        train_predictions = self.classifier.predict(X_train_tfidf)
        train_accuracy = accuracy_score(y_train_encoded, train_predictions)
        
        print(f"Training completed. Training accuracy: {train_accuracy:.4f}")
        
        return {
            'training_accuracy': train_accuracy,
            'classes': self.classes_.tolist(),
            'feature_count': X_train_tfidf.shape[1],
            'sample_count': len(X_train)
        }
    
    def evaluate(self, X_test: List[str], y_test: List[str]) -> Dict[str, Any]:
        """
        Evaluate the classifier on test data
        
        Args:
            X_test: List of test texts
            y_test: List of test labels
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained before evaluation")
        
        # Transform test data
        X_test_tfidf = self.vectorizer.transform(X_test)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # Make predictions
        predictions = self.classifier.predict(X_test_tfidf)
        probabilities = self.classifier.predict_proba(X_test_tfidf)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test_encoded, predictions)
        
        # Classification report
        report = classification_report(
            y_test_encoded, 
            predictions, 
            target_names=self.classes_,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(y_test_encoded, predictions)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': predictions.tolist(),
            'probabilities': probabilities.tolist()
        }
    
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single text
        
        Args:
            text: Input text to classify
            
        Returns:
            Dictionary containing prediction results
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained before making predictions")
        
        if not text or not isinstance(text, str):
            # Return neutral prediction for empty/invalid input
            return {
                'sentiment': 'neutral',
                'confidence': 0.33,
                'probabilities': {
                    'positive': 0.33,
                    'negative': 0.33,
                    'neutral': 0.34
                }
            }
        
        # Transform text
        text_tfidf = self.vectorizer.transform([text])
        
        # Get prediction and probabilities
        prediction_encoded = self.classifier.predict(text_tfidf)[0]
        probabilities = self.classifier.predict_proba(text_tfidf)[0]
        
        # Decode prediction
        sentiment = self.label_encoder.inverse_transform([prediction_encoded])[0]
        
        # Create probability dictionary
        prob_dict = {}
        for i, class_name in enumerate(self.classes_):
            prob_dict[class_name] = float(probabilities[i])
        
        # Get confidence (max probability)
        confidence = float(max(probabilities))
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'probabilities': prob_dict
        }
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Predict sentiment for multiple texts
        
        Args:
            texts: List of input texts
            
        Returns:
            List of prediction dictionaries
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained before making predictions")
        
        if not texts:
            return []
        
        # Transform texts
        texts_tfidf = self.vectorizer.transform(texts)
        
        # Get predictions and probabilities
        predictions_encoded = self.classifier.predict(texts_tfidf)
        probabilities = self.classifier.predict_proba(texts_tfidf)
        
        results = []
        for i, (pred_encoded, probs) in enumerate(zip(predictions_encoded, probabilities)):
            # Decode prediction
            sentiment = self.label_encoder.inverse_transform([pred_encoded])[0]
            
            # Create probability dictionary
            prob_dict = {}
            for j, class_name in enumerate(self.classes_):
                prob_dict[class_name] = float(probs[j])
            
            # Get confidence
            confidence = float(max(probs))
            
            results.append({
                'sentiment': sentiment,
                'confidence': confidence,
                'probabilities': prob_dict
            })
        
        return results
    
    def save_model(self, path: str):
        """
        Save the trained model to disk
        
        Args:
            path: Directory path to save model files
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        os.makedirs(path, exist_ok=True)
        
        # Save vectorizer
        vectorizer_path = os.path.join(path, 'tfidf_vectorizer.pkl')
        joblib.dump(self.vectorizer, vectorizer_path)
        
        # Save classifier
        classifier_path = os.path.join(path, 'sentiment_model.pkl')
        joblib.dump(self.classifier, classifier_path)
        
        # Save label encoder
        encoder_path = os.path.join(path, 'label_encoder.pkl')
        joblib.dump(self.label_encoder, encoder_path)
        
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """
        Load a trained model from disk
        
        Args:
            path: Directory path containing model files
        """
        # Load vectorizer
        vectorizer_path = os.path.join(path, 'tfidf_vectorizer.pkl')
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Vectorizer not found at {vectorizer_path}")
        self.vectorizer = joblib.load(vectorizer_path)
        
        # Load classifier
        classifier_path = os.path.join(path, 'sentiment_model.pkl')
        if not os.path.exists(classifier_path):
            raise FileNotFoundError(f"Classifier not found at {classifier_path}")
        self.classifier = joblib.load(classifier_path)
        
        # Load label encoder
        encoder_path = os.path.join(path, 'label_encoder.pkl')
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Label encoder not found at {encoder_path}")
        self.label_encoder = joblib.load(encoder_path)
        
        self.classes_ = self.label_encoder.classes_
        self.is_trained = True
        
        print(f"Model loaded from {path}")
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, List[Tuple[str, float]]]:
        """
        Get feature importance for each class
        
        Args:
            top_n: Number of top features to return per class
            
        Returns:
            Dictionary with class names as keys and list of (feature, weight) tuples as values
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained before getting feature importance")
        
        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Get coefficients (for linear SVM)
        if hasattr(self.classifier, 'coef_'):
            coef = self.classifier.coef_
        else:
            raise ValueError("Feature importance only available for linear SVM")
        
        importance_dict = {}
        
        for i, class_name in enumerate(self.classes_):
            # Get coefficients for this class
            class_coef = coef[i]
            
            # Get top features (highest absolute values)
            feature_importance = list(zip(feature_names, class_coef))
            feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
            
            importance_dict[class_name] = feature_importance[:top_n]
        
        return importance_dict
