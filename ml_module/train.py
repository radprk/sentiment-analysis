"""
Training script for sentiment analysis models
Loads data, trains models, evaluates performance, and saves models
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any

# Add parent directory to path to import ml_module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_module.preprocessor import TextPreprocessor
from ml_module.sentiment_classifier import SentimentClassifier
from ml_module.topic_extractor import TopicExtractor

def load_data(data_path: str) -> pd.DataFrame:
    """
    Load training data from CSV file
    
    Args:
        data_path: Path to training data CSV file
        
    Returns:
        Loaded DataFrame
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Training data not found at {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples from {data_path}")
    
    # Check required columns
    required_columns = ['feedback_text', 'sentiment_label']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    return df

def preprocess_data(df: pd.DataFrame) -> tuple:
    """
    Preprocess the training data
    
    Args:
        df: Training DataFrame
        
    Returns:
        Tuple of (X_processed, y, preprocessor)
    """
    print("Preprocessing data...")
    
    preprocessor = TextPreprocessor()
    
    # Preprocess all texts
    processed_texts = []
    for text in df['feedback_text']:
        processed_text = preprocessor.preprocess(str(text))
        processed_texts.append(processed_text)
    
    X = processed_texts
    y = df['sentiment_label'].tolist()
    
    print(f"Preprocessed {len(X)} texts")
    print(f"Sentiment distribution: {pd.Series(y).value_counts().to_dict()}")
    
    return X, y, preprocessor

def train_sentiment_classifier(X_train: list, y_train: list, X_test: list, y_test: list) -> Dict[str, Any]:
    """
    Train the sentiment classifier
    
    Args:
        X_train: Training texts
        y_train: Training labels
        X_test: Test texts
        y_test: Test labels
        
    Returns:
        Training results and metrics
    """
    print("\n" + "="*50)
    print("TRAINING SENTIMENT CLASSIFIER")
    print("="*50)
    
    # Initialize classifier
    classifier = SentimentClassifier()
    
    # Train the model
    train_results = classifier.train(X_train, y_train)
    
    # Evaluate on test set
    test_results = classifier.evaluate(X_test, y_test)
    
    # Print results
    print(f"\nTraining Results:")
    print(f"Training Accuracy: {train_results['training_accuracy']:.4f}")
    print(f"Feature Count: {train_results['feature_count']}")
    print(f"Classes: {train_results['classes']}")
    
    print(f"\nTest Results:")
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    
    print(f"\nClassification Report:")
    report = test_results['classification_report']
    for class_name in report.keys():
        if isinstance(report[class_name], dict):
            metrics = report[class_name]
            print(f"{class_name}:")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1-score: {metrics['f1-score']:.4f}")
            print(f"  Support: {metrics['support']}")
    
    # Confusion Matrix
    cm = np.array(test_results['confusion_matrix'])
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return {
        'classifier': classifier,
        'train_results': train_results,
        'test_results': test_results
    }

def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path: str = None):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    # Don't show plot in headless environment
    # plt.show()

def save_models(classifier: SentimentClassifier, models_dir: str):
    """
    Save trained models to disk
    
    Args:
        classifier: Trained sentiment classifier
        models_dir: Directory to save models
    """
    print(f"\nSaving models to {models_dir}...")
    
    # Create models directory if it doesn't exist
    os.makedirs(models_dir, exist_ok=True)
    
    # Save the classifier
    classifier.save_model(models_dir)
    
    print("Models saved successfully!")

def analyze_topic_distribution(df: pd.DataFrame):
    """
    Analyze topic distribution in the training data
    
    Args:
        df: Training DataFrame
    """
    print("\n" + "="*50)
    print("TOPIC DISTRIBUTION ANALYSIS")
    print("="*50)
    
    topic_extractor = TopicExtractor()
    
    # Analyze topics for all samples
    all_topics = []
    for text in df['feedback_text']:
        topics = topic_extractor.extract_topics(str(text))
        all_topics.extend([topic['topic'] for topic in topics])
    
    # Count topic frequency
    topic_counts = pd.Series(all_topics).value_counts()
    
    print("Topic Frequency:")
    for topic, count in topic_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {topic}: {count} ({percentage:.1f}%)")
    
    # Analyze sentiment-topic relationships
    print(f"\nSentiment-Topic Analysis:")
    sentiment_topic_matrix = {}
    
    for sentiment in df['sentiment_label'].unique():
        sentiment_df = df[df['sentiment_label'] == sentiment]
        sentiment_topics = []
        
        for text in sentiment_df['feedback_text']:
            topics = topic_extractor.extract_topics(str(text))
            sentiment_topics.extend([topic['topic'] for topic in topics])
        
        topic_counts_sentiment = pd.Series(sentiment_topics).value_counts()
        sentiment_topic_matrix[sentiment] = topic_counts_sentiment
        
        print(f"\n{sentiment.upper()} sentiment topics:")
        for topic, count in topic_counts_sentiment.head(5).items():
            percentage = (count / len(sentiment_df)) * 100
            print(f"  {topic}: {count} ({percentage:.1f}%)")

def main():
    """Main training function"""
    print("Sentiment Analysis Model Training")
    print("="*50)
    
    # Configuration
    data_path = "../data/training_data.csv"
    models_dir = "../models"
    
    try:
        # Step 1: Load data
        print("Step 1: Loading training data...")
        df = load_data(data_path)
        
        # Step 2: Preprocess data
        print("\nStep 2: Preprocessing data...")
        X, y, preprocessor = preprocess_data(df)
        
        # Step 3: Split data
        print("\nStep 3: Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Step 4: Train sentiment classifier
        print("\nStep 4: Training sentiment classifier...")
        training_results = train_sentiment_classifier(X_train, y_train, X_test, y_test)
        classifier = training_results['classifier']
        
        # Step 5: Plot confusion matrix
        print("\nStep 5: Generating visualizations...")
        cm = np.array(training_results['test_results']['confusion_matrix'])
        class_names = classifier.classes_.tolist()
        
        # Create plots directory
        plots_dir = "plots"
        os.makedirs(plots_dir, exist_ok=True)
        
        plot_confusion_matrix(cm, class_names, os.path.join(plots_dir, "confusion_matrix.png"))
        
        # Step 6: Analyze topic distribution
        print("\nStep 6: Analyzing topic distribution...")
        analyze_topic_distribution(df)
        
        # Step 7: Save models
        print("\nStep 7: Saving models...")
        save_models(classifier, models_dir)
        
        # Step 8: Final summary
        print("\n" + "="*50)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*50)
        
        test_accuracy = training_results['test_results']['accuracy']
        print(f"Final Test Accuracy: {test_accuracy:.4f}")
        print(f"Models saved to: {models_dir}")
        print(f"Plots saved to: {plots_dir}")
        
        # Print some example predictions
        print(f"\nExample Predictions:")
        test_samples = X_test[:5]
        test_labels = y_test[:5]
        
        for i, (text, true_label) in enumerate(zip(test_samples, test_labels)):
            prediction = classifier.predict(text)
            print(f"\nSample {i+1}:")
            print(f"  Text: {text[:100]}...")
            print(f"  True: {true_label}")
            print(f"  Predicted: {prediction['sentiment']} (confidence: {prediction['confidence']:.3f})")
        
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\nTraining completed successfully!")
    else:
        print("\nTraining failed!")
        sys.exit(1)
