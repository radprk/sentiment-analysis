"""
Interactive testing script for sentiment analysis
Allows immediate testing and iteration of the ML pipeline
"""

import os
import sys
import argparse
from typing import List, Dict, Any

# Add parent directory to path to import ml_module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_module.pipeline import FeedbackAnalyzer

class SentimentAnalysisTester:
    """Interactive testing interface for sentiment analysis"""
    
    def __init__(self, models_path: str = "../models"):
        """
        Initialize the tester
        
        Args:
            models_path: Path to trained models directory
        """
        self.analyzer = FeedbackAnalyzer(models_path)
        self.models_loaded = False
        
        # Predefined test cases
        self.test_cases = [
            {
                "text": "This bottle doesn't have a good sipper. It breaks easily. But I really like the colour.",
                "rating": 3,
                "description": "Mixed sentiment with contradiction"
            },
            {
                "text": "This sucks!",
                "rating": None,
                "description": "Short negative text"
            },
            {
                "text": "This phone has an amazing battery life. I am impressed.",
                "rating": 5,
                "description": "Clear positive sentiment"
            },
            {
                "text": "Oh sure, broke after 2 days. Amazing quality!",
                "rating": 5,
                "description": "Sarcasm with positive rating"
            },
            {
                "text": "OK",
                "rating": 3,
                "description": "Very short neutral text"
            },
            {
                "text": "Great! Just what I didn't need.",
                "rating": 1,
                "description": "Sarcasm with negative rating"
            },
            {
                "text": "Terrible quality, broke after one week. Very disappointed.",
                "rating": 1,
                "description": "Clear negative sentiment"
            },
            {
                "text": "It works as expected, nothing special",
                "rating": 3,
                "description": "Neutral sentiment"
            },
            {
                "text": "Fast shipping and great customer service!",
                "rating": 5,
                "description": "Positive with multiple topics"
            },
            {
                "text": "Overpriced for what you get. Poor quality.",
                "rating": 2,
                "description": "Negative with multiple topics"
            }
        ]
    
    def load_models(self) -> bool:
        """Load trained models"""
        print("Loading models...")
        self.models_loaded = self.analyzer.load_models()
        
        if self.models_loaded:
            print("✓ Models loaded successfully!")
            model_info = self.analyzer.get_model_info()
            print(f"  Available sentiment classes: {model_info['sentiment_classes']}")
            print(f"  Available topics: {len(model_info['available_topics'])}")
        else:
            print("⚠ Models not loaded - using rule-based fallback")
        
        return self.models_loaded
    
    def format_result(self, result: Dict[str, Any]) -> str:
        """Format analysis result for display"""
        output = []
        output.append("=" * 50)
        output.append("FEEDBACK ANALYSIS RESULT")
        output.append("=" * 50)
        
        # Sentiment
        sentiment = result['sentiment'].upper()
        confidence = result['confidence']
        output.append(f"SENTIMENT: {sentiment} (confidence: {confidence:.3f})")
        
        # Probabilities
        output.append("\nProbabilities:")
        for sentiment_type, prob in result['sentiment_probabilities'].items():
            output.append(f"  - {sentiment_type.capitalize()}: {prob:.1%}")
        
        # Topics
        topics = result['topics']
        if topics:
            output.append(f"\nTOPICS:")
            for i, topic_info in enumerate(topics, 1):
                topic = topic_info['topic']
                score = topic_info['score']
                output.append(f"  {i}. {topic} (score: {score:.2f})")
        else:
            output.append(f"\nTOPICS: None detected")
        
        # Keywords
        keywords = result['keywords']
        if keywords:
            output.append(f"\nKEYWORDS: {', '.join(keywords[:10])}")
        else:
            output.append(f"\nKEYWORDS: None extracted")
        
        # Review status
        needs_review = result['needs_review']
        if needs_review:
            output.append(f"\nREVIEW STATUS: ⚠ Needs review")
            output.append(f"Reasons: {', '.join(result['review_reasons'])}")
            output.append(f"Explanation: {result['review_explanation']}")
        else:
            output.append(f"\nREVIEW STATUS: ✓ No review needed")
        
        # Metadata
        metadata = result['metadata']
        output.append(f"\nMetadata:")
        output.append(f"  - Word count: {metadata['word_count']}")
        output.append(f"  - Has negation: {'Yes' if metadata['has_negation'] else 'No'}")
        output.append(f"  - Multiple exclamation: {'Yes' if metadata['has_multiple_exclamation'] else 'No'}")
        output.append(f"  - Multiple question: {'Yes' if metadata['has_multiple_question'] else 'No'}")
        output.append(f"  - Caps ratio: {metadata['caps_ratio']:.2f}")
        if metadata['rating'] is not None:
            output.append(f"  - User rating: {metadata['rating']} stars")
        
        output.append("=" * 50)
        
        return "\n".join(output)
    
    def test_single(self, text: str, rating: int = None) -> None:
        """Test a single feedback text"""
        print(f"\nInput: \"{text}\"")
        if rating is not None:
            print(f"Rating: {rating} stars")
        
        result = self.analyzer.analyze(text, rating)
        print(self.format_result(result))
    
    def run_interactive_mode(self):
        """Run interactive testing mode"""
        print("\n" + "=" * 60)
        print("INTERACTIVE SENTIMENT ANALYSIS TESTING")
        print("=" * 60)
        print("Enter feedback text to analyze (type 'quit' to exit)")
        print("Commands:")
        print("  - 'examples' - Show predefined test cases")
        print("  - 'batch' - Run batch test on all examples")
        print("  - 'quit' - Exit the program")
        print("=" * 60)
        
        while True:
            try:
                # Get feedback text
                text = input("\nEnter feedback: ").strip()
                
                if text.lower() == 'quit':
                    print("Goodbye!")
                    break
                elif text.lower() == 'examples':
                    self.show_examples()
                    continue
                elif text.lower() == 'batch':
                    self.run_batch_test()
                    continue
                elif not text:
                    print("Please enter some feedback text.")
                    continue
                
                # Get rating (optional)
                rating_input = input("Enter rating (1-5) or press Enter to skip: ").strip()
                rating = None
                if rating_input:
                    try:
                        rating = int(rating_input)
                        if rating < 1 or rating > 5:
                            print("Rating must be between 1 and 5. Skipping rating.")
                            rating = None
                    except ValueError:
                        print("Invalid rating. Skipping rating.")
                
                # Analyze
                self.test_single(text, rating)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def show_examples(self):
        """Show predefined test cases"""
        print("\n" + "=" * 60)
        print("PREDEFINED TEST CASES")
        print("=" * 60)
        
        for i, case in enumerate(self.test_cases, 1):
            print(f"\n{i}. {case['description']}")
            print(f"   Text: \"{case['text']}\"")
            if case['rating'] is not None:
                print(f"   Rating: {case['rating']} stars")
            else:
                print(f"   Rating: None")
    
    def run_batch_test(self):
        """Run batch test on all predefined examples"""
        print("\n" + "=" * 60)
        print("BATCH TESTING - ALL EXAMPLES")
        print("=" * 60)
        
        results = []
        
        for i, case in enumerate(self.test_cases, 1):
            print(f"\n--- Test Case {i}: {case['description']} ---")
            result = self.analyzer.analyze(case['text'], case['rating'])
            results.append(result)
            print(self.format_result(result))
        
        # Summary
        print("\n" + "=" * 60)
        print("BATCH TEST SUMMARY")
        print("=" * 60)
        
        summary = self.analyzer.get_analysis_summary(results)
        
        print(f"Total tests: {summary['total_feedback']}")
        print(f"Average confidence: {summary['average_confidence']:.3f}")
        print(f"Reviews needed: {summary['review_needed_count']} ({summary['review_needed_percentage']:.1f}%)")
        
        print(f"\nSentiment distribution:")
        for sentiment, count in summary['sentiment_distribution'].items():
            percentage = (count / summary['total_feedback']) * 100
            print(f"  {sentiment}: {count} ({percentage:.1f}%)")
        
        print(f"\nTopic frequency:")
        for topic, count in summary['topic_frequency'].items():
            print(f"  {topic}: {count}")
    
    def run_single_test(self, text: str, rating: int = None):
        """Run a single test and exit"""
        print("Running single test...")
        self.test_single(text, rating)

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Sentiment Analysis Testing Tool")
    parser.add_argument("--text", type=str, help="Text to analyze")
    parser.add_argument("--rating", type=int, help="Rating (1-5)")
    parser.add_argument("--batch", action="store_true", help="Run batch test on examples")
    parser.add_argument("--models", type=str, default="../models", help="Path to models directory")
    
    args = parser.parse_args()
    
    # Initialize tester
    tester = SentimentAnalysisTester(args.models)
    
    # Load models
    tester.load_models()
    
    # Run appropriate mode
    if args.batch:
        tester.run_batch_test()
    elif args.text:
        tester.run_single_test(args.text, args.rating)
    else:
        tester.run_interactive_mode()

if __name__ == "__main__":
    main()
