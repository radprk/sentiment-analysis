"""
Simple test script to verify the Flask API is working
"""

import requests
import json

API_BASE = 'http://localhost:5000/api'

def test_health():
    """Test health endpoint"""
    try:
        response = requests.get(f'{API_BASE}/health')
        print(f"Health check: {response.status_code} - {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Health check failed: {e}")
        return False

def test_feedback():
    """Test feedback submission"""
    try:
        data = {
            "feedback_text": "This product is absolutely amazing! I love it!",
            "rating": 5
        }
        response = requests.post(f'{API_BASE}/feedback', json=data)
        print(f"Feedback submission: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Success: {result['success']}")
            print(f"Message: {result['message']}")
            print(f"Analysis: {result['analysis']}")
            return True
        else:
            print(f"Error: {response.text}")
            return False
    except Exception as e:
        print(f"Feedback test failed: {e}")
        return False

def test_summary():
    """Test summary endpoint"""
    try:
        response = requests.get(f'{API_BASE}/admin/summary')
        print(f"Summary: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Total reviews: {data['total_reviews']}")
            print(f"Sentiment distribution: {data['sentiment_distribution']}")
            print(f"Average rating: {data['average_rating']}")
            return True
        else:
            print(f"Error: {response.text}")
            return False
    except Exception as e:
        print(f"Summary test failed: {e}")
        return False

if __name__ == '__main__':
    print("Testing Sentiment Analysis API...")
    print("=" * 50)
    
    # Test health
    health_ok = test_health()
    print()
    
    # Test feedback submission
    feedback_ok = test_feedback()
    print()
    
    # Test summary
    summary_ok = test_summary()
    print()
    
    print("=" * 50)
    print(f"Health: {'✓' if health_ok else '✗'}")
    print(f"Feedback: {'✓' if feedback_ok else '✗'}")
    print(f"Summary: {'✓' if summary_ok else '✗'}")
    
    if all([health_ok, feedback_ok, summary_ok]):
        print("\n🎉 All tests passed! API is working correctly.")
        print("You can now open frontend.html in your browser to test the full app.")
    else:
        print("\n❌ Some tests failed. Check the Flask app logs for errors.")
