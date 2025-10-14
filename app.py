"""
Simple Flask API for Sentiment Analysis App
Uses SQLite database and existing ML pipeline
"""

import os
import json
import sqlite3
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from ml_module.pipeline import FeedbackAnalyzer

app = Flask(__name__, static_folder='static')
CORS(app)  # Enable CORS for frontend

# Initialize ML analyzer
analyzer = FeedbackAnalyzer()
analyzer.load_models()

# Database setup
DB_NAME = 'sentiment_analysis.db'

def init_db():
    """Initialize SQLite database with reviews table"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            feedback_text TEXT NOT NULL,
            rating INTEGER,
            sentiment TEXT NOT NULL,
            sentiment_confidence REAL NOT NULL,
            sentiment_probabilities TEXT NOT NULL,
            topics TEXT NOT NULL,
            keywords TEXT NOT NULL,
            needs_review BOOLEAN NOT NULL,
            review_reasons TEXT NOT NULL,
            explanation TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            metadata TEXT NOT NULL
        )
    ''')
    
    conn.commit()
    conn.close()
    print(f"Database initialized: {DB_NAME}")

@app.route('/')
def serve_frontend():
    """Serve the main frontend page"""
    return app.send_static_file('index.html')

def get_db_connection():
    """Get database connection"""
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    """Submit feedback and run ML analysis"""
    try:
        data = request.get_json()
        
        if not data or 'feedback_text' not in data:
            return jsonify({'success': False, 'message': 'Missing feedback_text'}), 400
        
        feedback_text = data['feedback_text'].strip()
        rating = data.get('rating')
        
        if len(feedback_text) < 3:
            return jsonify({'success': False, 'message': 'Feedback must be at least 3 characters'}), 400
        
        # Run ML analysis
        result = analyzer.analyze(feedback_text, rating)
        
        # Save to database
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO reviews (
                feedback_text, rating, sentiment, sentiment_confidence,
                sentiment_probabilities, topics, keywords, needs_review,
                review_reasons, explanation, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            feedback_text,
            rating,
            result['sentiment'],
            result['confidence'],
            json.dumps(result['sentiment_probabilities']),
            json.dumps(result['topics']),
            json.dumps(result['keywords']),
            result['needs_review'],
            json.dumps(result['review_reasons']),
            result['review_explanation'],
            json.dumps(result['metadata'])
        ))
        
        conn.commit()
        conn.close()
        
        return jsonify({
            'success': True,
            'message': 'Thank you for your feedback!',
            'analysis': {
                'sentiment': result['sentiment'],
                'confidence': result['confidence'],
                'needs_review': result['needs_review']
            }
        })
        
    except Exception as e:
        print(f"Error in submit_feedback: {e}")
        return jsonify({'success': False, 'message': 'Internal server error'}), 500

@app.route('/api/admin/summary', methods=['GET'])
def get_summary():
    """Get aggregated statistics"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Total reviews
        cursor.execute('SELECT COUNT(*) as total FROM reviews')
        total_reviews = cursor.fetchone()['total']
        
        # Sentiment distribution
        cursor.execute('''
            SELECT sentiment, COUNT(*) as count 
            FROM reviews 
            GROUP BY sentiment
        ''')
        sentiment_dist = {row['sentiment']: row['count'] for row in cursor.fetchall()}
        
        # Average rating
        cursor.execute('SELECT AVG(rating) as avg_rating FROM reviews WHERE rating IS NOT NULL')
        avg_rating = cursor.fetchone()['avg_rating'] or 0
        
        # Flagged count
        cursor.execute('SELECT COUNT(*) as flagged FROM reviews WHERE needs_review = 1')
        flagged_count = cursor.fetchone()['flagged']
        
        # Topic frequency
        cursor.execute('SELECT topics FROM reviews WHERE topics != "[]"')
        topic_counts = {}
        for row in cursor.fetchall():
            topics = json.loads(row['topics'])
            for topic_obj in topics:
                topic_name = topic_obj.get('topic', '')
                if topic_name:
                    topic_counts[topic_name] = topic_counts.get(topic_name, 0) + 1
        
        conn.close()
        
        return jsonify({
            'total_reviews': total_reviews,
            'sentiment_distribution': sentiment_dist,
            'average_rating': round(avg_rating, 2),
            'flagged_count': flagged_count,
            'topic_frequency': topic_counts
        })
        
    except Exception as e:
        print(f"Error in get_summary: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/admin/reviews', methods=['GET'])
def get_reviews():
    """Get paginated reviews with filters"""
    try:
        sentiment = request.args.get('sentiment')
        needs_review = request.args.get('needs_review')
        limit = int(request.args.get('limit', 20))
        offset = int(request.args.get('offset', 0))
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Build query with filters
        query = 'SELECT * FROM reviews WHERE 1=1'
        params = []
        
        if sentiment:
            query += ' AND sentiment = ?'
            params.append(sentiment)
        
        if needs_review is not None:
            query += ' AND needs_review = ?'
            params.append(1 if needs_review.lower() == 'true' else 0)
        
        query += ' ORDER BY created_at DESC LIMIT ? OFFSET ?'
        params.extend([limit, offset])
        
        cursor.execute(query, params)
        reviews = []
        
        for row in cursor.fetchall():
            reviews.append({
                'id': row['id'],
                'feedback_text': row['feedback_text'],
                'rating': row['rating'],
                'sentiment': row['sentiment'],
                'sentiment_confidence': row['sentiment_confidence'],
                'sentiment_probabilities': json.loads(row['sentiment_probabilities']),
                'topics': json.loads(row['topics']),
                'keywords': json.loads(row['keywords']),
                'needs_review': bool(row['needs_review']),
                'review_reasons': json.loads(row['review_reasons']),
                'explanation': row['explanation'],
                'created_at': row['created_at'],
                'metadata': json.loads(row['metadata'])
            })
        
        # Get total count for pagination
        count_query = 'SELECT COUNT(*) as total FROM reviews WHERE 1=1'
        count_params = []
        
        if sentiment:
            count_query += ' AND sentiment = ?'
            count_params.append(sentiment)
        
        if needs_review is not None:
            count_query += ' AND needs_review = ?'
            count_params.append(1 if needs_review.lower() == 'true' else 0)
        
        cursor.execute(count_query, count_params)
        total = cursor.fetchone()['total']
        
        conn.close()
        
        return jsonify({
            'reviews': reviews,
            'total': total,
            'limit': limit,
            'offset': offset
        })
        
    except Exception as e:
        print(f"Error in get_reviews: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/admin/flagged', methods=['GET'])
def get_flagged():
    """Get all flagged reviews"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM reviews 
            WHERE needs_review = 1 
            ORDER BY created_at DESC
        ''')
        
        reviews = []
        for row in cursor.fetchall():
            reviews.append({
                'id': row['id'],
                'feedback_text': row['feedback_text'],
                'rating': row['rating'],
                'sentiment': row['sentiment'],
                'sentiment_confidence': row['sentiment_confidence'],
                'sentiment_probabilities': json.loads(row['sentiment_probabilities']),
                'topics': json.loads(row['topics']),
                'keywords': json.loads(row['keywords']),
                'needs_review': bool(row['needs_review']),
                'review_reasons': json.loads(row['review_reasons']),
                'explanation': row['explanation'],
                'created_at': row['created_at'],
                'metadata': json.loads(row['metadata'])
            })
        
        conn.close()
        
        return jsonify({'reviews': reviews})
        
    except Exception as e:
        print(f"Error in get_flagged: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'Sentiment Analysis API is running'})

if __name__ == '__main__':
    # Initialize database
    init_db()
    
    print("=" * 60)
    print("Sentiment Analysis App Started")
    print("Access the app at: http://localhost:5000")
    print("API endpoints at: http://localhost:5000/api/")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
