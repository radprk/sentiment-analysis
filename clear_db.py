import sqlite3

def check_and_clear_db():
    conn = sqlite3.connect('sentiment_analysis.db')
    cursor = conn.cursor()
    
    # Check current data
    cursor.execute('SELECT COUNT(*) FROM reviews')
    total = cursor.fetchone()[0]
    print(f'Total reviews in database: {total}')
    
    if total > 0:
        # Check rating distribution
        cursor.execute('SELECT rating, COUNT(*) FROM reviews WHERE rating IS NOT NULL GROUP BY rating ORDER BY rating')
        rating_dist = cursor.fetchall()
        print('\nRating distribution:')
        for rating, count in rating_dist:
            print(f'  {rating} stars: {count} reviews')
        
        # Check sentiment distribution
        cursor.execute('SELECT sentiment, COUNT(*) FROM reviews GROUP BY sentiment')
        sentiment_dist = cursor.fetchall()
        print('\nSentiment distribution:')
        for sentiment, count in sentiment_dist:
            print(f'  {sentiment}: {count}')
        
        # Check average rating
        cursor.execute('SELECT AVG(rating) FROM reviews WHERE rating IS NOT NULL')
        avg_rating = cursor.fetchone()[0]
        print(f'\nCurrent average rating: {avg_rating}')
        
        # Show some sample data
        cursor.execute('SELECT feedback_text, rating, sentiment FROM reviews LIMIT 5')
        samples = cursor.fetchall()
        print('\nSample reviews:')
        for text, rating, sentiment in samples:
            print(f'  "{text[:50]}..." - Rating: {rating}, Sentiment: {sentiment}')
        
        # Clear the database
        print('\nClearing all reviews...')
        cursor.execute('DELETE FROM reviews')
        conn.commit()
        print('Database cleared successfully!')
    else:
        print('Database is already empty.')
    
    conn.close()

if __name__ == '__main__':
    check_and_clear_db()
