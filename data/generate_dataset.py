"""
Generate synthetic training dataset for sentiment analysis
Creates 2500 samples with realistic e-commerce feedback
"""

import pandas as pd
import random
import re
from typing import List, Dict, Any

# Predefined topics with keywords
TOPICS = {
    "Product Quality": ["quality", "defect", "broken", "perfect", "excellent", "poor", "faulty", "flawless", "damaged", "working", "malfunction"],
    "Shipping": ["delivery", "shipping", "arrived", "late", "fast", "package", "damaged", "tracking", "postal", "courier", "express"],
    "Customer Service": ["support", "service", "help", "response", "representative", "staff", "assistant", "agent", "team", "contact"],
    "Pricing": ["price", "expensive", "cheap", "cost", "value", "worth", "affordable", "budget", "overpriced", "deal", "discount"],
    "Features": ["feature", "function", "capability", "option", "works", "button", "setting", "mode", "tool", "utility"],
    "Durability": ["durable", "sturdy", "fragile", "broke", "last", "strong", "weak", "tough", "solid", "lasting", "endurance"],
    "Design": ["design", "look", "color", "style", "aesthetic", "beautiful", "ugly", "appearance", "visual", "attractive", "modern"],
    "Packaging": ["package", "box", "packaging", "wrapped", "sealed", "container", "bubble", "protection", "unboxing"],
    "Usability": ["easy", "difficult", "simple", "complicated", "user-friendly", "intuitive", "confusing", "straightforward", "complex"],
    "Performance": ["performance", "fast", "slow", "efficient", "speed", "battery", "power", "lag", "responsive", "optimized"]
}

# Strong sentiment words
STRONG_POSITIVE = ["amazing", "excellent", "love", "perfect", "great", "fantastic", "wonderful", "impressed", "outstanding", "brilliant", "superb", "incredible"]
STRONG_NEGATIVE = ["terrible", "horrible", "worst", "hate", "awful", "disgusting", "useless", "broke", "disappointed", "frustrated", "annoying", "pathetic"]

# Product categories for variety
PRODUCTS = [
    "phone", "laptop", "headphones", "tablet", "watch", "camera", "speaker", "keyboard", "mouse", "monitor",
    "bottle", "cup", "mug", "plate", "bowl", "utensil", "container", "bag", "backpack", "wallet",
    "shirt", "pants", "shoes", "jacket", "hat", "gloves", "scarf", "belt", "socks", "underwear",
    "book", "notebook", "pen", "pencil", "marker", "eraser", "calculator", "ruler", "stapler", "folder"
]

def generate_positive_samples(count: int) -> List[Dict[str, Any]]:
    """Generate positive sentiment samples"""
    samples = []
    
    positive_templates = [
        "This product is absolutely amazing! I love it!",
        "This {product} is fantastic! Best purchase ever!",
        "Absolutely incredible quality! Exceeded all expectations!",
        "I am so impressed with this {product}! Perfect!",
        "This is the best {product} I have ever bought!",
        "Outstanding quality! I absolutely love it!",
        "This {product} is phenomenal! Highly recommend!",
        "Amazing {feature}! This product is incredible!",
        "I love this {product}! It's absolutely perfect!",
        "This {product} is wonderful! Exceeded my expectations!",
        "Fantastic quality! I am so happy with this purchase!",
        "This {product} is brilliant! I love everything about it!",
        "Outstanding {product}! This is exactly what I wanted!",
        "I am thrilled with this {product}! Amazing quality!",
        "This {product} is superb! I couldn't be happier!",
        "Perfect {product}! I love it so much!",
        "This {product} is excellent! Best money I ever spent!",
        "Incredible {feature}! This product is outstanding!",
        "I adore this {product}! It's absolutely fantastic!",
        "This {product} is marvelous! I am so impressed!",
        "Wonderful quality! This {product} is perfect!",
        "This {product} is spectacular! I love it completely!",
        "Amazing {product}! This is the best thing ever!",
        "I am delighted with this {product}! Outstanding!",
        "This {product} is magnificent! I love it so much!",
        "Exceptional quality! This {product} is incredible!",
        "This {product} is remarkable! I am so happy!",
        "I love this {product}! It's absolutely wonderful!",
        "This {product} is extraordinary! Perfect quality!",
        "I am amazed by this {product}! It's fantastic!",
        "The shipping was super fast and the product quality was excellent. Great customer service too!",
        "Fast shipping, excellent quality, and amazing customer service!",
        "Great product quality, fast delivery, and wonderful customer support!",
        "Excellent quality, quick shipping, and fantastic customer service!",
        "Outstanding product quality, fast shipping, and great customer service!",
        "Amazing quality, super fast shipping, and excellent customer support!",
        "Perfect product quality, quick delivery, and wonderful customer service!",
        "Fantastic quality, fast shipping, and great customer support!",
        "Incredible product quality, speedy delivery, and amazing customer service!",
        "Superb quality, quick shipping, and excellent customer support!",
        "Wonderful product quality, fast delivery, and great customer service!",
        "Outstanding quality, quick shipping, and fantastic customer support!",
        "Excellent product quality, fast delivery, and amazing customer service!"
    ]
    
    adjectives = ["sleek", "modern", "elegant", "beautiful", "sturdy", "reliable", "efficient", "powerful", "comfortable", "durable"]
    features = ["battery life", "design", "performance", "quality", "features", "usability", "speed", "clarity", "comfort", "durability"]
    
    for _ in range(count):
        template = random.choice(positive_templates)
        product = random.choice(PRODUCTS)
        feature = random.choice(features)
        adjective = random.choice(adjectives)
        
        text = template.format(product=product, feature=feature, adjective=adjective)
        rating = random.choices([4, 5], weights=[30, 70])[0]  # Favor 5-star ratings
        
        # Determine topics
        topics = []
        for topic, keywords in TOPICS.items():
            if any(keyword in text.lower() for keyword in keywords):
                topics.append(topic)
        
        # Ensure at least one topic
        if not topics:
            topics = [random.choice(list(TOPICS.keys()))]
        
        samples.append({
            "feedback_text": text,
            "rating": rating,
            "sentiment_label": "positive",
            "topics": topics[:3],  # Max 3 topics
            "is_ambiguous": False,
            "ambiguity_reason": ""
        })
    
    return samples

def generate_negative_samples(count: int) -> List[Dict[str, Any]]:
    """Generate negative sentiment samples"""
    samples = []
    
    negative_templates = [
        "This product is the worst! I hate it!",
        "This {product} is absolutely terrible! Complete waste!",
        "I hate this {product}! It's awful!",
        "This {product} is horrible! Worst purchase ever!",
        "Terrible quality! I am so disappointed!",
        "This {product} is disgusting! I hate everything about it!",
        "Awful {product}! This is the worst thing ever!",
        "I despise this {product}! It's terrible!",
        "This {product} is pathetic! Complete failure!",
        "Horrible quality! I am extremely disappointed!",
        "This {product} is appalling! I hate it so much!",
        "Terrible {feature}! This product is awful!",
        "I loathe this {product}! It's horrible!",
        "This {product} is dreadful! Worst money I ever spent!",
        "Disgusting quality! This {product} is terrible!",
        "This {product} is atrocious! I hate it completely!",
        "I detest this {product}! It's absolutely awful!",
        "This {product} is repulsive! Terrible quality!",
        "Horrible {product}! I am so frustrated!",
        "This {product} is abysmal! I hate it so much!",
        "Terrible experience! This {product} is awful!",
        "I abhor this {product}! It's disgusting!",
        "This {product} is revolting! Worst purchase ever!",
        "Awful quality! This {product} is horrible!",
        "This {product} is nauseating! I hate it!",
        "I can't stand this {product}! It's terrible!",
        "This {product} is sickening! Awful quality!",
        "Disgusting {product}! I am so angry!",
        "This {product} is repugnant! I hate it!",
        "Terrible {product}! This is the worst thing ever!",
        "This {product} sucks! I hate it!",
        "This {product} is garbage! Terrible quality!",
        "This {product} is trash! I hate it!",
        "This {product} is crap! Awful quality!",
        "This {product} is junk! I hate it!",
        "This {product} is worthless! Terrible!",
        "This {product} is useless! I hate it!",
        "This {product} is broken! Terrible quality!",
        "This {product} is defective! I hate it!",
        "This {product} is faulty! Terrible!",
        "Oh great, it broke already! Amazing quality!",
        "Oh wonderful, it's broken! Fantastic!",
        "Oh perfect, it doesn't work! Excellent!",
        "Oh brilliant, it's defective! Outstanding!",
        "Oh marvelous, it's faulty! Incredible!",
        "Oh superb, it's broken! Wonderful!",
        "Oh fantastic, it doesn't work! Amazing!",
        "Oh excellent, it's defective! Perfect!",
        "Oh outstanding, it's faulty! Brilliant!",
        "Oh incredible, it's broken! Marvelous!"
    ]
    
    features = ["battery life", "design", "performance", "quality", "features", "usability", "speed", "clarity", "comfort", "durability", "sipper", "handle", "button"]
    
    for _ in range(count):
        template = random.choice(negative_templates)
        product = random.choice(PRODUCTS)
        feature = random.choice(features)
        
        text = template.format(product=product, feature=feature)
        rating = random.choices([1, 2], weights=[60, 40])[0]  # Favor 1-star ratings
        
        # Determine topics
        topics = []
        for topic, keywords in TOPICS.items():
            if any(keyword in text.lower() for keyword in keywords):
                topics.append(topic)
        
        # Ensure at least one topic
        if not topics:
            topics = [random.choice(list(TOPICS.keys()))]
        
        samples.append({
            "feedback_text": text,
            "rating": rating,
            "sentiment_label": "negative",
            "topics": topics[:3],  # Max 3 topics
            "is_ambiguous": False,
            "ambiguity_reason": ""
        })
    
    return samples

def generate_neutral_samples(count: int) -> List[Dict[str, Any]]:
    """Generate neutral sentiment samples"""
    samples = []
    
    neutral_templates = [
        "Delivered on time as expected",
        "Product arrived as described",
        "Standard quality for the price point",
        "Meets basic requirements adequately",
        "Average performance, nothing exceptional",
        "Product functions as intended",
        "Decent quality for the cost",
        "Works fine, no major issues",
        "Standard delivery and packaging",
        "Product matches the description",
        "Average build quality, functional",
        "Meets expectations for the price",
        "Standard product, works as advertised",
        "Decent value for money spent",
        "Product performs adequately",
        "Standard quality, no surprises",
        "Meets basic needs effectively",
        "Average product, does the job",
        "Standard performance, reliable",
        "Product works as expected",
        "Decent quality, functional design",
        "Standard delivery, on time",
        "Product meets specifications",
        "Average build, works fine",
        "Standard quality, no complaints",
        "Meets requirements adequately",
        "Product functions normally",
        "Standard performance, acceptable",
        "Decent value, works as intended",
        "Average quality, meets needs"
    ]
    
    features = ["battery life", "design", "performance", "quality", "features", "usability", "speed", "clarity", "comfort", "durability"]
    
    for _ in range(count):
        template = random.choice(neutral_templates)
        product = random.choice(PRODUCTS)
        feature = random.choice(features)
        
        text = template.format(product=product, feature=feature)
        rating = 3  # Neutral ratings are typically 3 stars
        
        # Determine topics
        topics = []
        for topic, keywords in TOPICS.items():
            if any(keyword in text.lower() for keyword in keywords):
                topics.append(topic)
        
        # Ensure at least one topic
        if not topics:
            topics = [random.choice(list(TOPICS.keys()))]
        
        samples.append({
            "feedback_text": text,
            "rating": rating,
            "sentiment_label": "neutral",
            "topics": topics[:3],  # Max 3 topics
            "is_ambiguous": False,
            "ambiguity_reason": ""
        })
    
    return samples

def generate_ambiguous_samples(count: int) -> List[Dict[str, Any]]:
    """Generate ambiguous sentiment samples"""
    samples = []
    
    # Mixed sentiment examples - MUST have clear positive AND negative
    mixed_templates = [
        "Amazing battery life but terrible camera quality",
        "Love the design but hate the performance", 
        "Excellent build quality but awful customer service",
        "Fantastic features but terrible durability",
        "Great price but horrible shipping experience",
        "Wonderful design but poor functionality",
        "Outstanding quality but terrible packaging",
        "Perfect size but awful color options",
        "Excellent performance but terrible user interface",
        "Great value but horrible return policy",
        "Amazing speed but terrible reliability",
        "Love the style but hate the comfort",
        "Fantastic materials but poor construction",
        "Excellent features but terrible battery life",
        "Great design but awful customer support",
        "Wonderful quality but terrible delivery",
        "Outstanding performance but horrible noise",
        "Perfect fit but terrible durability",
        "Excellent value but awful quality control",
        "Great functionality but terrible aesthetics",
        "Incredible quality but horrible customer service",
        "Perfect design but terrible build quality",
        "Amazing features but awful performance",
        "Excellent value but terrible shipping",
        "Great product but horrible packaging",
        "Outstanding design but terrible functionality",
        "Fantastic quality but awful durability",
        "Perfect size but terrible materials",
        "Excellent performance but horrible noise",
        "Great value but terrible customer support"
    ]
    
    # Only use mixed sentiment for ambiguous samples
    for i in range(count):
        text = random.choice(mixed_templates)
        rating = 3  # Mixed sentiment typically gets neutral rating
        reason = "mixed_sentiment"
        
        # Determine topics
        topics = []
        for topic, keywords in TOPICS.items():
            if any(keyword in text.lower() for keyword in keywords):
                topics.append(topic)
        
        # Ensure at least one topic
        if not topics:
            topics = [random.choice(list(TOPICS.keys()))]
        
        samples.append({
            "feedback_text": text,
            "rating": rating,
            "sentiment_label": "ambiguous",
            "topics": topics[:3],  # Max 3 topics
            "is_ambiguous": True,
            "ambiguity_reason": reason
        })
    
    return samples

def main():
    """Generate the complete dataset"""
    print("Generating synthetic training dataset...")
    
    # Generate samples according to CORRECTED distribution
    positive_samples = generate_positive_samples(1200)  # 48%
    negative_samples = generate_negative_samples(1000)  # 40%
    neutral_samples = generate_neutral_samples(250)     # 10%
    ambiguous_samples = generate_ambiguous_samples(50)  # 2%
    
    # Combine all samples
    all_samples = positive_samples + negative_samples + neutral_samples + ambiguous_samples
    
    # Shuffle the dataset
    random.shuffle(all_samples)
    
    # Create DataFrame
    df = pd.DataFrame(all_samples)
    
    # Save to CSV
    output_path = "training_data.csv"
    df.to_csv(output_path, index=False)
    
    print(f"Dataset generated successfully!")
    print(f"Total samples: {len(df)}")
    print(f"Sentiment distribution:")
    print(df['sentiment_label'].value_counts())
    print(f"Ambiguous samples: {df['is_ambiguous'].sum()}")
    print(f"Saved to: {output_path}")
    
    # Show some examples
    print("\nSample examples:")
    for sentiment in ['positive', 'negative', 'neutral', 'ambiguous']:
        sample = df[df['sentiment_label'] == sentiment].iloc[0]
        print(f"\n{sentiment.upper()}:")
        print(f"  Text: {sample['feedback_text']}")
        print(f"  Rating: {sample['rating']}")
        print(f"  Topics: {sample['topics']}")
        if sample['is_ambiguous']:
            print(f"  Ambiguity reason: {sample['ambiguity_reason']}")

if __name__ == "__main__":
    main()
