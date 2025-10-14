import pandas as pd

# Load the data
df = pd.read_csv('training_data.csv')

print('Current Distribution:')
print(df['sentiment_label'].value_counts())
print('\nPercentage:')
print(df['sentiment_label'].value_counts(normalize=True) * 100)

print('\nSample ambiguous reviews:')
ambiguous_samples = df[df['sentiment_label'] == 'ambiguous']['feedback_text'].head(10)
for i, text in enumerate(ambiguous_samples, 1):
    print(f'{i}. {text}')

print('\nSample positive reviews:')
positive_samples = df[df['sentiment_label'] == 'positive']['feedback_text'].head(5)
for i, text in enumerate(positive_samples, 1):
    print(f'{i}. {text}')
