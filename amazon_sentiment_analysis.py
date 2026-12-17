import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
data=pd.read_csv("amazon_reviews.csv")
data=data.dropna(subset=["reviewText"])
analyzer=SentimentIntensityAnalyzer()
def analyse_sentiment(review):
    scores=analyzer.polarity_scores(str(review))
    compound=scores['compound']
    if scores['compound']>=0.05:
        return 'Positive'
    elif scores['compound']<=-0.05:
        return 'Negative'
    else:
        return 'Neutral'
data['Sentiment']=data['reviewText'].apply(analyse_sentiment)
print("\nAmazon Reviews Sentiment Analysis:")
print(data[['reviewText','overall','Sentiment']].head(10))
sentiment_counts=data['Sentiment'].value_counts()
print("\nSentiment Summary",sentiment_counts)
print("\nSentiment Percentages:")
print(data['Sentiment'].value_counts(normalize=True)*100)
plt.figure(figsize=(8,5))
sns.countplot(x='Sentiment', hue='Sentiment',order=['Positive','Negative','Neutral'], legend=False,data=data)
plt.title('Sentiment Analysis of Amazon customer Reviews')
plt.xlabel('Sentiment')
plt.ylabel('Number of Reviews')
plt.tight_layout()
plt.savefig('amazon_sentiment_chart.png')
plt.show()
data.to_csv('amazon_sentiment_results.csv', index=False)
print("\nAmazon Sentiment Analysis completed")
print("Results saved successfully!")