
from nltk.sentiment import SentimentIntensityAnalyzer

_sia = SentimentIntensityAnalyzer()

def sentiment_scores(text: str) -> dict:
    return _sia.polarity_scores(text)
