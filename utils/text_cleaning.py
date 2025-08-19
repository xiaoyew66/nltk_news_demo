
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

def clean_and_lemmatize(text: str) -> list[str]:
    tokens = word_tokenize(text)
    tokens = [t.lower() for t in tokens if t.isalpha()]
    stop = set(stopwords.words("english"))
    tokens = [t for t in tokens if t not in stop]
    lem = WordNetLemmatizer()
    return [lem.lemmatize(t) for t in tokens]
