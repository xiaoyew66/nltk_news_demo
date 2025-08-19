
from nltk.probability import FreqDist

def top_n(tokens: list[str], n: int = 15) -> list[tuple[str, int]]:
    return FreqDist(tokens).most_common(n)
