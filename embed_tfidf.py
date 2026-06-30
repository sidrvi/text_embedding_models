"""make embeddings using a simple tf-idf implementation."""

# math gives us log for idf calculations.
# re and Counter help us split text and count words.
import math
import re
from collections import Counter


class SimpleTfidfVectorizer:
    """small tf-idf vectorizer with fit/transform methods."""

    def __init__(self):
        # vocabulary_ is the full word list learned from training texts.
        # _index and _idf store word positions and importance weights.
        self.vocabulary_ = []
        self._index = {}
        self._idf = {}

    def _tokenize(self, text):
        # this turns text into lowercase word tokens.
        # it keeps only word characters so counting stays clean.
        return re.findall(r"\b\w+\b", text.lower())

    def fit(self, texts):
        # fit reads all documents and builds the shared vocabulary.
        # it also computes idf, which boosts rare useful words.
        tokenized_docs = [self._tokenize(text) for text in texts]
        vocab_set = set(token for doc in tokenized_docs for token in doc)
        self.vocabulary_ = sorted(vocab_set)
        self._index = {token: i for i, token in enumerate(self.vocabulary_)}

        total_docs = len(texts)
        for token in self.vocabulary_:
            docs_with_token = sum(1 for doc in tokenized_docs if token in doc)
            self._idf[token] = math.log((1 + total_docs) / (1 + docs_with_token)) + 1
        return self

    def transform(self, texts):
        # transform converts each text into a tf-idf number vector.
        # tf looks at word frequency in one doc, idf looks at rarity across docs.
        vectors = []
        for text in texts:
            tokens = self._tokenize(text)
            counts = Counter(tokens)
            total_tokens = len(tokens) or 1
            vector = [0.0] * len(self.vocabulary_)
            for token, count in counts.items():
                if token in self._index:
                    tf = count / total_tokens
                    vector[self._index[token]] = tf * self._idf[token]
            vectors.append(vector)
        return vectors


def embed_with_tfidf(texts):
    """
    turn text into number vectors using tf-idf.

    in simple words: this gives bigger weight to words that are important
    in one document but not common in every document.
    """
    # if there is no text, return empty output safely.
    # this prevents errors when someone passes an empty list.
    if not texts:
        return [], None

    # first we learn vocabulary and idf weights from the texts.
    # then we create tf-idf vectors for each document.
    vectorizer = SimpleTfidfVectorizer().fit(texts)
    vectors = vectorizer.transform(texts)
    return vectors, vectorizer
