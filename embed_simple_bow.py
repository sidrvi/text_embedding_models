"""make embeddings using basic bag-of-words counts."""

# we use re to split text into clean word tokens.
# we use Counter to count how many times each word appears.
import re
from collections import Counter


class SimpleBowVectorizer:
    """tiny vectorizer that mimics fit/transform behavior."""

    def __init__(self):
        # vocabulary_ stores all unique words found during training.
        # _index maps each word to its position in the final vector.
        self.vocabulary_ = []
        self._index = {}

    def _tokenize(self, text):
        # this turns a sentence into lowercase words only.
        # punctuation gets skipped so counting is more consistent.
        return re.findall(r"\b\w+\b", text.lower())

    def fit(self, texts):
        # fit learns the master word list from all training texts.
        # after this step, every document will use the same vector layout.
        vocab_set = set()
        for text in texts:
            vocab_set.update(self._tokenize(text))
        self.vocabulary_ = sorted(vocab_set)
        self._index = {token: i for i, token in enumerate(self.vocabulary_)}
        return self

    def transform(self, texts):
        # transform builds one number vector per text input.
        # each slot in the vector is the count for one vocabulary word.
        vectors = []
        for text in texts:
            counts = Counter(self._tokenize(text))
            vector = [0.0] * len(self.vocabulary_)
            for token, count in counts.items():
                if token in self._index:
                    vector[self._index[token]] = float(count)
            vectors.append(vector)
        return vectors


def embed_with_bow(texts):
    """
    convert text into vectors by counting word frequency.

    in simple words: each vector is like a checklist of words and
    how many times each word appears.
    """
    # if there is no text, return empty results to avoid errors.
    # this keeps the function safe for beginner use.
    if not texts:
        return [], None

    # first we learn the vocabulary from the input texts.
    # then we convert each text into its bag-of-words vector.
    vectorizer = SimpleBowVectorizer().fit(texts)
    vectors = vectorizer.transform(texts)
    return vectors, vectorizer
