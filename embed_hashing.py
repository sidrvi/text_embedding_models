"""make fixed-size embeddings using hashing."""

# we use re to pull out words from text in a simple way.
# this keeps tokenizing consistent across all documents.
import re


def _tokenize(text):
    # this breaks a sentence into lowercase words only.
    # punctuation is removed so hashing works on clean tokens.
    return re.findall(r"\b\w+\b", text.lower())


def embed_with_hashing(texts, n_features=64):
    """
    map words into a fixed number of buckets with hashing.

    in simple words: this is fast and memory-friendly because we do not
    need to store a full vocabulary list.
    """
    # if there is no text, return an empty list right away.
    # we also check that n_features is a positive number.
    if not texts:
        return []
    if n_features <= 0:
        raise ValueError("n_features must be bigger than zero")

    # we build one fixed-size vector for each input text.
    # every word gets dropped into a bucket using its hash value.
    vectors = []
    for text in texts:
        vector = [0.0] * n_features
        for token in _tokenize(text):
            bucket = hash(token) % n_features
            vector[bucket] += 1.0
        vectors.append(vector)
    return vectors
