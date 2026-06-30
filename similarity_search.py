"""small helper for cosine similarity search."""

# sqrt helps us calculate vector length for cosine similarity.
# we need length so we can compare vectors fairly.
from math import sqrt


def _cosine_similarity(vec_a, vec_b):
    """calculate cosine similarity between two vectors."""
    # dot product measures how much two vectors point the same way.
    # we multiply matching positions and add them together.
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sqrt(sum(a * a for a in vec_a))
    norm_b = sqrt(sum(b * b for b in vec_b))
    # if either vector is all zeros, similarity should be zero.
    # this avoids dividing by zero and crashing the program.
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def cosine_similarity_search(query_vector, doc_vectors, top_k=2):
    """
    rank document vectors by closeness to the query vector.

    in simple words: this finds which text chunks are most similar
    to what the user asked.
    """
    # we score every document against the query vector.
    # each score is stored with the document index so we can look it up later.
    scored = []
    for index, doc_vector in enumerate(doc_vectors):
        score = _cosine_similarity(query_vector, doc_vector)
        scored.append((index, score))

    # higher scores mean better matches, so we sort from high to low.
    # then we return only the top_k best results.
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]
