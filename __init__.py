"""text embedding tools for simple demo workflows."""

from .embed_tfidf import embed_with_tfidf
from .embed_hashing import embed_with_hashing
from .embed_simple_bow import embed_with_bow
from .similarity_search import cosine_similarity_search

__all__ = [
    "embed_with_tfidf",
    "embed_with_hashing",
    "embed_with_bow",
    "cosine_similarity_search",
]
