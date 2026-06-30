#!/usr/bin/env python3
"""
run this file to demo simple text embeddings and retrieval.

usage:
    python3 -m text_embedding_modules.main
    python3 text_embedding_modules/main.py
"""

# we import our embedding tools and similarity search helper.
# this lets main.py run the full demo from one place.
from text_embedding_modules import (
    cosine_similarity_search,
    embed_with_bow,
    embed_with_hashing,
    embed_with_tfidf,
)


# these are sample documents we will search through.
# they are short health-related sentences for easy demo output.
DOCUMENTS = [
    "metformin helps lower blood sugar in type 2 diabetes.",
    "lisinopril is used for high blood pressure and heart health.",
    "ibuprofen can reduce pain, swelling, and fever.",
    "regular exercise improves heart strength and energy.",
]

# this is the user question we want to match against documents.
# every embedding demo uses the same query for fair comparison.
QUERY = "what medicine helps with blood pressure?"


def print_top_matches(tool_name, docs, scores):
    """show the top matching docs with readable output."""
    # this prints a clean header so each demo section is easy to read.
    # then it shows rank, score, and the matching document text.
    print(f"\n{'=' * 60}")
    print(tool_name)
    print(f"{'=' * 60}")
    for rank, (doc_index, score) in enumerate(scores, start=1):
        print(f"{rank}. score={score:.4f} | {docs[doc_index]}")


def demo_tfidf():
    """demo tf-idf embeddings + cosine similarity search."""
    # step 1: turn documents into tf-idf vectors.
    # step 2: turn the query into a vector using the same vectorizer.
    doc_vectors, tfidf_vectorizer = embed_with_tfidf(DOCUMENTS)
    query_vector = tfidf_vectorizer.transform([QUERY])[0]
    # step 3: rank documents by similarity and print top matches.
    # higher score means the document is closer to the query meaning.
    scores = cosine_similarity_search(query_vector, doc_vectors, top_k=2)
    print_top_matches("1) tf-idf embedding demo", DOCUMENTS, scores)


def demo_bow():
    """demo bag-of-words embeddings + cosine similarity search."""
    # step 1: build bag-of-words vectors for all documents.
    # step 2: convert the query with the same learned vocabulary.
    doc_vectors, bow_vectorizer = embed_with_bow(DOCUMENTS)
    query_vector = bow_vectorizer.transform([QUERY])[0]
    # step 3: find the closest documents and show results.
    # this shows the simplest embedding approach in action.
    scores = cosine_similarity_search(query_vector, doc_vectors, top_k=2)
    print_top_matches("2) bag-of-words embedding demo", DOCUMENTS, scores)


def demo_hashing():
    """demo hashing embeddings + cosine similarity search."""
    # step 1: create fixed-size hash vectors for documents.
    # step 2: create a hash vector for the query with same settings.
    doc_vectors = embed_with_hashing(DOCUMENTS, n_features=64)
    query_vector = embed_with_hashing([QUERY], n_features=64)[0]
    # step 3: rank by cosine similarity and print top hits.
    # hashing is useful when you want speed and fixed memory size.
    scores = cosine_similarity_search(query_vector, doc_vectors, top_k=2)
    print_top_matches("3) hashing embedding demo", DOCUMENTS, scores)


def main():
    # this is the entry point that runs the full embedding demo.
    # it calls each embedding method one by one so you can compare them.
    print("text embedding demo")
    print("running 3 common embedding tools in a simple retrieval flow...")
    demo_tfidf()
    demo_bow()
    demo_hashing()
    print("\ndone! this is the core idea behind many embedding + search pipelines.")


# this block runs main() only when you execute this file directly.
# if another file imports this module, main() will not auto-run.
if __name__ == "__main__":
    main()
