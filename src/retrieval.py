"""Retrieval, Classification, and Re-ranking logic."""
from typing import List, Tuple

from FlagEmbedding import FlagReranker
from groq import Groq

from src.config import Config


class QueryClassifier:
    """Classifies user query to filter context or metadata."""

    def __init__(self):
        self.client = Groq(api_key=Config.GROQ_API_KEY)

    def classify(self, query: str) -> str:
        categories_str = ", ".join(Config.QUERY_CATEGORIES)
        prompt = (
            f"Classify the following query into one of these categories: {categories_str}.\n"
            f"Query: {query}\n"
            "Return only the category name."
        )

        chat_completion = self.client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=Config.LLM_MODEL_NAME,
            temperature=0.0,
        )
        category = chat_completion.choices[0].message.content.strip().lower()

        if category not in Config.QUERY_CATEGORIES:
            return "general"
        return category


class Retriever:
    """Handles Retrieval and Re-ranking."""

    def __init__(self, vector_store_manager):
        self.vsm = vector_store_manager
        print("Loading Re-ranking Model...")
        self.reranker = FlagReranker(Config.RERANKER_MODEL_NAME, use_fp16=True)
        self.classifier = QueryClassifier()

    def retrieve_and_rerank(self, query: str, top_k: int = 5) -> Tuple[List[str], str]:
        # Step 1: Classification
        category = self.classifier.classify(query)
        print(f"Query classified as: {category}")

        # Step 2: Initial Retrieval (Get more than needed for reranking)
        results = self.vsm.query_embeddings(query, n_results=top_k * 2)
        documents = results["documents"][0]

        if not documents:
            return [], category

        # Step 3: Re-ranking
        pairs = [[query, doc] for doc in documents]
        scores = self.reranker.compute_score(pairs)

        # Sort by score descending
        ranked_docs = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)

        final_docs = [doc for doc, score in ranked_docs[:top_k]]
        return final_docs, category
