"""Main entry point for the RAG application."""

from src.generator import Generator
from src.ingestion import Chunker, DocumentLoader, VectorStoreManager
from src.retrieval import Retriever


def run_ingestion(file_path: str):
    """Loads file, chunks it, and indexes it."""
    print(f"Loading file: {file_path}")

    loader = DocumentLoader()
    text = loader.load_file(file_path)

    if not text:
        print("Failed to load content or file is empty.")
        return

    print("Chunking content...")
    # Using Markdown chunking as default preference
    chunks = Chunker.markdown_chunk(text)

    # If markdown splitting fails or returns too few chunks, fallback
    if not chunks:
        chunks = Chunker.recursive_chunk(text)

    print(f"Generated {len(chunks)} chunks.")

    vsm = VectorStoreManager()
    metadatas = [{"source": file_path} for _ in chunks]
    vsm.add_documents(chunks, metadatas)


def run_query(query: str):
    """Retrieves context and generates answer."""
    vsm = VectorStoreManager()
    retriever = Retriever(vsm)
    generator = Generator()

    print(f"\nProcessing query: {query}")
    contexts, category = retriever.retrieve_and_rerank(query, top_k=5)

    if not contexts:
        print("No relevant information found in the database.")
        return

    answer = generator.generate(query, contexts, category)
    print("\n=== Generated Answer ===")
    print(answer)
    print("=" * 30 + "\n")


if __name__ == "__main__":
    # 1. Ingestion (Uncomment the line below and change the path to a real file)
    run_ingestion(
        "C:\\Users\\kathir.vel\\Desktop\\langchain_rag\\bse-outcome-of-q3-results-bal.pdf"
    )

    # 2. Query
    # Since the DB is empty initially, run ingestion first!

    # Example query:
    user_query = "What is the main topic of the documents?"
    run_query(user_query)
