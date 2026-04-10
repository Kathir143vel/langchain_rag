"""Ingestion module for loading, chunking, and indexing documents."""
import os
from typing import List

import chromadb
from langchain_community.document_loaders import (
    BSHTMLLoader,
    Docx2txtLoader,
    JSONLoader,
    PyPDFLoader,
    WebBaseLoader,
)
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from sentence_transformers import SentenceTransformer

from src.config import Config

# Import the new Marker API
try:
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered

    MARKER_AVAILABLE = True
except ImportError:
    MARKER_AVAILABLE = False
    print(
        "WARNING: 'marker-pdf' (v1.10+) library not found. Falling back to standard PDF loader."
    )


class DocumentLoader:
    """Handles loading of multiple file formats."""

    @staticmethod
    def load_file(file_path: str) -> str:
        ext = os.path.splitext(file_path)[1].lower()

        # 1. Handle PDF using your specific Marker Code
        if ext == ".pdf":
            if MARKER_AVAILABLE:
                try:
                    print(f"Converting {file_path} using Marker (v1.10+)...")
                    # Initialize the model dict and converter
                    converter = PdfConverter(artifact_dict=create_model_dict())

                    # This is the line from your snippet
                    full_text, _, _ = text_from_rendered(converter(file_path))

                    return full_text
                except Exception as e:
                    print(f"Marker conversion failed: {e}. Falling back to PyPDF.")
                    # Fall through to the PyPDF logic below

            # Fallback: PyPDF (Standard)
            try:
                loader = PyPDFLoader(file_path)
                data = loader.load()
                return "\n".join([page.page_content for page in data])
            except Exception as e:
                print(f"PyPDF failed for {file_path}: {e}")
                return ""

        # 2. Handle Images (Marker v1.10+ handles images too, usually via the same converter or a specific ImageConverter)
        elif ext in [".png", ".jpg", ".jpeg"]:
            if MARKER_AVAILABLE:
                try:
                    # Note: Marker usually expects PDFs for the PdfConverter.
                    # For images, you often convert image to PDF first or use a specific image pipeline.
                    # For simplicity here, we try the PDF converter, but it might fail on raw images depending on the implementation.
                    # If you specifically need OCR on images, ensure you handle the conversion logic.
                    print(
                        "Warning: Direct image support via PdfConverter varies. Converting..."
                    )
                    # You might need to convert image to PDF in memory here if Marker requires it.
                    return "Error: Please convert images to PDF for best results with this specific code snippet."
                except Exception as e:
                    return f"Error processing image: {e}"
            return "Error: Image file provided but Marker is not installed."

        # 3. Handle DOCX
        elif ext == ".docx":
            loader = Docx2txtLoader(file_path)
            data = loader.load()
            return data[0].page_content if data else ""

        # 4. Handle HTML
        elif ext == ".html":
            loader = BSHTMLLoader(file_path, open_encoding="utf-8")
            data = loader.load()
            return data[0].page_content if data else ""

        # 5. Handle JSON
        elif ext == ".json":
            loader = JSONLoader(file_path=file_path, jq_schema=".", text_content=False)
            data = loader.load()
            return "\n".join([doc.page_content for doc in data]) if data else ""

        # 6. Handle Markdown/Text
        elif ext in [".md", ".txt"]:
            with open(file_path, encoding="utf-8") as f:
                return f.read()

        else:
            print(f"Unsupported file format: {ext}")
            return ""

    @staticmethod
    def load_url(url: str) -> str:
        try:
            loader = WebBaseLoader(url)
            data = loader.load()
            return data[0].page_content if data else ""
        except Exception as e:
            print(f"Error loading URL {url}: {e}")
            return ""


class Chunker:
    """Handles text chunking strategies."""

    @staticmethod
    def markdown_chunk(text: str) -> List[str]:
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on
        )
        md_header_splits = markdown_splitter.split_text(text)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE, chunk_overlap=Config.CHUNK_OVERLAP
        )
        splits = text_splitter.split_documents(md_header_splits)
        return [doc.page_content for doc in splits]

    @staticmethod
    def recursive_chunk(text: str) -> List[str]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
        )
        docs = text_splitter.create_documents([text])
        return [doc.page_content for doc in docs]


class VectorStoreManager:
    """Manages ChromaDB and Embeddings."""

    def __init__(self):
        print("Loading Embedding Model...")
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL_NAME)
        self.chroma_client = chromadb.PersistentClient(path=Config.CHROMA_PERSIST_DIR)
        self.collection = self.chroma_client.get_or_create_collection(
            name=Config.COLLECTION_NAME
        )

    def add_documents(self, chunks: List[str], metadatas: List[dict]):
        if not chunks:
            return
        print(f"Indexing {len(chunks)} chunks...")
        embeddings = self.embedding_model.encode(chunks).tolist()
        ids = [f"doc_{i}_{hash(chunk)}" for i, chunk in enumerate(chunks)]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        print("Indexing complete.")

    def query_embeddings(self, query_text: str, n_results: int = 5):
        query_embedding = self.embedding_model.encode([query_text]).tolist()
        return self.collection.query(
            query_embeddings=query_embedding, n_results=n_results
        )
