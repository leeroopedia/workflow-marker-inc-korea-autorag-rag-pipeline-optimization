"""Data ingestion: BM25 index building and vector database embedding."""

from src.ingestion.bm25 import ingest_bm25
from src.ingestion.vectordb import ingest_vectordb

__all__ = ["ingest_bm25", "ingest_vectordb"]
