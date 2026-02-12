"""
Vector database ingestion.

Computes embeddings for corpus documents and upserts them into a
vector database (default: ChromaDB) for semantic retrieval evaluation.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 100


def ingest_vectordb(
    corpus_data: pd.DataFrame,
    resources_dir: str,
    vectordb_config: Optional[Dict[str, Any]] = None,
    embedding_model: str = "openai",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Path:
    """Embed corpus documents and store in a vector database.

    Uses the configured embedding model to compute vector representations
    of each document, then upserts them into a ChromaDB collection.

    Args:
        corpus_data: DataFrame with ``doc_id`` and ``contents`` columns.
        resources_dir: Directory for vector database storage.
        vectordb_config: Optional vector database configuration. Defaults
            to a local ChromaDB instance.
        embedding_model: Embedding model identifier (e.g., ``"openai"``).
        batch_size: Number of documents to embed and insert per batch.

    Returns:
        Path to the vector database storage directory.
    """
    resources_path = Path(resources_dir)
    resources_path.mkdir(parents=True, exist_ok=True)

    if vectordb_config is None:
        vectordb_config = {
            "db_type": "chroma",
            "path": str(resources_path / "chroma"),
            "embedding_model": embedding_model,
        }

    db_path = Path(vectordb_config.get("path", str(resources_path / "chroma")))
    db_path.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Ingesting %d documents into vector database at %s",
        len(corpus_data),
        db_path,
    )

    doc_ids = corpus_data["doc_id"].tolist()
    contents = corpus_data["contents"].tolist()

    _ingest_to_chroma(
        doc_ids=doc_ids,
        contents=contents,
        db_path=str(db_path),
        embedding_model=embedding_model,
        batch_size=batch_size,
    )

    logger.info("Vector database ingestion complete (%d documents)", len(doc_ids))
    return db_path


def _ingest_to_chroma(
    doc_ids: List[str],
    contents: List[str],
    db_path: str,
    embedding_model: str = "openai",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    """Embed and upsert documents into a ChromaDB collection.

    Args:
        doc_ids: List of document identifiers.
        contents: List of document texts.
        db_path: Path to ChromaDB persistent storage.
        embedding_model: Embedding model identifier.
        batch_size: Batch size for upsert operations.
    """
    import chromadb

    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name="corpus",
        metadata={"embedding_model": embedding_model},
    )

    for i in range(0, len(doc_ids), batch_size):
        batch_ids = doc_ids[i : i + batch_size]
        batch_contents = contents[i : i + batch_size]
        collection.upsert(
            ids=batch_ids,
            documents=batch_contents,
        )
        logger.debug(
            "Upserted batch %d-%d / %d",
            i,
            min(i + batch_size, len(doc_ids)),
            len(doc_ids),
        )
