"""
BM25 index ingestion.

Builds a BM25Okapi index from corpus documents using configurable
tokenizers and persists it as a pickle file for use during lexical
retrieval evaluation.
"""

import logging
import pickle
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def ingest_bm25(
    corpus_data: pd.DataFrame,
    resources_dir: str,
    bm25_tokenizer: str = "porter_stemmer",
    pkl_name: Optional[str] = None,
) -> Path:
    """Build and save a BM25 index from corpus data.

    Tokenizes each document in the corpus using the specified tokenizer,
    builds a ``BM25Okapi`` index, and pickles it to disk.

    Args:
        corpus_data: DataFrame with at least a ``contents`` column.
        resources_dir: Directory where the pickle file will be saved.
        bm25_tokenizer: Tokenizer to use. One of ``"porter_stemmer"``,
            ``"space"``, or a HuggingFace tokenizer name.
        pkl_name: Custom name for the pickle file. Defaults to
            ``bm25_{tokenizer}.pkl``.

    Returns:
        Path to the saved pickle file.

    Raises:
        ImportError: If ``rank_bm25`` is not installed.
    """
    from rank_bm25 import BM25Okapi

    resources_path = Path(resources_dir)
    resources_path.mkdir(parents=True, exist_ok=True)

    if pkl_name is None:
        pkl_name = f"bm25_{bm25_tokenizer}.pkl"

    logger.info(
        "Building BM25 index with tokenizer=%s for %d documents",
        bm25_tokenizer,
        len(corpus_data),
    )

    tokenized_corpus = _tokenize_corpus(
        corpus_data["contents"].tolist(), bm25_tokenizer
    )
    bm25 = BM25Okapi(tokenized_corpus)

    pkl_path = resources_path / pkl_name
    with open(pkl_path, "wb") as f:
        pickle.dump(bm25, f)

    logger.info("BM25 index saved to %s", pkl_path)
    return pkl_path


def _tokenize_corpus(
    documents: List[str], tokenizer_name: str
) -> List[List[str]]:
    """Tokenize a list of documents for BM25 indexing.

    Args:
        documents: List of document text strings.
        tokenizer_name: Name of the tokenizer to use.

    Returns:
        List of token lists, one per document.
    """
    if tokenizer_name == "porter_stemmer":
        return _tokenize_porter_stemmer(documents)
    elif tokenizer_name == "space":
        return [doc.split() for doc in documents]
    else:
        return _tokenize_huggingface(documents, tokenizer_name)


def _tokenize_porter_stemmer(documents: List[str]) -> List[List[str]]:
    """Tokenize with NLTK Porter Stemmer."""
    import nltk

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize

    stemmer = PorterStemmer()
    tokenized = []
    for doc in documents:
        tokens = word_tokenize(doc.lower())
        stemmed = [stemmer.stem(t) for t in tokens]
        tokenized.append(stemmed)
    return tokenized


def _tokenize_huggingface(
    documents: List[str], model_name: str
) -> List[List[str]]:
    """Tokenize using a HuggingFace AutoTokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenized = []
    for doc in documents:
        token_ids = tokenizer.encode(doc, add_special_tokens=False)
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        tokenized.append(tokens)
    return tokenized
