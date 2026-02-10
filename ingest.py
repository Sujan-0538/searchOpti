"""
Data ingestion pipeline.
Loads documents from RAW_DATA_DIR, chunks them, generates deterministic IDs,
and upserts into ChromaDB.

Chunk IDs are SHA-256 hashes of (source_filename + chunk_index + chunk_text),
guaranteeing idempotent re-indexing with no duplicate accumulation.
"""
import os
import hashlib
from typing import List, Dict
import chromadb
from chromadb.utils import embedding_functions
import pypdf
import logging

from config import (
    RAW_DATA_DIR,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    CHUNK_SIZE_WORDS,
    CHUNK_OVERLAP_WORDS,
)

logger = logging.getLogger(__name__)


def _deterministic_chunk_id(source: str, chunk_index: int, text: str) -> str:
    """
    Generate a stable, deterministic ID for a chunk.
    Same source + index + text will always produce the same ID.
    This ensures upsert genuinely overwrites instead of accumulating duplicates.
    """
    raw = f"{source}::{chunk_index}::{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class DataIngester:
    def __init__(self):
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL_NAME
        )
        self.client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
        )

    def load_documents(self) -> List[Dict[str, str]]:
        """Load all supported documents from RAW_DATA_DIR."""
        documents = []
        if not os.path.exists(RAW_DATA_DIR):
            os.makedirs(RAW_DATA_DIR)
            logger.info("Created %s. Add documents there.", RAW_DATA_DIR)
            return []

        for filename in sorted(os.listdir(RAW_DATA_DIR)):
            filepath = os.path.join(RAW_DATA_DIR, filename)
            content = ""

            try:
                if filename.endswith((".txt", ".md")):
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()
                elif filename.endswith(".pdf"):
                    reader = pypdf.PdfReader(filepath)
                    for page in reader.pages:
                        content += page.extract_text() + "\n"

                if content.strip():
                    documents.append({"content": content, "source": filename})
                    logger.info("Loaded: %s", filename)
            except Exception as e:
                logger.error("Error loading %s: %s", filename, e)

        return documents

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping word-based chunks."""
        words = text.split()
        chunks = []
        step = CHUNK_SIZE_WORDS - CHUNK_OVERLAP_WORDS
        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + CHUNK_SIZE_WORDS])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def run(self):
        """
        Full ingestion pipeline.
        Clears the collection first, then re-ingests all documents.
        This is a FULL REBUILD — guarantees no stale data remains.
        """
        logger.info("Starting ingestion (full rebuild)...")

        # Delete and recreate collection to remove stale chunks from
        # deleted/modified files. This is the correct approach for a
        # full-rebuild ingester operating on a small-to-medium corpus.
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
        )

        raw_docs = self.load_documents()

        ids = []
        documents = []
        metadatas = []

        for doc in raw_docs:
            chunks = self.chunk_text(doc["content"])
            for i, chunk in enumerate(chunks):
                chunk_id = _deterministic_chunk_id(doc["source"], i, chunk)
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append({"source": doc["source"], "chunk_index": i})

        if documents:
            logger.info("Upserting %d chunks to ChromaDB...", len(documents))
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info("Ingestion complete. %d chunks indexed.", len(documents))
        else:
            logger.info("No documents to ingest.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    ingester = DataIngester()
    ingester.run()
