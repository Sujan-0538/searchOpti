"""
ChromaRetriever — performs semantic search against the persistent ChromaDB collection.
Pure deterministic agent, no LLM calls.
"""
from typing import List, Dict, Any
import logging
import chromadb
from chromadb.utils import embedding_functions
from agents.interfaces import Retriever
from config import CHROMA_DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME, DEFAULT_TOP_K

logger = logging.getLogger(__name__)


class ChromaRetriever(Retriever):
    def __init__(self, name: str = "ChromaRetriever"):
        super().__init__(name)
        self.client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL_NAME
        )
        self.collection = self.client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
        )

    def process(self, sub_queries: List[str], top_k: int = DEFAULT_TOP_K) -> Dict[str, List[Dict[str, Any]]]:
        results = {}
        logger.info("[%s] Retrieving for %d sub-queries (top_k=%d)...", self.name, len(sub_queries), top_k)

        for query in sub_queries:
            chroma_results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
            )

            chunks = []
            if chroma_results["documents"]:
                for i in range(len(chroma_results["documents"][0])):
                    chunks.append({
                        "content": chroma_results["documents"][0][i],
                        "metadata": chroma_results["metadatas"][0][i],
                        "distance": chroma_results["distances"][0][i],
                    })
            results[query] = chunks
            logger.info("[%s] Query '%s' → %d chunks", self.name, query[:50], len(chunks))

        return results
