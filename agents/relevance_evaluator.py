"""
RelevanceEvaluator — two-stage chunk filter.
Stage 1: Deterministic distance threshold (fast, no cost).
Stage 2: LLM-based relevance scoring (optional, accurate).

Deduplication uses SHA-256 for cross-process stability.
"""
from typing import List, Dict, Any
import hashlib
import json
import logging
from agents.interfaces import RelevanceEvaluator
from agents.llm_service import LLMService
from config import DISTANCE_THRESHOLD

logger = logging.getLogger(__name__)


def _stable_content_hash(content: str) -> str:
    """Deterministic hash stable across Python processes and restarts."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class LLMRelevanceEvaluator(RelevanceEvaluator):
    def __init__(
        self,
        llm_service: LLMService,
        distance_threshold: float = DISTANCE_THRESHOLD,
        use_llm_filter: bool = True,
        name: str = "LLMRelevanceEvaluator",
    ):
        super().__init__(name)
        self.llm = llm_service
        self.distance_threshold = distance_threshold
        self.use_llm_filter = use_llm_filter

    def process(self, retrieved_chunks: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        # Step 1: Flatten and deduplicate using stable SHA-256 hash
        unique_chunks: Dict[str, Dict[str, Any]] = {}
        for query, chunks in retrieved_chunks.items():
            for chunk in chunks:
                chunk_hash = _stable_content_hash(chunk["content"])
                if chunk_hash not in unique_chunks:
                    chunk["_query"] = query
                    unique_chunks[chunk_hash] = chunk

        logger.info("[%s] %d unique chunks after deduplication.", self.name, len(unique_chunks))

        # Step 2: Distance-based filter (deterministic, fast)
        distance_filtered = []
        for chunk in unique_chunks.values():
            dist = chunk.get("distance", 0)
            if dist < self.distance_threshold:
                distance_filtered.append(chunk)
            else:
                logger.debug(
                    "[%s] Rejected (distance=%.3f): %s...",
                    self.name, dist, chunk["content"][:60],
                )

        logger.info("[%s] After distance filter: %d chunks.", self.name, len(distance_filtered))

        if not self.use_llm_filter or not distance_filtered:
            return distance_filtered[:5]

        # Step 3: LLM-based relevance scoring (batched, single call)
        chunks_text = "\n".join(
            f"[Chunk {i+1}] {c['content'][:300]}"
            for i, c in enumerate(distance_filtered)
        )

        system_prompt = (
            "You are a relevance evaluator. Given document chunks, score each one's "
            "relevance to the user's search intent.\n"
            "Return ONLY valid JSON array: "
            '[{"chunk": 1, "relevant": true}, {"chunk": 2, "relevant": false}, ...]'
        )

        first_query = distance_filtered[0].get("_query", "unknown")
        prompt = f"Search Intent: {first_query}\n\nChunks:\n{chunks_text}\n\nEvaluate:"

        try:
            response = self.llm.generate(prompt, system_prompt=system_prompt)
            start = response.find("[")
            end = response.rfind("]") + 1
            if start != -1 and end > start:
                evaluations = json.loads(response[start:end])
                result = []
                for eval_item in evaluations:
                    idx = eval_item.get("chunk", 0) - 1
                    if 0 <= idx < len(distance_filtered) and eval_item.get("relevant", False):
                        result.append(distance_filtered[idx])
                logger.info("[%s] After LLM filter: %d chunks.", self.name, len(result))
                return result[:5]
            else:
                logger.warning("[%s] LLM filter parse failed, using distance-only.", self.name)
                return distance_filtered[:5]
        except Exception as e:
            logger.warning("[%s] LLM filter error: %s. Using distance-only.", self.name, e)
            return distance_filtered[:5]
