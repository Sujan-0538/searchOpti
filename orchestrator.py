"""
CLI + Orchestrator for the Agentic RAG pipeline.
"""
import argparse
import logging
from typing import Dict, Any

from config import OPENROUTER_API_KEY, OPENROUTER_MODEL
from agents.llm_service import OpenRouterLLM, PlaceholderLLM
from agents.query_decomposer import LLMQueryDecomposer
from agents.retriever import ChromaRetriever
from agents.relevance_evaluator import LLMRelevanceEvaluator
from agents.synthesizer_verifier import LLMAnswerSynthesizer, LLMVerifier

logger = logging.getLogger(__name__)


class RAGOrchestrator:
    def __init__(self):
        if OPENROUTER_API_KEY:
            self.llm_service = OpenRouterLLM(model=OPENROUTER_MODEL, api_key=OPENROUTER_API_KEY)
            logger.info("[Orchestrator] Using OpenRouter LLM: %s", OPENROUTER_MODEL)
        else:
            self.llm_service = PlaceholderLLM()
            logger.warning("[Orchestrator] No OPENROUTER_API_KEY. Using PlaceholderLLM.")

        self.decomposer = LLMQueryDecomposer(self.llm_service)
        self.retriever = ChromaRetriever()
        self.evaluator = LLMRelevanceEvaluator(self.llm_service)
        self.synthesizer = LLMAnswerSynthesizer(self.llm_service)
        self.verifier = LLMVerifier(self.llm_service)

    def run(self, query: str) -> Dict[str, Any]:
        logger.info("=" * 60)
        logger.info("  QUERY: %s", query)
        logger.info("=" * 60)

        # 1. Decompose
        logger.info("[Step 1/5] Decomposing query...")
        sub_queries = self.decomposer.process(query)
        logger.info("  -> Sub-queries: %s", sub_queries)

        # 2. Retrieve
        logger.info("[Step 2/5] Retrieving from vector store...")
        retrieved_data = self.retriever.process(sub_queries)
        total_chunks = sum(len(v) for v in retrieved_data.values())
        logger.info("  -> Retrieved %d total chunks.", total_chunks)

        # 3. Evaluate & Filter
        logger.info("[Step 3/5] Evaluating relevance...")
        relevant_chunks = self.evaluator.process(retrieved_data)
        logger.info("  -> Kept %d relevant chunks.", len(relevant_chunks))

        # 4. Synthesize
        logger.info("[Step 4/5] Synthesizing answer...")
        answer = self.synthesizer.process(query, relevant_chunks)
        logger.info("  -> Answer generated (length=%d).", len(answer))

        # 5. Verify
        logger.info("[Step 5/5] Verifying answer...")
        verification = self.verifier.process(answer, relevant_chunks)
        logger.info("  -> Verification: %s", verification)

        # If deterministic grounding failed, override the answer with refusal
        if not verification.get("is_grounded", False) and verification.get("failed_sentences"):
            answer = (
                "I cannot provide a reliably grounded answer. "
                f"{verification['explanation']} "
                "Please refine your query or add more documents."
            )
            logger.warning("[Orchestrator] Answer overridden due to grounding failure.")

        sources = list(set(c["metadata"]["source"] for c in relevant_chunks)) if relevant_chunks else []

        return {
            "query": query,
            "sub_queries": sub_queries,
            "answer": answer,
            "sources": sources,
            "num_chunks_used": len(relevant_chunks),
            "verification": verification,
        }


def print_result(result: Dict[str, Any]):
    print(f"\n{'=' * 60}")
    print("  FINAL RESULT")
    print(f"{'=' * 60}")
    print(f"\nQuery: {result['query']}")
    print(f"Sub-queries: {result['sub_queries']}")
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nSources: {', '.join(result['sources'])}")
    print(f"Chunks used: {result['num_chunks_used']}")
    print(f"Grounded: {result['verification'].get('is_grounded', 'N/A')}")
    print(f"Confidence: {result['verification'].get('confidence', 'N/A')}")
    print(f"Verification: {result['verification'].get('explanation', 'N/A')}")
    if result['verification'].get('failed_sentences'):
        print(f"Failed sentences: {result['verification']['failed_sentences']}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    parser = argparse.ArgumentParser(description="Agentic RAG System - CLI")
    parser.add_argument("query", type=str, help="The query to search for")
    args = parser.parse_args()

    orchestrator = RAGOrchestrator()
    result = orchestrator.run(args.query)
    print_result(result)
