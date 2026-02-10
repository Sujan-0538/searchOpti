"""
Query Decomposer — breaks complex queries into focused sub-queries via LLM.
"""
import json
import logging
from typing import List
from agents.interfaces import QueryDecomposer
from agents.llm_service import LLMService

logger = logging.getLogger(__name__)


class LLMQueryDecomposer(QueryDecomposer):
    def __init__(self, llm_service: LLMService, name: str = "LLMQueryDecomposer"):
        super().__init__(name)
        self.llm = llm_service

    def process(self, query: str) -> List[str]:
        logger.info("[%s] process() called with query: %s", self.name, query[:80])

        system_prompt = (
            "You are an expert search assistant. "
            "Decompose the user query into 2-3 specific, clearer sub-queries to improve retrieval. "
            'Return JSON format: {"sub_queries": ["query1", "query2"]}'
        )

        try:
            response_text = self.llm.generate(query, system_prompt=system_prompt)
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start != -1 and end > start:
                data = json.loads(response_text[start:end])
                sub_queries = data.get("sub_queries", [query])
                logger.info("[%s] Decomposed into %d sub-queries.", self.name, len(sub_queries))
                return sub_queries
            else:
                logger.warning("[%s] Failed to parse JSON, using original query.", self.name)
                return [query]
        except Exception as e:
            logger.error("[%s] Error: %s", self.name, e)
            return [query]
