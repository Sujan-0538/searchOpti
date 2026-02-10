from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class Agent(ABC):
    """Base interface for all agents."""
    
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def process(self, *args, **kwargs) -> Any:
        """Core logic of the agent."""
        pass

class QueryDecomposer(Agent):
    """Interface for breaking down complex queries."""
    @abstractmethod
    def process(self, query: str) -> List[str]:
        pass

class Retriever(Agent):
    """Interface for semantic retrieval."""
    @abstractmethod
    def process(self, sub_queries: List[str], top_k: int = 3) -> Dict[str, List[Dict[str, Any]]]:
        pass

class RelevanceEvaluator(Agent):
    """Interface for filtering and reranking chunks."""
    @abstractmethod
    def process(self, retrieved_chunks: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        pass

class AnswerSynthesizer(Agent):
    """Interface for generating grounded answers."""
    @abstractmethod
    def process(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        pass

class Verifier(Agent):
    """Interface for hallucination detection."""
    @abstractmethod
    def process(self, answer: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        pass
