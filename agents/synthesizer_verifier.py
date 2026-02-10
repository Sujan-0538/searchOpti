"""
AnswerSynthesizer — generates grounded answers from context chunks.
LLMVerifier — checks grounding via LLM + deterministic lexical overlap.

The deterministic grounding check splits the answer into sentences and
verifies each has sufficient word overlap with at least one context chunk.
This is a CODE-BASED check, not an LLM-based check.
"""
import re
import json
import logging
from typing import List, Dict, Any, Set
from agents.interfaces import AnswerSynthesizer, Verifier
from agents.llm_service import LLMService
from config import GROUNDING_OVERLAP_THRESHOLD

logger = logging.getLogger(__name__)


# ── Deterministic Grounding Utilities ────────────────────────

def _tokenize(text: str) -> Set[str]:
    """Lowercase word tokenization. Strips punctuation."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences. Handles common abbreviations poorly
    but is sufficient for a deterministic grounding check."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip().split()) >= 3]


def _check_sentence_grounding(sentence: str, chunk_texts: List[str], threshold: float) -> bool:
    """
    Returns True if the sentence has word overlap >= threshold with
    at least one chunk. Overlap = |intersection| / |sentence_words|.
    """
    sent_words = _tokenize(sentence)
    if not sent_words:
        return True  # Empty/trivial sentence, pass

    for chunk_text in chunk_texts:
        chunk_words = _tokenize(chunk_text)
        overlap = len(sent_words & chunk_words) / len(sent_words)
        if overlap >= threshold:
            return True
    return False


def deterministic_grounding_check(
    answer: str,
    context_chunks: List[Dict[str, Any]],
    threshold: float = GROUNDING_OVERLAP_THRESHOLD,
) -> Dict[str, Any]:
    """
    Code-based grounding verification.
    Splits answer into sentences, checks each against chunks.
    Returns structured result with per-sentence status.
    """
    chunk_texts = [c["content"] for c in context_chunks]
    sentences = _split_sentences(answer)

    if not sentences:
        return {
            "is_grounded": True,
            "confidence": 1.0,
            "explanation": "Answer too short to verify.",
            "failed_sentences": [],
        }

    failed = []
    for sent in sentences:
        if not _check_sentence_grounding(sent, chunk_texts, threshold):
            failed.append(sent)

    if failed:
        return {
            "is_grounded": False,
            "confidence": 0.0,
            "explanation": f"{len(failed)}/{len(sentences)} sentences lack sufficient grounding.",
            "failed_sentences": failed,
        }

    grounded_ratio = 1.0
    return {
        "is_grounded": True,
        "confidence": round(grounded_ratio, 2),
        "explanation": f"All {len(sentences)} sentences grounded via lexical overlap (threshold={threshold}).",
        "failed_sentences": [],
    }


# ── AnswerSynthesizer ────────────────────────────────────────

class LLMAnswerSynthesizer(AnswerSynthesizer):
    def __init__(self, llm_service: LLMService, name: str = "LLMAnswerSynthesizer"):
        super().__init__(name)
        self.llm = llm_service

    def process(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        logger.info("[%s] process() called with %d chunks.", self.name, len(context_chunks))

        if not context_chunks:
            logger.info("[%s] No context chunks, returning refusal.", self.name)
            return "Not found in knowledge base."

        context_str = "\n\n".join(
            f"[Source: {chunk['metadata'].get('source', 'Unknown')}]\n{chunk['content']}"
            for chunk in context_chunks
        )

        system_prompt = (
            "You are a precise knowledge assistant. Your ONLY job is to answer "
            "questions based on the provided context documents. "
            "Rules:\n"
            "1. Use ONLY information from the context below.\n"
            "2. Cite the source file for every claim.\n"
            "3. If the answer is not in the context, say exactly: "
            "'Not found in knowledge base.'\n"
            "4. Never fabricate information."
        )

        prompt = f"Context:\n{context_str}\n\nQuestion: {query}\n\nAnswer:"

        logger.info("[%s] Generating answer from %d chunks...", self.name, len(context_chunks))
        return self.llm.generate(prompt, system_prompt=system_prompt)


# ── LLMVerifier ──────────────────────────────────────────────

class LLMVerifier(Verifier):
    def __init__(self, llm_service: LLMService, name: str = "LLMVerifier"):
        super().__init__(name)
        self.llm = llm_service

    def process(self, answer: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        logger.info("[%s] process() called. Answer length=%d, chunks=%d", self.name, len(answer), len(context_chunks))

        if not context_chunks:
            return {
                "is_grounded": False,
                "confidence": 0.0,
                "explanation": "No context chunks were provided.",
                "failed_sentences": [],
            }

        # ── DETERMINISTIC CHECK (runs always, code-based) ────────
        det_result = deterministic_grounding_check(answer, context_chunks)
        logger.info(
            "[%s] Deterministic check: grounded=%s, confidence=%.2f",
            self.name, det_result["is_grounded"], det_result["confidence"],
        )

        if not det_result["is_grounded"]:
            # Hard fail — deterministic check overrides everything.
            logger.warning(
                "[%s] GROUNDING FAILED. %d sentences ungrounded.",
                self.name, len(det_result["failed_sentences"]),
            )
            return det_result

        # ── LLM CHECK (runs only if deterministic check passes) ──
        context_str = "\n\n".join(chunk["content"] for chunk in context_chunks)

        system_prompt = (
            "You are a verification agent. Check whether an answer "
            "is fully grounded in the provided source context.\n"
            "Return ONLY valid JSON in this exact format:\n"
            '{"is_grounded": true, "confidence": 0.95, "explanation": "..."}\n'
            "Rules:\n"
            "- is_grounded: true if ALL claims in the answer come from the context.\n"
            "- confidence: float 0.0 to 1.0.\n"
            "- explanation: brief reasoning."
        )

        prompt = (
            f"Source Context:\n{context_str}\n\n"
            f"Answer to Verify:\n{answer}\n\n"
            "Verification:"
        )

        try:
            response_text = self.llm.generate(prompt, system_prompt=system_prompt)
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start != -1 and end > start:
                llm_result = json.loads(response_text[start:end])
                llm_result["failed_sentences"] = []
                logger.info(
                    "[%s] LLM check: grounded=%s, confidence=%s",
                    self.name, llm_result.get("is_grounded"), llm_result.get("confidence"),
                )
                return llm_result
            else:
                logger.warning("[%s] LLM verification parse failed, using deterministic result.", self.name)
                return det_result
        except Exception as e:
            logger.warning("[%s] LLM verification error: %s. Using deterministic result.", self.name, e)
            return det_result
