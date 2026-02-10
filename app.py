"""
Flask web application for the Agentic RAG system.
Provides streaming search API, document upload, and document listing.
"""
import os
import json
import logging
from flask import Flask, render_template, request, Response, stream_with_context, jsonify

from config import OPENROUTER_API_KEY, OPENROUTER_MODEL, RAW_DATA_DIR
from agents.llm_service import OpenRouterLLM, PlaceholderLLM
from agents.query_decomposer import LLMQueryDecomposer
from agents.retriever import ChromaRetriever
from agents.relevance_evaluator import LLMRelevanceEvaluator
from agents.synthesizer_verifier import LLMAnswerSynthesizer, LLMVerifier
from ingest import DataIngester

logger = logging.getLogger(__name__)

app = Flask(__name__)

# ── Initialize LLM ──────────────────────────────────────────
if OPENROUTER_API_KEY:
    llm_service = OpenRouterLLM(model=OPENROUTER_MODEL, api_key=OPENROUTER_API_KEY)
    logger.info("[App] Using OpenRouter LLM: %s", OPENROUTER_MODEL)
else:
    llm_service = PlaceholderLLM()
    logger.warning("[App] No OPENROUTER_API_KEY. Using PlaceholderLLM.")

# ── Initialize Agents ───────────────────────────────────────
decomposer = LLMQueryDecomposer(llm_service)
evaluator = LLMRelevanceEvaluator(llm_service)
synthesizer = LLMAnswerSynthesizer(llm_service)
verifier = LLMVerifier(llm_service)

retriever = None


def get_retriever():
    global retriever
    if retriever is None:
        try:
            retriever = ChromaRetriever()
        except Exception as e:
            logger.error("[App] Retriever init error: %s", e)
            return None
    return retriever


# ── Routes ───────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/search", methods=["POST"])
def search():
    data = request.json
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Empty query"}), 400

    def generate():
        # Step 1: Decompose
        yield _event("step", "QueryDecomposer", "Breaking down your query...")
        try:
            sub_queries = decomposer.process(query)
        except Exception as e:
            sub_queries = [query]
        yield _event("result", "QueryDecomposer", f"Sub-queries: {json.dumps(sub_queries)}", {"sub_queries": sub_queries})

        # Step 2: Retrieve
        yield _event("step", "RetrieverAgent", "Searching vector store...")
        ret = get_retriever()
        if ret is None:
            yield _event("error", "RetrieverAgent", "No documents indexed yet. Please upload documents first.")
            yield _event("done", "System", "Pipeline stopped.")
            return

        retrieved_data = ret.process(sub_queries)
        total = sum(len(v) for v in retrieved_data.values())
        yield _event("result", "RetrieverAgent", f"Found {total} chunks across {len(sub_queries)} sub-queries.")

        # Step 3: Evaluate
        yield _event("step", "RelevanceEvaluator", "Filtering and ranking chunks...")
        relevant_chunks = evaluator.process(retrieved_data)
        yield _event("result", "RelevanceEvaluator", f"Kept {len(relevant_chunks)} relevant chunks.")

        if not relevant_chunks:
            yield _event("answer", "System", "Not found in knowledge base.", {"sources": [], "verification": {"is_grounded": False, "confidence": 0, "explanation": "No relevant chunks found."}})
            yield _event("done", "System", "")
            return

        # Step 4: Synthesize
        yield _event("step", "AnswerSynthesizer", "Generating grounded answer...")
        answer = synthesizer.process(query, relevant_chunks)
        yield _event("result", "AnswerSynthesizer", "Answer generated.")

        # Step 5: Verify
        yield _event("step", "VerifierAgent", "Checking for hallucinations...")
        verification = verifier.process(answer, relevant_chunks)
        sources = list(set(c["metadata"]["source"] for c in relevant_chunks))

        # Override answer if grounding check failed
        if not verification.get("is_grounded", False) and verification.get("failed_sentences"):
            answer = (
                "I cannot provide a reliably grounded answer. "
                f"{verification['explanation']} "
                "Please refine your query or add more documents."
            )

        yield _event("answer", "VerifierAgent", answer, {"sources": sources, "verification": verification})
        yield _event("done", "System", "")

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


@app.route("/api/upload", methods=["POST"])
def upload():
    global retriever
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ("pdf", "txt", "md"):
        return jsonify({"error": "Unsupported file type. Use PDF, TXT, or MD."}), 400

    try:
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        filepath = os.path.join(RAW_DATA_DIR, file.filename)
        file.save(filepath)

        # Full rebuild ingestion (no duplicates)
        ingester = DataIngester()
        ingester.run()

        # Reset retriever to pick up new collection state
        retriever = None

        return jsonify({"message": f"Successfully ingested '{file.filename}'."})
    except Exception as e:
        # Rebuild failed — invalidate retriever so queries fail safely
        retriever = None
        return jsonify({"error": str(e)}), 500


@app.route("/api/delete", methods=["POST"])
def delete_document():
    """
    Delete a document and fully rebuild the index.
    Uses the same rebuild-on-change strategy as upload:
    delete file → DataIngester.run() (which clears collection + re-ingests all remaining files).
    """
    global retriever
    data = request.json
    filename = data.get("filename", "").strip() if data else ""

    if not filename:
        return jsonify({"error": "No filename provided."}), 400

    # Prevent path traversal
    safe_name = os.path.basename(filename)
    filepath = os.path.join(RAW_DATA_DIR, safe_name)

    if not os.path.exists(filepath):
        return jsonify({"error": f"File '{safe_name}' not found."}), 404

    try:
        # Step 1: Remove file from disk
        os.remove(filepath)
        logger.info("[Delete] Removed file: %s", filepath)

        # Step 2: Full rebuild (clears collection, re-ingests remaining files)
        ingester = DataIngester()
        ingester.run()
        logger.info("[Delete] Rebuild complete after deleting '%s'.", safe_name)

        # Step 3: Invalidate retriever so next query picks up new state
        retriever = None

        return jsonify({"message": f"Deleted '{safe_name}'. Index rebuilt."})
    except Exception as e:
        # Rebuild failed — invalidate retriever so queries fail safely
        retriever = None
        logger.error("[Delete] Rebuild failed after deleting '%s': %s", safe_name, e)
        return jsonify({"error": f"File deleted but rebuild failed: {e}"}), 500


@app.route("/api/documents", methods=["GET"])
def list_documents():
    if not os.path.exists(RAW_DATA_DIR):
        return jsonify({"documents": []})
    docs = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith((".pdf", ".txt", ".md"))]
    return jsonify({"documents": docs})



def _event(event_type: str, agent: str, message: str, data: dict = None) -> str:
    payload = {"type": event_type, "agent": agent, "message": message}
    if data:
        payload["data"] = data
    return json.dumps(payload) + "\n"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    app.run(debug=True, port=5000)
