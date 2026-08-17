"""
Flask API server for the Evidence-First Research Agent.
Exposes the LangGraph pipeline as a REST endpoint.
"""
import sys
import io
import uuid
import threading
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

# Force UTF-8 stdout to prevent Windows encoding errors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from src.graph import create_research_graph

app = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

# In-memory store for research sessions
sessions = {}


@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/api/research", methods=["POST"])
def run_research():
    """Starts a research job and returns the results synchronously."""
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please provide a research question."}), 400

    session_id = str(uuid.uuid4())[:8]

    try:
        graph = create_research_graph()

        initial_state = {
            "question": question,
            "research_plan": [],
            "sources": [],
            "evidence": [],
            "verification_results": [],
            "verified_evidence": [],
            "missing_information": [],
            "final_report": "",
            "iteration": 0
        }

        config = {"configurable": {"thread_id": session_id}}
        final_state = graph.invoke(initial_state, config=config)

        result = {
            "session_id": session_id,
            "question": question,
            "research_plan": final_state.get("research_plan", []),
            "sources": final_state.get("sources", []),
            "evidence": final_state.get("evidence", []),
            "verification_results": final_state.get("verification_results", []),
            "verified_evidence": final_state.get("verified_evidence", []),
            "final_report": final_state.get("final_report", ""),
            "iterations": final_state.get("iteration", 1),
            "metrics": {
                "total_sources": len(final_state.get("sources", [])),
                "raw_evidence": len(final_state.get("evidence", [])),
                "verified_claims": len(final_state.get("verified_evidence", [])),
                "iterations": final_state.get("iteration", 1)
            }
        }

        sessions[session_id] = result
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    print("=" * 60)
    print("  Evidence-First Research Agent - API Server")
    print("  http://localhost:5000")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False)
