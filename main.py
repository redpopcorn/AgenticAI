import sys
import uuid
from src.graph import create_research_graph


def run_research(question: str):
    """Executes the Evidence-First Research Agent."""
    print("=" * 75)
    print("🔬 EVIDENCE-FIRST RESEARCH AGENT (LangGraph)")
    print("=" * 75)
    print(f"Target Query: {question}\n")

    # Build compiled graph with persistence checkpointer
    graph = create_research_graph()

    # Initial state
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

    # Thread config for state checkpointing
    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}

    print(f"Session Thread ID: {thread_id}")
    print("Starting graph execution...\n")

    # Invoke graph
    final_state = graph.invoke(initial_state, config=config)

    print("\n" + "=" * 75)
    print("📊 EXECUTION SUMMARY")
    print("=" * 75)
    print(f"Total Sources Found:     {len(final_state.get('sources', []))}")
    print(f"Raw Evidence Items:      {len(final_state.get('evidence', []))}")
    print(f"Verified Evidence Items: {len(final_state.get('verified_evidence', []))}")
    print(f"Total Iterations:        {final_state.get('iteration', 1)}")

    print("\n" + "=" * 75)
    print("📄 FINAL SYNTHESIZED REPORT")
    print("=" * 75)
    print(final_state.get("final_report", "No report generated."))
    return final_state


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "Will AI coding agents replace junior developers?"
    run_research(query)
