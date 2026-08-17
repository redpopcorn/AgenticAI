from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from src.state import ResearchState
from src.nodes import (
    planner_node,
    industry_researcher_node,
    academic_researcher_node,
    counterclaim_researcher_node,
    fact_checker_node,
    synthesizer_node,
    should_continue
)


def create_research_graph(checkpointer=None):
    """
    Constructs and compiles the Evidence-First Multi-Agent Research Graph.
    
    Graph Topology:
                         START
                           │
                           ▼
                      ┌─────────┐
                      │ Planner │
                      └────┬────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
     [Industry]       [Academic]      [Counterclaim]
     Researcher       Researcher        Researcher
          │                │                │
          └────────────────┼────────────────┘
                           ▼
                    ┌─────────────┐
                    │ Fact Checker│◄────────────┐
                    └──────┬──────┘             │ (Loop on low confidence)
                           │                    │
                    ┌──────┴──────┐             │
                    ▼             ▼             │
                  PASS          FAIL ───────────┘
                    │
                    ▼
              ┌───────────┐
              │Synthesizer│
              └─────┬─────┘
                    │
                    ▼
                   END
    """
    builder = StateGraph(ResearchState)

    # 1. Add all nodes
    builder.add_node("planner", planner_node)
    builder.add_node("industry_researcher", industry_researcher_node)
    builder.add_node("academic_researcher", academic_researcher_node)
    builder.add_node("counterclaim_researcher", counterclaim_researcher_node)
    builder.add_node("fact_checker", fact_checker_node)
    builder.add_node("synthesizer", synthesizer_node)

    # 2. Parallel Fan-Out: Planner triggers all 3 specialized researchers concurrently
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "industry_researcher")
    builder.add_edge("planner", "academic_researcher")
    builder.add_edge("planner", "counterclaim_researcher")

    # 3. Parallel Fan-In: All researchers pipe their results into the Fact Checker
    builder.add_edge("industry_researcher", "fact_checker")
    builder.add_edge("academic_researcher", "fact_checker")
    builder.add_edge("counterclaim_researcher", "fact_checker")

    # 4. Conditional Edge: Fact checker decides whether to loop back or synthesize
    builder.add_conditional_edges(
        "fact_checker",
        should_continue,
        {
            "industry_researcher": "industry_researcher",
            "synthesizer": "synthesizer"
        }
    )

    # 5. Synthesizer produces final output and ends execution
    builder.add_edge("synthesizer", END)

    # 6. Checkpointing for persistence (Phase 6)
    if checkpointer is None:
        checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)
