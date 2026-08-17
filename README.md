# Evidence-First Research Agent 🔬

An advanced, modular **LangGraph-based research agent** that decomposes broad research questions into parallel sub-tasks, retrieves external live web evidence, verifies claims using a dedicated Fact-Checker, and dynamically iterates before synthesizing an executive, cited Markdown report.

---

## 📌 The Core Concept & Mental Model

Traditional research chatbots dump web search snippets straight into an LLM prompt. This results in hallucinations, weak citations, and zero validation.

This project implements an **Evidence-First Architecture**:
1. **Deterministic State Flow**: All agent data is stored in a structured `TypedDict` state schema.
2. **Specialized Parallelism**: The planner triggers concurrent specialized researcher nodes (Industry, Academic, Counterclaims).
3. **Structured Evidence Separation**: We separate *raw web pages* from *atomic factual claims and evidence snippets*.
4. **Fact Checking & Dynamic Looping**: A Fact Checker evaluates each claim against evidence. If claims fail validation, a conditional edge loops back to re-research missing information.
5. **Persistence**: LangGraph memory checkpoints capture state snapshots for thread resumption and audits.

---

## 🗺️ Graph Topology

```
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
                    └──────┬──────┘             │ (Loop back if confidence < 0.65)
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
```

---

## 📂 Codebase Breakdown

```
research_agent/
├── src/
│   ├── __init__.py
│   ├── state.py       # ResearchState TypedDict + Pydantic schemas (Evidence, Verification, Plan)
│   ├── nodes.py       # Pure node functions (Planner, Specialized Researchers, Fact Checker, Synthesizer)
│   ├── tools.py       # Live web tools (DuckDuckGo search & BeautifulSoup web scraper)
│   └── graph.py       # StateGraph topology, fan-out/fan-in wiring, and checkpointer
├── main.py            # CLI entry point to run the agent
├── app.py             # Streamlit Interactive Dashboard
├── requirements.txt   # Core dependencies
└── README.md          # Project documentation & explanation guide
```

---

## 🎓 How to Explain Each Component (Interview & Presentation Guide)

### 1. `src/state.py` (Structured State & Reducers)
- **Why TypedDict?** LangGraph passes a shared state dictionary across all nodes.
- **Why `Annotated[List, operator.add]`?** When multiple researcher nodes run in parallel, using `operator.add` tells LangGraph to *merge* their evidence lists together rather than overwriting each other.
- **Why Pydantic?** We use `pydantic.BaseModel` with `llm.with_structured_output(...)` to enforce that the LLM returns schema-valid JSON for plans, evidence, and verification scores.

### 2. `src/tools.py` (Tools)
- `search_web`: Uses DuckDuckGo search to retrieve real-world results without requiring a paid API key.
- `fetch_page`: Uses `requests` and `BeautifulSoup` to strip HTML clutter and extract clean article text for evidence grounding.

### 3. `src/nodes.py` (Units of Work)
- **`planner_node`**: Deconstructs the user query into 3 distinct angles (Industry, Academic, Counterclaims).
- **`industry_researcher_node`, `academic_researcher_node`, `counterclaim_researcher_node`**: Each searches for its specific domain, scrapes pages, and extracts atomic claims with confidence ratings.
- **`fact_checker_node`**: Acts as an impartial auditor. Checks if the extracted quote actually supports the claim. If confidence < 0.65 or unsupported, it marks it as `missing_information`.
- **`should_continue` (Conditional Router)**: If missing information exists and iteration limit has not been exceeded, loops back to the researcher; otherwise proceeds to synthesis.
- **`synthesizer_node`**: Compiles verified evidence into an executive report with numbered inline citations (`[1]`, `[2]`) and references.

### 4. `src/graph.py` (State Machine & Persistence)
- Combines the nodes with `StateGraph(ResearchState)`.
- Connects parallel fan-out (`planner` -> researchers) and fan-in (researchers -> `fact_checker`).
- Uses `MemorySaver` checkpointer so each research session is tracked by a unique `thread_id`.

---

## 🚀 Quickstart Guide

### 1. Setup & Environment
```powershell
# Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys
Copy `.env.example` to `.env` and add your Gemini or OpenAI API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run via CLI
```powershell
.venv\Scripts\python main.py "Will AI coding agents replace junior developers?"
```

### 4. Run the Streamlit UI
```powershell
.venv\Scripts\streamlit run app.py
```

---

## 📊 Summary of Phases Completed

- [x] **Phase 1**: Base LangGraph state, linear nodes, and state machine skeleton.
- [x] **Phase 2**: Real web tools (`search_web` and `fetch_page`).
- [x] **Phase 3**: Structured evidence extraction (claims, evidence snippets, confidence, source URLs).
- [x] **Phase 4**: Fact Checker node with conditional routing & re-research loops.
- [x] **Phase 5**: Parallel specialized researchers (Industry, Academic, Counterclaims) with `operator.add` reducers.
- [x] **Phase 6**: Session checkpointer persistence via `MemorySaver` and `thread_id`.
- [x] **Phase 7**: Streamlit interactive UI dashboard (`app.py`).
- [x] **Phase 8**: LangSmith tracing integration & `.env.example`.
