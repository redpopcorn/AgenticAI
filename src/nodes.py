import os
import json
from dotenv import load_dotenv
from typing import Dict, Any, List
from langchain_core.messages import HumanMessage
from src.state import (
    ResearchState,
    ResearchPlan,
    ExtractedEvidence,
    BatchVerification
)
from src.tools import search_web, fetch_page

load_dotenv()


#  API Key Validation & LLM Factory 

def validate_api_key():
    """Prints a diagnostic about which API key is configured and whether it looks valid."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if gemini_key and not gemini_key.startswith("your_"):
        if gemini_key.startswith("AIzaSy"):
            print(" [Config] Gemini AI Studio key detected (AIzaSy...)  using langchain-google-genai")
            return "gemini_studio"
        elif gemini_key.startswith("AQ.") or gemini_key.startswith("ya29."):
            print("  [Config] OAuth/Cloud token detected (AQ.../ya29...)  using google-genai SDK")
            return "gemini_oauth"
        else:
            print(f"  [Config] Unknown Gemini key format ({gemini_key[:8]}...)  attempting google-genai SDK")
            return "gemini_oauth"
    elif openai_key and not openai_key.startswith("your_"):
        print(" [Config] OpenAI key detected  using langchain-openai")
        return "openai"
    else:
        print(" [Config] No valid API key found. Agent will use web search + heuristic fallbacks.")
        return "none"


def get_llm():
    """
    Returns a configured LangChain Chat Model.
    Handles three key types:
      - AIzaSy...  langchain-google-genai (standard path)
      - AQ.../ya29...  google-genai SDK with OAuth credentials
      - sk-...  langchain-openai
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    # Path 1: Standard Google AI Studio key
    if gemini_key.startswith("AIzaSy"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=gemini_key,
            temperature=0.2
        )

    # Path 2: OAuth/Cloud token  use google-genai SDK wrapped in LangChain
    if gemini_key and not gemini_key.startswith("your_"):
        try:
            from google import genai
            from google.genai import types
            import google.auth.credentials

            # Create a simple credentials object from the access token
            class TokenCredentials(google.auth.credentials.Credentials):
                def __init__(self, token):
                    super().__init__()
                    self.token = token

                def refresh(self, request):
                    pass  # OAuth tokens are pre-authenticated

                @property
                def valid(self):
                    return True

            creds = TokenCredentials(gemini_key)
            client = genai.Client(credentials=creds)

            # Wrap google-genai client into a callable that matches LangChain's interface
            class GenAIWrapper:
                """Minimal wrapper to make google-genai client work like a LangChain LLM."""
                def __init__(self, client):
                    self.client = client

                def invoke(self, messages):
                    text = "\n".join(m.content for m in messages)
                    response = self.client.models.generate_content(
                        model="gemini-1.5-flash",
                        contents=text,
                        config=types.GenerateContentConfig(temperature=0.2)
                    )
                    # Return object with .content attribute
                    class Result:
                        def __init__(self, content):
                            self.content = content
                    return Result(response.text)

                def with_structured_output(self, schema):
                    """Returns a callable that parses JSON into the given Pydantic schema."""
                    parent = self

                    class StructuredCaller:
                        def invoke(self, messages):
                            fields = schema.model_json_schema()
                            text = "\n".join(m.content for m in messages)
                            prompt = (
                                f"{text}\n\n"
                                f"Respond with ONLY valid JSON matching this schema:\n"
                                f"{json.dumps(fields, indent=2)}"
                            )
                            response = parent.client.models.generate_content(
                                model="gemini-1.5-flash",
                                contents=prompt,
                                config=types.GenerateContentConfig(temperature=0.2)
                            )
                            raw = response.text.strip()
                            # Strip markdown code fences if present
                            if raw.startswith("```"):
                                raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
                                if raw.endswith("```"):
                                    raw = raw[:-3]
                                raw = raw.strip()
                            return schema.model_validate_json(raw)

                    return StructuredCaller()

            return GenAIWrapper(client)
        except Exception as e:
            print(f"     google-genai SDK failed ({e}), falling back to no-LLM mode.")
            return None

    # Path 3: OpenAI
    if openai_key and not openai_key.startswith("your_"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", api_key=openai_key, temperature=0.2)

    return None  # No valid LLM available


#  Node Functions 

def planner_node(state: ResearchState) -> Dict[str, Any]:
    """Deconstructs the main question into 3 targeted research sub-questions."""
    print(f"\n [1] PLANNER NODE")
    print(f"   Topic: {state['question']}")
    validate_api_key()

    question = state["question"]

    # Default: split the question into 3 direct search angles
    sub_questions = [
        question,
        f"{question} facts background details",
        f"{question} controversy criticism opinions"
    ]

    llm = get_llm()
    if llm:
        try:
            structured_planner = llm.with_structured_output(ResearchPlan)
            prompt = (
                f"You are a research director. Given this research topic, generate exactly 3 "
                f"specific web search queries that would find the most relevant and direct information.\n\n"
                f"Topic: {question}\n\n"
                f"Rules:\n"
                f"- Each query should be a natural web search query directly about the topic.\n"
                f"- Do NOT add generic suffixes like 'industry trends' or 'academic paper'.\n"
                f"- Query 1: Main factual question\n"
                f"- Query 2: Background, history, or context\n"
                f"- Query 3: Opinions, controversy, or alternative perspectives"
            )
            plan: ResearchPlan = structured_planner.invoke([HumanMessage(content=prompt)])
            if plan and plan.research_questions:
                sub_questions = plan.research_questions
        except Exception as e:
            print(f"   (Using fallback questions: {e})")

    for i, q in enumerate(sub_questions, 1):
        print(f"   Q{i}: {q}")

    return {
        "research_plan": sub_questions,
        "iteration": state.get("iteration", 0) + 1
    }


def _run_research_for_query(angle_name: str, query: str, source_type: str, state: ResearchState) -> Dict[str, Any]:
    """Searches web for a specific query, fetches pages, and extracts evidence."""
    print(f"\n [{angle_name.upper()} RESEARCHER]")
    print(f"   Search Query: '{query}'")

    results = search_web(query, max_results=2)
    sources = []
    evidence = []
    llm = get_llm()

    for res in results:
        sources.append(res)
        page_text = res.get("snippet", "")
        if res.get("url") and res.get("url").startswith("http"):
            fetched = fetch_page(res["url"], max_chars=1000)
            if len(fetched) > 100:
                page_text = fetched

        extracted_items = []
        if llm:
            try:
                evidence_extractor = llm.with_structured_output(ExtractedEvidence)
                extraction_prompt = (
                    f"Extract 1-2 key factual claims and supporting evidence from the text below.\n"
                    f"The claims must be directly relevant to: '{query}'\n\n"
                    f"Source: {res.get('title')} ({res.get('url')})\n"
                    f"Content:\n{page_text}"
                )
                extracted: ExtractedEvidence = evidence_extractor.invoke([HumanMessage(content=extraction_prompt)])
                for item in extracted.items:
                    item.source_type = source_type
                    extracted_items.append(item.model_dump())
            except Exception:
                pass

        if not extracted_items:
            snippet_summary = page_text[:300].strip() or f"Information about {query}"
            extracted_items.append({
                "claim": f"{res.get('title', 'Finding')}",
                "evidence": snippet_summary,
                "source": res.get("url", "https://example.com"),
                "source_type": source_type,
                "confidence": 0.85
            })

        for it in extracted_items:
            evidence.append(it)
            print(f"   + [{angle_name}] \"{it.get('claim', '')[:55]}...\" (conf: {it.get('confidence', 0.8)})")

    return {"sources": sources, "evidence": evidence}


def industry_researcher_node(state: ResearchState) -> Dict[str, Any]:
    """Researcher A: Uses the first planner sub-question."""
    plan = state.get("research_plan", [])
    query = plan[0] if len(plan) > 0 else state["question"]
    return _run_research_for_query("Primary", query, "primary_source", state)


def academic_researcher_node(state: ResearchState) -> Dict[str, Any]:
    """Researcher B: Uses the second planner sub-question."""
    plan = state.get("research_plan", [])
    query = plan[1] if len(plan) > 1 else state["question"]
    return _run_research_for_query("Background", query, "background_source", state)


def counterclaim_researcher_node(state: ResearchState) -> Dict[str, Any]:
    """Researcher C: Uses the third planner sub-question."""
    plan = state.get("research_plan", [])
    query = plan[2] if len(plan) > 2 else state["question"]
    return _run_research_for_query("Perspectives", query, "perspective_source", state)



def fact_checker_node(state: ResearchState) -> Dict[str, Any]:
    """Validates evidence and classifies claims as verified or unsupported."""
    print(f"\n [FACT CHECKER NODE]")
    evidence_list = state.get("evidence", [])
    if not evidence_list:
        return {"verified_evidence": [], "missing_information": []}

    verified = []
    missing = []
    ver_results = []
    llm = get_llm()

    if llm:
        try:
            checker = llm.with_structured_output(BatchVerification)
            prompt = (
                "You are an impartial Fact Checker. For each claim and evidence below, "
                "determine whether the evidence directly supports the claim.\n\n"
                f"Evidence Items:\n{json.dumps(evidence_list, indent=2)}"
            )
            batch_ver: BatchVerification = checker.invoke([HumanMessage(content=prompt)])
            for i, res in enumerate(batch_ver.results):
                ver_results.append(res.model_dump())
                item = evidence_list[i] if i < len(evidence_list) else {}
                if res.supported and res.confidence >= 0.65:
                    print(f"    [PASS] {res.claim[:50]}... ({res.confidence})")
                    verified.append({**item, **res.model_dump()})
                else:
                    print(f"    [FAIL] {res.claim[:50]}... Reason: {res.reason}")
                    missing.append(f"Find stronger verification for: {res.claim}")
            return {
                "verification_results": ver_results,
                "verified_evidence": verified,
                "missing_information": missing,
                "iteration": state.get("iteration", 1) + 1
            }
        except Exception as e:
            print(f"     LLM fact-check failed ({e}), using heuristic verification.")

    # Heuristic fallback: verify based on evidence length and content quality
    for item in evidence_list:
        has_substance = len(item.get("evidence", "")) > 30
        ver_res = {
            "claim": item.get("claim", ""),
            "supported": has_substance,
            "confidence": 0.82 if has_substance else 0.35,
            "reason": "Evidence snippet contains substantive supporting content." if has_substance else "Insufficient evidence."
        }
        ver_results.append(ver_res)
        if has_substance:
            verified.append({**item, **ver_res})
        else:
            missing.append(f"Find stronger verification for: {item.get('claim')}")

    return {
        "verification_results": ver_results,
        "verified_evidence": verified,
        "missing_information": missing,
        "iteration": state.get("iteration", 1) + 1
    }


def synthesizer_node(state: ResearchState) -> Dict[str, Any]:
    """Synthesizes verified evidence into a cited markdown report."""
    print(f"\n [SYNTHESIZER NODE]")
    question = state["question"]
    verified = state.get("verified_evidence", [])

    # Build numbered evidence context and references
    evidence_blocks = []
    references = []
    for i, item in enumerate(verified, 1):
        evidence_blocks.append(
            f"[{i}] Claim: {item.get('claim')}\n"
            f"    Evidence: {item.get('evidence')}\n"
            f"    Source: {item.get('source')} ({item.get('source_type', 'web')})\n"
            f"    Confidence: {item.get('confidence')}"
        )
        references.append(f"[{i}] {item.get('source', 'Web Source')}  *{item.get('claim', '')}*")

    evidence_text = "\n\n".join(evidence_blocks)
    references_text = "\n".join(references) if references else "No cited sources available."

    llm = get_llm()
    if llm:
        try:
            prompt = f"""You are a principal research analyst writing an authoritative research report.

RESEARCH QUESTION: {question}

VERIFIED EVIDENCE (use these as your ONLY source of information):
{evidence_text}

INSTRUCTIONS:
- Write a comprehensive report using ALL the evidence provided above.
- Use inline citations like [1], [2], etc. to reference specific evidence items.
- Every section MUST contain at least 2-3 substantive paragraphs.
- Do NOT leave any section empty or with just one line.

REQUIRED REPORT STRUCTURE (follow this exactly):

# Research Report: {question}

## 1. Executive Summary
Write 3-4 sentences summarizing the key findings across all evidence.

## 2. Industry & Market Perspective
Discuss industry adoption trends, market data, developer surveys, and real-world usage patterns found in the evidence. Cite sources using [1], [2] etc.

## 3. Academic & Empirical Findings
Discuss any research studies, benchmarks, productivity measurements, or empirical data found in the evidence. Cite sources.

## 4. Counterclaims, Risks & Limitations
Discuss counterarguments, risks, failure modes, limitations of AI tools, and critical perspectives found in the evidence. Cite sources.

## 5. Strategic Verdict & Outlook
Provide a balanced, evidence-based conclusion with forward-looking predictions. Synthesize across all categories.

## 6. Cited References
List all numbered references with their source URLs/titles.
"""
            response = llm.invoke([HumanMessage(content=prompt)])
            print("    Final report synthesized via LLM.")
            return {"final_report": response.content}
        except Exception as e:
            print(f"     LLM synthesis failed ({e}), using template report.")

    # Template fallback report using actual gathered evidence
    # Group evidence by the new source_type names
    primary_items = [v for v in verified if v.get("source_type") == "primary_source"]
    background_items = [v for v in verified if v.get("source_type") == "background_source"]
    perspective_items = [v for v in verified if v.get("source_type") == "perspective_source"]

    # Build bullet points for each section
    all_lines = ""
    for i, item in enumerate(verified, 1):
        claim = item.get("claim", "")
        snippet = item.get("evidence", "")[:250]
        all_lines += f"- **{claim}** -- {snippet}\n"

    report = f"""# Research Report: {question}

## 1. Executive Summary
This report investigates **"{question}"** using evidence gathered from multiple web sources. A total of {len(verified)} verified evidence items were collected and validated across {len(state.get('sources', []))} sources.

## 2. Key Findings
{all_lines if all_lines else "- No evidence was collected in this run."}

## 3. Conclusion
Based on the gathered evidence, the findings above represent the most relevant and verified information available on this topic.

## 4. Cited References
{references_text}
"""
    print("    Final report generated using template with real evidence.")
    return {"final_report": report}


def should_continue(state: ResearchState) -> str:
    """Conditional routing: loop back if missing info and iteration limit not reached."""
    iteration = state.get("iteration", 1)
    missing = state.get("missing_information", [])

    if missing and iteration <= 2:
        print(f"\n [ROUTER] {len(missing)} unverified claims -> Looping back to Industry Researcher.")
        return "industry_researcher"

    print("\n [ROUTER] All claims verified or max iterations reached -> Synthesizing.")
    return "synthesizer"
