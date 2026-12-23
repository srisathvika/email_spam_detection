from __future__ import annotations
from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END
from .agents import ingestion_agent, nlp_analysis_agent, threat_intelligence_agent, llm_analysis_agent, supervisor_agent

class EmailState(TypedDict, total=False):
    email_text: str
    subject: str
    sender: str
    model: Any
    use_llm: bool
    ollama_model: str
    normalised_text: str
    extracted_urls: list
    extracted_domains: list
    sender_domain: str
    nlp_result: dict
    threat_result: dict
    llm_result: dict
    final_decision: str
    decision_reason: str
    classifier_only_decision: str
    comparison_note: str
    supervisor_evidence: dict
    requires_human_review: bool
    external_action_executed: bool


def build_workflow():
    graph = StateGraph(EmailState)
    graph.add_node("ingestion_agent", ingestion_agent)
    graph.add_node("nlp_analysis_agent", nlp_analysis_agent)
    graph.add_node("threat_intelligence_agent", threat_intelligence_agent)
    graph.add_node("llm_analysis_agent", llm_analysis_agent)
    graph.add_node("supervisor_agent", supervisor_agent)
    graph.add_edge(START, "ingestion_agent")
    graph.add_edge("ingestion_agent", "nlp_analysis_agent")
    graph.add_edge("ingestion_agent", "threat_intelligence_agent")
    graph.add_edge("ingestion_agent", "llm_analysis_agent")
    # Wait for all three parallel branches before running the supervisor.
    graph.add_edge(["nlp_analysis_agent", "threat_intelligence_agent", "llm_analysis_agent"], "supervisor_agent")
    graph.add_edge("supervisor_agent", END)
    return graph.compile()


def run_workflow(model, email_text: str, subject: str = "", sender: str = "", use_llm: bool = True, ollama_model: str = "qwen2.5:3b"):
    return build_workflow().invoke({
        "model": model, "email_text": email_text, "subject": subject, "sender": sender,
        "use_llm": use_llm, "ollama_model": ollama_model,
    })
