from src.agents import ingestion_agent, threat_intelligence_agent, llm_analysis_agent, supervisor_agent


def test_ingestion_extracts_url_and_sender_domain():
    out = ingestion_agent({"email_text": "Visit https://phishing.test/login", "sender": "alert@sample.org"})
    assert "phishing.test" in out["extracted_domains"]
    assert out["sender_domain"] == "sample.org"


def test_demo_indicator_match():
    base = ingestion_agent({"email_text": "Please visit https://phishing.test/login"})
    out = threat_intelligence_agent(base)
    assert "phishing.test" in out["threat_result"]["matched_demo_domains"]


def test_llm_disabled_does_not_call_ollama():
    out = llm_analysis_agent({"use_llm": False})
    assert out["llm_result"]["enabled"] is False
    assert out["llm_result"]["available"] is False


def test_supervisor_can_recommend_review_from_llm():
    state = {
        "nlp_result": {"label": "Legitimate", "confidence": 0.8},
        "threat_result": {"matched_demo_domains": [], "heuristic_risk": 0.0},
        "llm_result": {"available": True, "suspicious": True, "recommended_review": True},
    }
    result = supervisor_agent(state)
    assert result["final_decision"] == "Human review"
    assert result["external_action_executed"] is False


def test_phishing_has_distinct_supervisor_route_and_evidence():
    state = {
        "nlp_result": {"label": "Phishing", "confidence": 0.641},
        "threat_result": {
            "matched_demo_domains": [], "suspicious_tld_domains": [],
            "heuristic_risk": 0.0, "source": "test rules",
        },
        "llm_result": {
            "enabled": True, "available": True, "suspicious": True,
            "recommended_review": True, "tactics": ["urgency"],
            "explanation": "Urgency wording detected.",
        },
    }
    result = supervisor_agent(state)
    assert result["final_decision"] == "Phishing recommendation"
    assert result["classifier_only_decision"] == "Phishing recommendation"
    assert result["supervisor_evidence"]["classifier"]["predicted_class"] == "Phishing"
    assert result["supervisor_evidence"]["local_llm"]["tactics"] == ["urgency"]
    assert result["external_action_executed"] is False


def test_spam_route_remains_distinct_from_phishing():
    state = {
        "nlp_result": {"label": "Spam", "confidence": 0.81},
        "threat_result": {"matched_demo_domains": [], "suspicious_tld_domains": [], "heuristic_risk": 0.0},
        "llm_result": {"enabled": False, "available": False},
    }
    result = supervisor_agent(state)
    assert result["final_decision"] == "Spam recommendation"
    assert result["classifier_only_decision"] == "Spam recommendation"
