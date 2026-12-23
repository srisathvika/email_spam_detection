from __future__ import annotations
import streamlit as st
import pandas as pd
from src.data import load_email_sample
from src.model import train_model
from src.workflow import run_workflow
from src.config import STREAM_LIMIT, LABEL_MAP, DEFAULT_OLLAMA_MODEL, OLLAMA_HOST

st.set_page_config(page_title="Email Spam Detection", page_icon="🛡️", layout="wide")
st.title("Email Spam Detection — Multi-Agent Intelligent System")

@st.cache_resource(show_spinner=False)
def get_trained_system(limit: int):
    data = load_email_sample(limit)
    model, metrics = train_model(data)
    return data, model, metrics

with st.sidebar:
    st.header("Dataset and model")
    limit = st.select_slider("Maximum balanced sample size", options=[3000, 6000, 9000, 12000], value=STREAM_LIMIT)
    st.caption("The dataset is streamed from Hugging Face. The loader scans the stream to find all classes, then keeps only a balanced sample in memory; it does not save the full dataset locally.")
    if st.button("Clear cached model"):
        get_trained_system.clear()
        st.rerun()
    st.divider()
    st.header("Local LLM settings")
    use_llm = st.toggle("Enable Ollama LLM analysis", value=True)
    ollama_model = st.text_input("Ollama model name", value=DEFAULT_OLLAMA_MODEL)
    st.caption(f"Ollama host: {OLLAMA_HOST}")
    st.caption("The LLM provides contextual explanation; it does not replace the classifier or make the final decision.")
    st.code("ollama pull qwen2.5:3b", language="powershell")
    st.code("ollama serve", language="powershell")

try:
    with st.spinner("Scanning the Hugging Face stream for all classes, selecting a balanced sample, and training the classifier. The first load may take several minutes..."):
        data, model, metrics = get_trained_system(limit)
except Exception as exc:
    st.error(f"Could not load/train the model: {exc}")
    st.info("The loader now scans the streamed dataset to avoid taking only the first (label-sorted) class. Check your internet connection and confirm that the Hugging Face dataset is reachable. See the detailed error above if the dataset schema has changed.")
    st.stop()

st.subheader("Model evaluation")
cols = st.columns(5)
values = [f"{len(data):,}", f"{metrics['accuracy']:.3f}", f"{metrics['macro_precision']:.3f}", f"{metrics['macro_recall']:.3f}", f"{metrics['macro_f1']:.3f}"]
for col, label, value in zip(cols, ["Streamed records", "Accuracy", "Macro precision", "Macro recall", "Macro F1"], values):
    col.metric(label, value)
with st.expander("Dataset sample and class distribution"):
    counts = data["label"].value_counts().sort_index().rename(index=LABEL_MAP).rename("records")
    st.bar_chart(counts)
    st.dataframe(data.head(10), use_container_width=True)
with st.expander("Confusion matrix and classification report"):
    cm = pd.DataFrame(metrics["confusion_matrix"], index=metrics["label_names"], columns=metrics["label_names"])
    st.write("Rows = actual class; columns = predicted class")
    st.dataframe(cm, use_container_width=True)
    st.dataframe(pd.DataFrame(metrics["classification_report"]).T.round(3), use_container_width=True)

st.divider()
st.subheader("Test an email")
with st.form("email_form"):
    subject = st.text_input("Subject", placeholder="Example: Urgent account verification")
    sender = st.text_input("Sender address (optional)", placeholder="security@example.test")
    email_text = st.text_area("Email body", height=190, placeholder="Paste a fictional sample email here...")
    submitted = st.form_submit_button("Analyse email", type="primary")

if submitted:
    if not email_text.strip() and not subject.strip():
        st.error("Enter an email subject or body before analysis.")
    else:
        with st.spinner("LangGraph agents are analysing the message..."):
            result = run_workflow(model, email_text, subject, sender, use_llm=use_llm, ollama_model=ollama_model.strip() or DEFAULT_OLLAMA_MODEL)
        st.subheader("Supervisor decision")
        st.metric("Recommended route", result["final_decision"])
        st.write(result["decision_reason"])
        st.markdown("**Route comparison**")
        comparison_cols = st.columns(2)
        comparison_cols[0].metric("Classifier-only baseline", result["classifier_only_decision"])
        comparison_cols[1].metric("Integrated multi-agent route", result["final_decision"])
        st.caption(result["comparison_note"])
        left, right = st.columns(2)
        with left:
            st.markdown("**NLP Analysis Agent — TF-IDF + Random Forest**")
            st.write(f"Predicted class: **{result['nlp_result']['label']}**")
            st.write(f"Model confidence: **{result['nlp_result']['confidence']:.1%}**")
            st.json(result["nlp_result"]["probabilities"])
        with right:
            st.markdown("**Threat Intelligence Agent — local demonstration rules**")
            st.json(result["threat_result"])
        st.markdown("**LLM Analysis Agent — local Ollama**")
        llm = result["llm_result"]
        if llm.get("available"):
            st.success(f"{llm.get('status')} Model: {llm.get('model')}")
            st.write(f"Possible social-engineering signals: **{'Yes' if llm.get('suspicious') else 'Not identified'}**")
            st.write(f"Suggested human review: **{'Yes' if llm.get('recommended_review') else 'No'}**")
            st.write("Potential tactics:", ", ".join(llm.get("tactics", [])) or "None returned")
            st.write(llm.get("explanation", ""))
        elif llm.get("enabled"):
            st.warning(llm.get("status"))
            st.caption(llm.get("explanation"))
            st.info("The Random Forest and rule-based threat checks still ran. Start Ollama and ensure the selected model is downloaded to enable this agent.")
        else:
            st.info(llm.get("status"))
        st.markdown("**Ingestion Agent**")
        st.write(f"Extracted URLs: {len(result.get('extracted_urls', []))}")
        if result.get("extracted_domains"):
            st.write(", ".join(result["extracted_domains"]))
        with st.expander("Supervisor evidence summary"):
            st.json(result["supervisor_evidence"])
        st.info(f"Human review required: {result['requires_human_review']} | External action executed: {result['external_action_executed']}")
        st.caption("All routing is advisory. No email was moved, blocked, deleted, or quarantined.")

st.divider()
st.subheader("Agent workflow")
st.code("START → Ingestion Agent → { NLP Analysis Agent + Threat Intelligence Agent + LLM Analysis Agent } → Supervisor Agent → END", language="text")
st.caption("The three analysis branches run after ingestion and join at the supervisor. The LLM provides contextual evidence only; deterministic model and heuristic signals remain primary. The dataset sample is class-balanced for model evaluation, so its class proportions do not represent real-world email prevalence.")
