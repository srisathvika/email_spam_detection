# Email Spam Detection — CN7050 Intelligent Systems

An educational multi-agent email-text analysis prototype built with Streamlit, LangGraph, Hugging Face streaming, TF-IDF, Random Forest and an optional local Ollama LLM.

## Scope and safety

This is a coursework prototype, not a production email security gateway. It does **not** connect to IMAP/SMTP, inspect real routing headers or attachments, authenticate users, call commercial/global threat-intelligence services, quarantine messages, or retrain itself from user feedback. The threat-intelligence component uses a small local demonstration indicator list and transparent URL/TLD heuristics only. The LLM runs locally through Ollama when enabled; it provides contextual analysis and explanation, not the final security decision. The results screen also compares a classifier-only counterfactual route with the integrated multi-agent route. This is an illustrative rule comparison, not a second trained model or a controlled experiment proving that the LLM improves accuracy. The UI never executes an external email action. Use fictional or de-identified examples only.

## Dataset

The project streams from `locuoco/the-biggest-spam-ham-phish-email-dataset-300000` on Hugging Face. The dataset card describes three classes: `0 = Ham/Legitimate`, `1 = Phish/Phishing`, `2 = Spam`. The application uses `streaming=True` and performs a single streaming pass with class-wise reservoir sampling. This is necessary because the source CSV is label-ordered: taking the first 3,000–12,000 rows can contain only class 0 (Ham), which cannot be used for stratified three-class training. The loader retains only the requested balanced sample in memory and does not save the full dataset locally. However, it scans the stream to the end, so the first load may take longer and transfer the streamed records. The resulting balanced sample is useful for coursework evaluation but does not preserve real-world class prevalence. The dataset currently provides message text and labels, not a complete set of real sender-IP, routing-header, attachment, or user-action fields. Sender and URL fields entered in the UI are analysed by simple rules, not learned metadata models.

Dataset page: https://huggingface.co/datasets/locuoco/the-biggest-spam-ham-phish-email-dataset-300000

## Agents and workflow

1. **Ingestion Agent** — normalises subject/sender/body, extracts URL-like strings and sender domain.
2. **NLP Analysis Agent** — applies TF-IDF + Random Forest and returns three class probabilities.
3. **Threat Intelligence Agent** — checks a small local demo list and basic TLD/URL indicators. This is not a live feed or reputation service.
4. **LLM Analysis Agent** — calls a local Ollama model to identify possible social-engineering signals and explain evidence. It does not independently classify an email as safe or make the final routing decision.
5. **Supervisor Agent** — combines the Random Forest result, transparent threat heuristics and optional LLM review signal into an advisory route. Phishing and Spam receive distinct recommendation labels; a matched demonstration domain takes priority as a quarantine recommendation, while URL heuristics or an LLM review flag can request human review.
6. **LangGraph** — runs ingestion, branches to NLP, threat and LLM analysis, then joins at the supervisor.

The requested PySpark, REST API, OAuth2, TLS, RBAC, IMAP/SMTP and enterprise quarantine architecture are future production extensions, not implemented components in this prototype.

## Setup — macOS

Install Python 3.10–3.12, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install Ollama from https://ollama.com/download/mac. Then:

```bash
ollama pull qwen2.5:3b
ollama serve
```

If Ollama is already running as a background service, `ollama serve` may report that the port is in use; leave the existing service running. In a second Terminal window, activate the environment and run:

```bash
cd email_spam_detection
source .venv/bin/activate
streamlit run app.py
```

## Setup — Windows PowerShell

Install Python 3.10–3.12 and Ollama from https://ollama.com/download/windows. Open PowerShell in the extracted project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:3b
```

Ollama normally runs as a background application on Windows. If it is not running, start it from the Start menu or run `ollama serve` in a separate PowerShell window. Then:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Run without Ollama

The Random Forest and threat-heuristic workflow can run without Ollama. Turn off **Enable Ollama LLM analysis** in the sidebar. If enabled but Ollama is unavailable, the app reports the LLM branch as unavailable and continues with the other branches.

## Ollama configuration

- Default model: `qwen2.5:3b`; performance depends on available RAM/CPU/GPU.
- Default host: `http://localhost:11434`.
- Override with environment variables `OLLAMA_MODEL` and `OLLAMA_HOST`.
- Email text is sent to the local Ollama service only when LLM analysis is enabled. No hosted LLM API is configured.

## Supervisor routing and route comparison

The supervisor applies this priority order: (1) a match in the local demonstration domain list produces a **Quarantine recommendation**; (2) a Random Forest Phishing prediction produces a **Phishing recommendation**; (3) a Spam prediction with confidence of at least 0.60 produces a **Spam recommendation**; (4) a URL/domain heuristic risk score of at least 0.20 produces **Human review**; (5) an available Ollama warning can also produce **Human review**; otherwise the result is **Inbox candidate**. These are advisory labels only. No message is moved or quarantined.

The route comparison displays a classifier-only baseline derived from the Random Forest label/confidence alongside the integrated route. The integrated route also considers local threat heuristics and the optional Ollama review signal. It is a counterfactual explanation for one email, not a separate model, not a controlled ablation study, and not evidence of improved predictive accuracy.

## Evaluation

A class-balanced reservoir sample is selected in one streaming pass, deduplicated by exact text/label pair, then split using stratified 80% training and 20% testing with random state 42. TF-IDF uses unigrams and bigrams, maximum 8,000 features; Random Forest uses 180 class-weighted trees. Accuracy, macro precision, macro recall, macro F1, per-class report and confusion matrix are shown in the app. Report only metrics from your actual run.

Evaluate the LLM separately on a manually reviewed set of synthetic test emails: assess explanation relevance, unsupported claims and consistency. Do not treat LLM explanations as ground-truth labels or combine them with classifier accuracy.

## Limitations and ethics

- Dataset labels and language coverage may not represent current enterprise email traffic.
- Text classification can miss novel attacks and falsely flag legitimate messages.
- Local indicator/TLD checks are demonstration heuristics, not a live threat-intelligence feed.
- The model does not validate sender identity, SPF, DKIM, DMARC, IP reputation, attachments or link destinations.
- LLM explanations may be incorrect or influenced by prompt injection. The prompt treats email content as untrusted and LLM output is supporting evidence only.
- No automated quarantine or destructive action is performed. Human review remains necessary.
- Do not submit real confidential, personal or commercially sensitive emails.

## Tests

```bash
python -m pytest -q
```

## Troubleshooting: fewer than two classes

The earlier loader used `stream.take(limit)`. The Hugging Face CSV is ordered by label, so its first rows may all be class 0 (Ham). The updated loader scans the iterable stream and uses deterministic class-wise reservoir sampling to collect examples from all three labels. Clear Streamlit's cached model after replacing the files or restart the app. The first load can take several minutes because the loader must reach the later class blocks in the stream.

If a previous run is still active, stop Streamlit with `Ctrl+C`, replace/extract the updated project, reactivate the virtual environment, and run `streamlit run app.py` again.
