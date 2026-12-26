# Cred Domain Support Agent (LangGraph) — Capstone Project

**Track:** Banking & FinTech (Cred)  
**Orchestration Engine:** LangGraph (StateGraph; each request runs start to finish, without checkpoints)  
**Execution Modes:**
- **Offline `mock` mode:** Default. Needs no API keys and never calls an online AI. The small search model (`all-MiniLM-L6-v2`) must already be downloaded.
- **Online AI:** Optional, via Groq, OpenAI (`GPT-4o-mini`) or Google Gemini (`Gemini Flash`). Your masked question is sent to the service you choose.

---

## 1. Executive Summary & Track Declaration

This repository contains the **Cred Domain Support Agent**, a capstone project that demonstrates a support assistant for lending operations. It uses made-up loan data and is not ready for real customers. The agent delivers two core capabilities:
1. **Policy Support (RAG):** Answers lending, credit card, and regulatory banking questions from an embedded 12-document knowledge base.
2. **Loan Underwriting & Status Lookup:** Looks up applications in a generated loan dataset, and uses application age and fraud review flags to compute an **escalation score** that recommends senior underwriter review. It is only a recommendation: no person is notified and nothing waits for approval.

### Key Architectural Highlights:
- **Dual-Strategy Vector Indexing:** Fixed-Size-with-Overlap vs. Sentence-Based chunking embedded via `SentenceTransformers` (`all-MiniLM-L6-v2`) in dual ChromaDB collections with empirical fallback calibration.
- **LangGraph State Graph:** 6-node state machine with conditional edge routing to RAG, Loan Underwriting, Greeting, and Guardrail nodes.
- **Dual Guardrails:** Masking of PAN, Aadhaar, card, phone, email and bank account numbers, and blocking of common prompt injection phrases on input; a policy match check on output. Masking does not cover names, postal addresses or account numbers under 9 digits.
- **Saved Conversations:** Each turn is saved, with personal numbers masked, to one JSON file per session. Saved turns are a record only: they are not used when answering, so each question is answered on its own.
- **Separate Resilience Demos (not used by the server):** SQLite checkpointing with pause and resume, exponential backoff retries with jitter, and per-node & global graph timeouts. See section 7.
- **Interoperability:** Model Context Protocol (FastMCP) server and standalone client.
- **FastAPI Deployment & Observability:** REST backend, interactive web UI, and JSON-Lines request logging with personal numbers and API keys masked.

---

## 2. Dataset Design & Reproducibility (Part 1, Task 1)

The loan application dataset is generated deterministically in code via `dataset.py` with zero reliance on external downloads.

### Generator Choices & Parameters:
- **Random Seed:** `42`
- **Dataset Size:** 50 records (satisfies $\ge 40$ requirement).
- **Category Counts (all $\ge 3$):** `Personal Loan` (10), `Home Loan` (7), `Auto Loan` (12), `Education Loan` (8), `Business Loan` (13).
- **Status Counts (all $\ge 1$):** `Submitted` (13), `Under Review` (12), `Approved` (9), `Rejected` (10), `Disbursed` (6).
- **Loan Amount Reasoning:** Realistic Indian lending brackets: Personal Loan (₹50k–₹1.5M unsecured personal credit), Home Loan (₹1.5M–₹15M residential mortgages), Auto Loan (₹300k–₹3M vehicle financing), Education Loan (₹200k–₹5M tuition), and Business Loan (₹500k–₹10M MSME working capital).
- **Recency Signal:** `days_since_created` uniformly distributed in $[0, 30]$ days.
- **Fraud Review Flagging:** Calibrated rate of **14.00%** (7/50 records flagged), strictly within the required **[10%, 30%]** band.

To reproduce the dataset report:
```bash
python3 dataset.py
```

---

## 3. Knowledge Base & RAG Core (Part 1, Tasks 2–5)

### Knowledge Base Overview
The knowledge base (`knowledge_base.py`) comprises **12 comprehensive documents** covering:
1. Loan eligibility criteria by loan type (`KB-DOC-001`)
2. EMI calculation rules & bounce fees (`KB-DOC-002`)
3. Credit card fee structure & annual waiver (`KB-DOC-003`)
4. KYC document requirements (`KB-DOC-004`)
5. Fraud & transaction dispute resolution (`KB-DOC-005`)
6. Account & line-of-credit closure process (`KB-DOC-006`)
7. Interest rate slabs across credit offerings (`KB-DOC-007`)
8. Prepayment penalty & foreclosure rules (`KB-DOC-008`)
9. Minimum average balance (MAB) requirements (`KB-DOC-009`)
10. Credit score impact factors & bureau reporting (`KB-DOC-010`)
11. Joint account mandates & rules (`KB-DOC-011`)
12. NRI (NRE/NRO) account eligibility (`KB-DOC-012`)

### Dual Chunking & Vector Collections
Documents are chunked under two independent strategies and indexed into separate ChromaDB collections:
1. `cred_fixed_collection`: Fixed-size windows of 220 characters with 40-character overlap.
2. `cred_sentence_collection`: Linguistic sentence-boundary tokenization.

### Empirical Fallback Threshold Calibration
Retrieval cosine similarity was measured for in-scope policy queries vs. out-of-scope/unrelated queries:
- **In-Scope Similarity Range:** `0.4922` to `0.6706` (Mean: `0.6162`)
- **Out-of-Scope Similarity Range:** `0.0762` to `0.1271` (Mean: `0.1028`)
- **Separation Margin:** `0.3651`
- **Calibrated Optimal Threshold:** **`0.31`**

When query similarity falls below `0.31` in deterministic mode, the agent triggers the fallback:
> *"I apologize, but the requested information is not covered in Cred's official lending and banking policy guidelines. Please feel free to ask about our loan eligibility criteria, EMI calculation rules, or application status!"*

### Chunking Strategy Comparison & Recommendation
Precision@3 and Recall@3 were evaluated at parent document level (with deduplication) across 5 benchmark queries:

| Strategy | Mean Precision@3 | Mean Recall@3 |
| :--- | :---: | :---: |
| **Fixed-Size with Overlap** | 0.6000 (60.0%) | 1.0000 (100.0%) |
| **Sentence-Based Chunking (Recommended)** | **0.8000 (80.0%)** | **1.0000 (100.0%)** |

**Deployment Recommendation:**
> We recommend deploying the **Sentence-Based Chunking** strategy. In empirical evaluation, Sentence-Based Chunking achieved an average Recall@3 of 1.0000 (100.0%) and Precision@3 of 0.8000, compared with 0.6000 for Fixed-Size Overlap Chunking. With only 5 questions, treat this as an indication, not proof. Sentence chunking preserves atomic policy clauses, avoids splitting mid-clause financial rules, and delivers cohesive semantic units for grounded banking policy retrieval.

---

## 4. LangGraph Agent, Tools, Memory & Guardrails (Part 2)

### Tool: Loan Application Status & Escalation Scoring (`tools.py`)
`check_loan_application_status(record_id: str) -> dict` computes a multi-factor continuous escalation score in `[0.0, 1.0]`:

$$\text{escalation\_score} = (\text{flagged\_for\_fraud\_review} \times 0.50) + \left(\frac{\min(\text{days\_since\_created}, 30)}{30} \times 0.50\right)$$

**Escalation Threshold Justification ($0.65$):**
In our dataset, `days_since_created` is uniformly distributed in $[0, 30]$ (mean: 15.0 days). For non-fraud records, the score maxes out at $0.50$ regardless of delay, ensuring operational processing delays do not trigger fraud escalation. For fraud-flagged applications, baseline is $0.50$; if the application has remained unresolved for $> 9$ days ($\frac{9}{30} \times 0.50 = 0.15$), the score reaches $\ge 0.65$, and the reply recommends senior underwriter review. The project has no human-in-the-loop step: the reply is sent straight away, and no one is notified.

### LangGraph 6-Node State Machine (`graph.py`)
```mermaid
flowchart TD
    Start([User Query]) --> N1[Node 1: input_guardrail_node<br/>PII Masking & Injection Check]
    N1 --> N2{Node 2: intent_router_node<br/>Intent Classification}
    N2 -->|Intent: POLICY_RAG| N3[Node 3: rag_agent_node<br/>Vector Retrieval & Grounded Generation]
    N2 -->|Intent: LOAN_STATUS| N4[Node 4: loan_agent_node<br/>Application Lookup & Escalation Score]
    N2 -->|Intent: GREETING| N6[Node 5: greeting_node<br/>Friendly Intro & Capabilities]
    N2 -->|Intent: GUARDRAIL_BLOCKED| N5[Node 6: output_guardrail_node<br/>Policy Match Check & Structured Formatting]
    N3 --> N5
    N4 --> N5
    N6 --> N5
    N5 --> End([Structured AgentResponse])
```

### Saved Conversations (`memory.py`)
The output node saves each turn to `data/conversations/<session_id>.json` and returns the turn count. Earlier turns are not passed to the router, the policy search or the AI model, so a follow-up such as "what about for home loans?" is treated as a new question.

### Polite Persona & Topic Guidance
The agent is configured with a polite, professional, and empathetic tone:
- Greets users warmly and provides clear tabular breakdowns and bullet points.
- Concludes interactions with assistance offers.
- Explicitly guides users on what topics they can query (loan eligibility, EMI rules, card fee waivers, fraud resolution, etc.).

---

## 5. Automated Tests

```bash
python3 -m pytest
```

Tests use a temporary data folder and never call an online AI service.

| Test File | What it checks |
| :--- | :--- |
| `test_functional_e2e.py` | Whole conversations: greetings, all 12 policy topics, loan status, masking, injection blocking, multiple turns |
| `test_graph.py` | Routing between policy, loan, greeting and blocked messages |
| `test_answers.py` | Answers come from the policy that was found, and their numbers match it |
| `test_evaluation.py` | The evaluation below can fail, and the dashboard shows its latest results |
| `test_privacy.py`, `test_guardrails.py` | Personal numbers are masked in replies, chat files and the demo's checkpoints |
| `test_secrets.py`, `test_offline_mode.py` | AI keys are not logged, mock mode stays offline, keys go only to their own service |
| `test_sessions.py`, `test_storage.py` | Conversations stay separate, unsafe session IDs are refused, tests leave real data alone |
| `test_login.py` | Who can call what, and that a server without tokens stays closed |
| `test_cross_site.py`, `test_add_document.py` | Other websites cannot call the API, unsafe policy fields are refused |
| `test_api.py`, `test_dashboard.py` | API endpoints, request log, health check, dashboard content |
| `test_dataset.py`, `test_rag.py`, `test_tools.py`, `test_resilience.py` | Dataset, policy search, escalation score, MCP, and the checkpoint, retry and timeout demos |

---

## 6. RAG Triad Evaluation (`evaluate_rag_triad.py`)

Asks 19 questions and checks what the agent really answers in offline mock mode:

| Check | Result |
| :--- | :---: |
| **Context relevance:** the right policy is the best match | 16 of 16 |
| **Groundedness:** every number in the answer is in the policies it cites | 16 of 16 |
| **Answer relevance:** the answer contains the expected facts | 16 of 16 |
| Trap questions declined | 3 of 3 |

**Limits:** this is a small set of questions written for this project, scored by simple automatic checks. Four of them (Q16-Q19) were added while fixing wrong answers, so a full score is expected. It is not a general accuracy figure, and answers from online AI services are not tested.

After changing answers or policies, refresh the dashboard's copy of the results:
```bash
python3 evaluate_rag_triad.py --update-dashboard
```

---

## 7. Resilience Demos & MCP Interoperability (Part 4)

### FastMCP Tool Exposure (`mcp_server.py` & `mcp_client.py`)
- `mcp_server.py` exposes `check_loan_application_status` via FastMCP.
- `mcp_client.py` connects to the MCP server, discovers tools, and invokes tool calls for multiple loan applications, printing standardized MCP responses.

### Resilience Demos: Not Used by the Server
The two demos below run only from `run_all_demos.py`, the tests, or their own files. `server.py` and `graph.py` do not use them: a request interrupted partway is lost and must be sent again. The project's only time limit on a live request is 20 seconds per call to OpenAI or Gemini; Groq calls use the Groq library's own defaults.

### Demo: SQLite State Checkpointing (`resilience_checkpoint.py`)
- Builds its own small 4-node graph, separate from the server's graph.
- Configured with `SqliteSaver` (`data/checkpoints.sqlite`).
- Execution pauses before Node 3 (RAG agent). Checkpoint inspection verifies saved state and pending node. The demo then resumes itself; the pause is not a human approval step.
- Resuming the same thread ID executes remaining nodes without re-executing completed nodes (verified via node execution counters).

### Demo: Timeouts & Exponential Backoff Retries (`resilience_retries.py`)
- **Exponential Backoff:** Configured with `max_attempts=4`, `initial_interval=0.05s`, `backoff_factor=2.0`, `max_interval=0.50s`, and random `jitter`. Recovers cleanly on Attempt 3 after simulated transient network resets.
- **Per-Node Timeout:** Enforces a 0.20s per-node deadline, cleanly raising `TimeoutError` without hanging.
- **Global Graph Timeout:** Enforces a 0.35s global deadline, cleanly aborting multi-node workflows exceeding the total budget.

---

## 8. Installation & Quick Start

### 1. Setup Environment
```bash
# Clone repository and enter directory
cd cred-domain-support-agent

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Automated & Functional Tests
```bash
python3 -m pytest
```

### 3. Run Master Demonstration Suite (All 16 Tasks)
```bash
python3 run_all_demos.py
```

### 4. Set the Login Tokens
The server refuses questions, loan lookups and new policies until these are set. Use two different values of at least 16 characters:
```bash
export CRED_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export CRED_ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
echo "$CRED_API_TOKEN"   # paste this into the dashboard's "Log in" box
```

| Token | Allows |
| :--- | :--- |
| `CRED_API_TOKEN` | Asking questions and looking up loans |
| `CRED_ADMIN_TOKEN` | The same, plus adding policies (`/add-document`) |

API callers send the token as a header: `Authorization: Bearer <token>`.

> **This is a demo-level login, not individual user accounts.** Everyone shares the same tokens, so the server cannot tell people apart, and anyone logged in can look up any loan. The sample loans are also built into the dashboard page itself, so the login does not hide them. The separate MCP server (`mcp_server.py`) has no login and must only run on your own computer. Do not use this project with real customer data; that needs individual accounts and a check that each person may see each loan.

### 5. Start Web Application & Open in Chrome
```bash
python3 server.py
# Open browser at http://127.0.0.1:8000
```
