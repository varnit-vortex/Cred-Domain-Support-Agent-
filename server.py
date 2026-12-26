# ==============================================================================
# File: server.py
# What this file does in plain English:
# This file is our web server built with FastAPI!
# When you open the application in Google Chrome or send an API request from
# an external system, this file receives the HTTP requests.
# It serves our modern FinTech dashboard HTML, exposes API endpoints (/ask, /loan-status, /health),
# and automatically writes request logs to disk, with personal numbers and AI keys masked.
# ==============================================================================

import logging
import os
import time
import uuid
import json
from datetime import datetime
from typing import Dict, Any
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, Response, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from schemas import (
    AskRequest,
    LoanStatusRequest,
    AddDocumentRequest,
    AgentResponse,
    LoanApplicationStatusResponse
)
from auth import read_token, require_admin, require_user
from graph import run_agent, get_rag_core
from tools import check_loan_application_status
from guardrails import mask_fixed_format_pii
from chunking import chunk_fixed_size, chunk_sentence_based
from paths import DATA_DIR

logger = logging.getLogger("cred.server")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
INDEX_HTML = os.path.join(STATIC_DIR, "index.html")
LOG_DIR = os.path.join(DATA_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "api_traces.jsonl")


# Function: append_structured_log
# What it does:
# Appends a single JSON log line to our audit log file (api_traces.jsonl).
#
# Parameters:
# - log_entry: A dictionary containing trace ID, timestamp, endpoint, latency, etc.
def append_structured_log(log_entry: Dict[str, Any]) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


# Function: describe_body_for_log
# What it does:
# Turns a request body into text that is safe to write to the log: secret fields are
# replaced, and personal numbers are masked. The body is parsed first, so a number
# hidden with JSON escapes (like \u0041) is still caught. A body that is not a JSON
# object is not logged at all, because we cannot tell what is inside it.
SECRET_FIELDS = {"api_key"}


def describe_body_for_log(body: bytes) -> str:
    try:
        fields = json.loads(body)
    except ValueError:
        fields = None
    if not isinstance(fields, dict):
        return f"[body not logged: {len(body)} bytes, not a JSON object]"

    safe = {k: "[SECRET_REDACTED]" if k.lower() in SECRET_FIELDS and v else v for k, v in fields.items()}
    return mask_fixed_format_pii(json.dumps(safe, ensure_ascii=False))[0]


@asynccontextmanager
# Function: lifespan
# Manages server startup and shutdown.
# When the server boots up, it warms up our ChromaDB vector database so the first
# user question doesn't experience any cold-start delay.
async def lifespan(app: FastAPI):
    # Startup: ensure RAG core initialized
    os.makedirs(LOG_DIR, exist_ok=True)
    get_rag_core()
    yield
    # Shutdown


app = FastAPI(
    title="Cred Domain Support Agent API",
    description="Capstone demo: lending operations & policy support agent with LangGraph orchestration",
    version="1.0.0",
    lifespan=lifespan
)

# No cross-origin access is allowed. The dashboard is served by this same server, so it
# does not need it, and other websites must not be able to call this API from a visitor's browser.


@app.middleware("http")
# Function: structured_logging_middleware
# Middleware that wraps every incoming HTTP request.
# Measures execution time in milliseconds, automatically masks any PII in the request body,
# logs the event in JSONL format, and adds an x-trace-id header to the response.
async def structured_logging_middleware(request: Request, call_next):
    trace_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    # Read body for POST endpoints to mask PII before logging
    masked_body_log = ""
    if request.method in ["POST", "PUT", "PATCH"]:
        body_bytes = await request.body()
        if body_bytes:
            masked_body_log = describe_body_for_log(body_bytes)

        # Restore body for endpoint handler
        async def receive():
            return {"type": "http.request", "body": body_bytes}
        request._receive = receive

    response: Response = await call_next(request)
    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # Build masked structured JSON-Lines log entry
    log_entry = {
        "trace_id": trace_id,
        "timestamp": datetime.now().isoformat(),
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "duration_ms": duration_ms,
        "client_ip": request.client.host if request.client else "unknown",
        "sanitized_payload": masked_body_log if masked_body_log else None
    }
    
    # Write to disk
    append_structured_log(log_entry)

    # Attach trace ID header
    response.headers["X-Trace-ID"] = trace_id
    response.headers["X-Response-Time-MS"] = str(duration_ms)

    return response


# Mount static assets
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=FileResponse)
def serve_home():
    if os.path.exists(INDEX_HTML):
        return FileResponse(INDEX_HTML)
    return {"message": "Cred Domain Support Agent API. Visit /docs for OpenAPI specifications."}


@app.get("/health")
def health_check(response: Response) -> Dict[str, Any]:
    # "healthy" means the policy search index can be read and is not empty
    try:
        policy_chunks = get_rag_core().sentence_collection.count()
    except Exception:
        logger.exception("Health check could not read the policy index")
        policy_chunks = 0
    if not policy_chunks:
        response.status_code = 503

    return {
        "status": "healthy" if policy_chunks else "unhealthy",
        "timestamp": datetime.now().isoformat(),
        "track": "Banking & FinTech (Cred)",
        "policy_chunks": policy_chunks,
        "default_provider": AskRequest.model_fields["provider"].default,
        "version": app.version
    }


@app.post("/ask", response_model=AgentResponse, dependencies=[Depends(require_user)])
def ask_agent(req: AskRequest) -> AgentResponse:
    try:
        response_dict = run_agent(
            query=req.query,
            session_id=req.session_id or uuid.uuid4().hex,
            provider=req.provider or "mock",
            api_key=req.api_key
        )
        return AgentResponse(**response_dict)
    except Exception:
        # Details go to the server's console only; they can reveal folder paths and settings
        logger.exception("Could not answer /ask request")
        raise HTTPException(status_code=500, detail="Something went wrong while answering. Please try again.")


@app.post("/loan-status", response_model=LoanApplicationStatusResponse, dependencies=[Depends(require_user)])
def get_loan_status(req: LoanStatusRequest) -> LoanApplicationStatusResponse:
    result = check_loan_application_status(req.record_id)
    if not result.get("found"):
        raise HTTPException(status_code=404, detail=result.get("error", "Application not found."))

    return LoanApplicationStatusResponse(
        record_id=result["record_id"],
        category=result["category"],
        status=result["status"],
        loan_amount_inr=result["loan_amount_inr"],
        days_since_created=result["days_since_created"],
        flagged_for_fraud_review=result["flagged_for_fraud_review"],
        escalation_score=result["escalation_score"],
        escalation_recommended=result["escalation_recommended"],
        escalation_reason=result["escalation_reason"]
    )


@app.post("/add-document", dependencies=[Depends(require_admin)])
def add_knowledge_document(req: AddDocumentRequest) -> Dict[str, Any]:
    rag = get_rag_core()
    meta = {
        "doc_id": req.doc_id,
        "title": req.title,
        "topic": req.topic
    }

    # Generate chunks
    fixed_chunks = chunk_fixed_size(req.content, doc_meta=meta)
    sentence_chunks = chunk_sentence_based(req.content, doc_meta=meta)

    # Embed and index into both collections
    if fixed_chunks:
        texts = [c["text"] for c in fixed_chunks]
        embeddings = rag.model.encode(texts, convert_to_numpy=True).tolist()
        rag.fixed_collection.upsert(
            documents=texts,
            embeddings=embeddings,
            metadatas=[{
                "doc_id": c["doc_id"],
                "title": c["title"],
                "topic": c["topic"],
                "strategy": c["strategy"],
                "chunk_index": c["chunk_index"]
            } for c in fixed_chunks],
            ids=[c["chunk_id"] for c in fixed_chunks]
        )

    if sentence_chunks:
        texts = [c["text"] for c in sentence_chunks]
        embeddings = rag.model.encode(texts, convert_to_numpy=True).tolist()
        rag.sentence_collection.upsert(
            documents=texts,
            embeddings=embeddings,
            metadatas=[{
                "doc_id": c["doc_id"],
                "title": c["title"],
                "topic": c["topic"],
                "strategy": c["strategy"],
                "chunk_index": c["chunk_index"]
            } for c in sentence_chunks],
            ids=[c["chunk_id"] for c in sentence_chunks]
        )

    return {
        "status": "success",
        "doc_id": req.doc_id,
        "fixed_chunks_added": len(fixed_chunks),
        "sentence_chunks_added": len(sentence_chunks),
        "message": f"Document '{req.title}' ({req.doc_id}) successfully indexed into dual ChromaDB collections."
    }


if __name__ == "__main__":
    import uvicorn
    for setting in ("CRED_API_TOKEN", "CRED_ADMIN_TOKEN"):
        if read_token(setting) is None:
            print(f"WARNING: {setting} is missing or under 16 characters, so requests that need it will be refused. See README section 8.")
    print("Starting Cred Domain Support Agent FastAPI server on port 8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
