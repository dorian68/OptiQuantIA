from __future__ import annotations

import asyncio
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backtest import run_from_config
from utils.strategy_prompt import StrategyPromptSession

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None

try:
    from parlant.client import AsyncParlantClient
    from parlant.client.errors.gateway_timeout_error import GatewayTimeoutError
except Exception as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "parlant-client is required for the API. Install: parlant-client"
    ) from exc


BASE_DIR = Path(__file__).resolve().parents[1]
PLAYGROUND_DIR = BASE_DIR / "playground"
OUTPUT_ROOT = BASE_DIR / "reports" / "playground"


class SessionCreateResponse(BaseModel):
    session_id: str
    agent_id: str


class ChatMessageIn(BaseModel):
    message: str = Field(..., min_length=1)


class ChatMessageOut(BaseModel):
    reply: str
    strategy: Dict[str, Any]
    missing: list[str]
    errors: list[str]
    finalize: bool


class StrategyOut(BaseModel):
    strategy: Dict[str, Any]


class BacktestOut(BaseModel):
    performance: Dict[str, Any]
    objectives: Dict[str, Any]
    thresholds: Dict[str, Any]
    equity_curve: list[Dict[str, Any]]
    trades_count: int
    monte_carlo: Dict[str, Any]


@dataclass
class SessionState:
    strategy_session: StrategyPromptSession
    event_offset: int = 0
    last_strategy: Dict[str, Any] = field(default_factory=dict)
    last_backtest: Optional[Dict[str, Any]] = None


app = FastAPI(title="Backtester Playground API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=PLAYGROUND_DIR), name="static")

_sessions: Dict[str, SessionState] = {}
_sessions_lock = asyncio.Lock()


def _parlant_base_url() -> str:
    return os.getenv("PARLANT_BASE_URL", "http://localhost:8800").rstrip("/")


def _agent_id_from_env() -> Optional[str]:
    return os.getenv("PARLANT_AGENT_ID")


def _event_attr(event: Any, name: str) -> Any:
    if hasattr(event, name):
        return getattr(event, name)
    if isinstance(event, dict):
        return event.get(name)
    return None


def _event_message(event: Any) -> Optional[str]:
    data = _event_attr(event, "data") or {}
    if isinstance(data, dict):
        return data.get("message") or data.get("content") or data.get("text")
    return None


async def _poll_agent_reply(
    client: AsyncParlantClient,
    session_id: str,
    offset: int,
    timeout_s: int = 20,
) -> tuple[str, int]:
    deadline = time.time() + timeout_s
    last_reply: Optional[str] = None

    while time.time() < deadline:
        try:
            events = await client.sessions.list_events(
                session_id=session_id,
                min_offset=offset,
                wait_for_data=0,
            )
        except GatewayTimeoutError:
            events = []
        if events:
            offset += len(events)
            for event in events:
                kind = _event_attr(event, "kind")
                source = _event_attr(event, "source")
                if kind == "message" and source == "ai_agent":
                    msg = _event_message(event)
                    if msg:
                        last_reply = msg
            if last_reply:
                return last_reply, offset

        await asyncio.sleep(0.2)

    return last_reply or "", offset


async def _run_backtest(strategy: Dict[str, Any], session_id: str) -> Dict[str, Any]:
    output_dir = OUTPUT_ROOT / session_id
    output_dir.mkdir(parents=True, exist_ok=True)

    report = await asyncio.to_thread(run_from_config, strategy, output_dir, None, False)
    return {
        "performance": report.get("performance", {}),
        "objectives": report.get("objectives", {}),
        "thresholds": report.get("backtestThresholds", {}),
        "equity_curve": report.get("equityCurve", []),
        "trades_count": len(report.get("trades", []) or []),
        "monte_carlo": report.get("monteCarlo", {}),
    }


@app.on_event("startup")
async def _startup() -> None:
    if load_dotenv:
        load_dotenv(BASE_DIR / ".env")
    app.state.parlant = AsyncParlantClient(base_url=_parlant_base_url())
    app.state.agent_id = _agent_id_from_env()


@app.on_event("shutdown")
async def _shutdown() -> None:
    client = getattr(app.state, "parlant", None)
    if client:
        await client.close()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_path = PLAYGROUND_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "parlant_base_url": _parlant_base_url(),
        "agent_id_configured": bool(_agent_id_from_env()),
    }


@app.post("/api/sessions", response_model=SessionCreateResponse)
async def create_session() -> SessionCreateResponse:
    agent_id = _agent_id_from_env()
    if not agent_id:
        raise HTTPException(status_code=500, detail="PARLANT_AGENT_ID is not configured.")

    client: AsyncParlantClient = app.state.parlant
    customer_id = f"playground-{uuid.uuid4().hex[:8]}"

    try:
        session = await client.sessions.create(
            agent_id=agent_id,
            customer_id=customer_id,
            title="Backtester Playground",
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Parlant session create failed: {exc}") from exc

    try:
        initial_events = await client.sessions.list_events(
            session_id=str(session.id),
            min_offset=0,
            wait_for_data=0,
        )
    except Exception:
        initial_events = []
    state = SessionState(
        strategy_session=StrategyPromptSession(),
        event_offset=len(initial_events or []),
    )
    async with _sessions_lock:
        _sessions[str(session.id)] = state

    return SessionCreateResponse(session_id=str(session.id), agent_id=agent_id)


@app.post("/api/sessions/{session_id}/message", response_model=ChatMessageOut)
async def send_message(session_id: str, payload: ChatMessageIn) -> ChatMessageOut:
    client: AsyncParlantClient = app.state.parlant

    async with _sessions_lock:
        state = _sessions.get(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown session.")

    try:
        await client.sessions.create_event(
            session_id=session_id,
            kind="message",
            source="customer",
            message=payload.message,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Parlant send failed: {exc}") from exc

    reply, new_offset = await _poll_agent_reply(
        client,
        session_id=session_id,
        offset=state.event_offset,
    )
    state.event_offset = new_offset

    result = state.strategy_session.step(
        user_text=payload.message,
        assistant_reply=reply or None,
        append_reply=True,
    )
    state.last_strategy = state.strategy_session.strategy()

    return ChatMessageOut(
        reply=reply or result.reply,
        strategy=state.last_strategy,
        missing=result.missing,
        errors=result.errors,
        finalize=result.finalize,
    )


@app.get("/api/sessions/{session_id}", response_model=StrategyOut)
async def get_strategy(session_id: str) -> StrategyOut:
    async with _sessions_lock:
        state = _sessions.get(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown session.")
    return StrategyOut(strategy=state.strategy_session.strategy())


@app.post("/api/sessions/{session_id}/generate", response_model=StrategyOut)
async def generate_strategy(session_id: str) -> StrategyOut:
    async with _sessions_lock:
        state = _sessions.get(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown session.")
    return StrategyOut(strategy=state.strategy_session.strategy())


@app.post("/api/sessions/{session_id}/backtest", response_model=BacktestOut)
async def run_backtest(session_id: str) -> BacktestOut:
    async with _sessions_lock:
        state = _sessions.get(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown session.")

    errors = state.strategy_session.validate()
    if errors:
        raise HTTPException(status_code=400, detail="Invalid strategy: " + " | ".join(errors))

    try:
        result = await _run_backtest(state.strategy_session.strategy(), session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Backtest failed: {exc}") from exc

    state.last_backtest = result
    return BacktestOut(**result)
