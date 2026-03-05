from __future__ import annotations

import copy
import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict

from utils.config import validate_config
from utils.strategy_schema import normalize_strategy

logger = logging.getLogger(__name__)


try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, StateGraph
except Exception as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "LangGraph dependencies are required. Install: langgraph, langchain, langchain-openai"
    ) from exc


_ALLOWED_INDICATORS = [
    "MA/EMA",
    "MA",
    "EMA",
    "RSI",
    "MACD",
    "Bollinger Bands",
    "ATR",
    "Stochastic",
    "ADX",
    "VWAP",
    "OBV",
]

_ALLOWED_OPERATORS = ["crosses above", "crosses below", ">", "<", "=="]
_GENERIC_REPLIES = {
    "tell me more about your strategy.",
    "tell me more about your strategy",
    "tell me more.",
    "can you elaborate?",
    "please elaborate.",
    "can you provide more details?",
}


def _build_missing_question(missing: List[str]) -> str:
    if not missing:
        return ""
    missing_set = set(missing)

    if "backtest.startDate" in missing_set or "backtest.endDate" in missing_set:
        if "backtest.startDate" in missing_set and "backtest.endDate" in missing_set:
            return "What backtest date range should I use? (YYYY-MM-DD to YYYY-MM-DD)"
        if "backtest.startDate" in missing_set:
            return "What backtest start date should I use? (YYYY-MM-DD)"
        return "What backtest end date should I use? (YYYY-MM-DD)"

    if "rules.entryConditions" in missing_set and "rules.exitConditions" in missing_set:
        return (
            "What are your entry and exit rules? Example: EMA(50) crosses above MA(20) "
            "for entry; EMA(50) crosses below MA(20) for exit."
        )
    if "rules.entryConditions" in missing_set:
        return (
            "What are the entry rules? Example: EMA(50) crosses above MA(20) and RSI(14) > 55."
        )
    if "rules.exitConditions" in missing_set:
        return (
            "What are the exit rules? Example: EMA(50) crosses below MA(20) or RSI(14) < 45."
        )

    question_map = {
        "market.assets": "Which assets should I trade? Example: BTC/USDT or AAPL.",
        "market.timeframe": "What timeframe should we use? Example: 1h, 4h, 1d.",
        "market.assetClass": "Which asset class should we use? Example: crypto or equity.",
        "risk.maxRiskPerTrade": "What max risk per trade should we use (percent)?",
        "objectives.maxDrawdown": "What's the maximum drawdown target (percent)?",
        "objectives.riskTolerance": "How would you describe risk tolerance (low/medium/high)?",
    }
    for key in missing:
        question = question_map.get(key)
        if question:
            return question

    return f"Which details should we add for {missing[0]}?"


class ConversationState(TypedDict, total=False):
    history: List[Dict[str, str]]
    strategy: Dict[str, Any]
    explicit: Dict[str, Any]
    missing: List[str]
    errors: List[str]
    attempts: int
    last_reply: str


@dataclass
class StrategyChatResult:
    reply: str
    strategy: Dict[str, Any]
    missing: List[str]
    finalize: bool
    errors: List[str]


_SYSTEM_PROMPT = """
You are a strategy interview agent for a trading backtester.
Use the conversation history and current strategy to update a draft strategy.

Return ONLY valid JSON with keys:
- draft: a PARTIAL strategy object with ONLY fields that the user explicitly provided or changed.
- missing: list of dot-paths still needed to build a backtestable strategy.
- question: ONE short question to ask next (empty if nothing missing).
- finalize: true if enough info to finalize a strategy.
- reply: a short assistant message to the user (may include the question).
- assumptions: short list of assumptions you made.

Rules:
- Do NOT fill fields the user did not mention (omit them from draft).
- If the user is vague, infer intent into objectives/risk, but still ask for concrete assets/timeframe/rules.
- If user says "aggressive" or "risky", map to riskTolerance="high" and increase maxRiskPerTrade.
- If user says "conservative" or "safe", map to riskTolerance="low" and reduce maxRiskPerTrade.
- Use only these indicator names: {indicators}
- Use only these operators: {operators}
- Rules must include indicator, operator, value, logic.
- Dates must be YYYY-MM-DD when provided.
- Reply in the user's language. Keep replies concise and pedagogic when asking for missing details.
""".strip().format(indicators=", ".join(_ALLOWED_INDICATORS), operators=", ".join(_ALLOWED_OPERATORS))


def _safe_json_loads(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def _merge_updates(base: Dict[str, Any], updates: Dict[str, Any] | None) -> Dict[str, Any]:
    if not updates:
        return copy.deepcopy(base)
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_updates(result[key], value)
        else:
            result[key] = value
    return result


def _infer_missing_fallback(strategy: Dict[str, Any]) -> List[str]:
    missing: List[str] = []
    market = strategy.get("market", {})
    if not market.get("assets"):
        missing.append("market.assets")
    if not market.get("timeframe"):
        missing.append("market.timeframe")

    rules = strategy.get("rules", {})
    if not rules.get("entryConditions"):
        missing.append("rules.entryConditions")
    if not rules.get("exitConditions"):
        missing.append("rules.exitConditions")

    backtest = strategy.get("backtest", {})
    if not backtest.get("startDate"):
        missing.append("backtest.startDate")
    if not backtest.get("endDate"):
        missing.append("backtest.endDate")

    return missing


def _interpret_node(llm: ChatOpenAI, state: ConversationState) -> ConversationState:
    history = state.get("history", [])
    current_strategy = state.get("explicit") or state.get("strategy", {})
    payload = {
        "history": history,
        "current_strategy": current_strategy,
    }
    response = llm.invoke([SystemMessage(_SYSTEM_PROMPT), HumanMessage(json.dumps(payload, indent=2))])
    errors = list(state.get("errors", []))
    try:
        parsed = _safe_json_loads(response.content)
    except Exception as exc:  # pragma: no cover - model output variance
        errors.append(f"Failed to parse agent JSON: {exc}")
        parsed = {}
    parsed["errors"] = errors
    return parsed


def _merge_node(state: ConversationState) -> ConversationState:
    strategy = state.get("strategy") or normalize_strategy({})
    draft = state.get("draft") or {}
    merged = _merge_updates(strategy, draft)
    merged = normalize_strategy(merged)
    explicit = state.get("explicit") or {}
    explicit = _merge_updates(explicit, draft)
    return {"strategy": merged, "explicit": explicit}


def _validate_node(state: ConversationState) -> ConversationState:
    strategy = state.get("strategy") or normalize_strategy({})
    errors = list(state.get("errors", []))
    try:
        validate_config(strategy)
    except Exception as exc:
        errors.append(str(exc))
    return {"errors": errors}


def _route(state: ConversationState) -> str:
    return END


def _create_llm(
    model: str,
    temperature: float,
    api_key: Optional[str],
    base_url: Optional[str],
) -> ChatOpenAI:
    llm_kwargs: Dict[str, Any] = {"model": model, "temperature": temperature}
    if api_key:
        llm_kwargs["api_key"] = api_key
    if base_url:
        llm_kwargs["base_url"] = base_url

    supported = set(inspect.signature(ChatOpenAI).parameters)
    llm_kwargs = {key: value for key, value in llm_kwargs.items() if key in supported}
    return ChatOpenAI(**llm_kwargs)


def build_chat_graph(llm: ChatOpenAI):
    graph = StateGraph(ConversationState)
    graph.add_node("interpret", lambda state: _interpret_node(llm, state))
    graph.add_node("merge", _merge_node)
    graph.add_node("validate", _validate_node)

    graph.set_entry_point("interpret")
    graph.add_edge("interpret", "merge")
    graph.add_edge("merge", "validate")
    graph.add_conditional_edges("validate", _route, {END: END})

    return graph.compile()


def chat_step(
    user_text: str,
    state: ConversationState | None = None,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    assistant_reply_override: Optional[str] = None,
    append_reply: bool = True,
) -> tuple[StrategyChatResult, ConversationState]:
    state = state or {}
    history = list(state.get("history", []))
    history.append({"role": "user", "content": user_text})

    if not state.get("strategy"):
        state["strategy"] = normalize_strategy({})
    if not state.get("explicit"):
        state["explicit"] = {}

    llm = _create_llm(model=model, temperature=temperature, api_key=api_key, base_url=base_url)
    graph = build_chat_graph(llm)
    result_state = graph.invoke(
        {
            "history": history,
            "strategy": state.get("strategy"),
            "errors": state.get("errors", []),
        }
    )

    strategy = result_state.get("strategy") or normalize_strategy({})
    explicit = result_state.get("explicit") or {}
    missing = result_state.get("missing") or _infer_missing_fallback(explicit)
    errors = result_state.get("errors", [])
    finalize = bool(result_state.get("finalize")) and not errors and not missing

    reply = str(result_state.get("reply") or "").strip()
    question = str(result_state.get("question") or "").strip()
    if not question and missing:
        question = _build_missing_question(missing)

    if not reply or reply.strip().lower() in _GENERIC_REPLIES:
        if question:
            reply = question
        else:
            reply = (
                "I have a draft strategy ready. Say 'generate' to finalize."
                if finalize
                else "Tell me more about your strategy."
            )

    assistant_message = assistant_reply_override or reply
    if append_reply:
        history.append({"role": "assistant", "content": assistant_message})

    new_state: ConversationState = {
        "history": history,
        "strategy": strategy,
        "explicit": explicit,
        "missing": missing,
        "errors": errors,
        "last_reply": assistant_message if append_reply else reply,
        "attempts": int(state.get("attempts", 0)) + 1,
    }

    return StrategyChatResult(reply=reply, strategy=strategy, missing=missing, finalize=finalize, errors=errors), new_state
