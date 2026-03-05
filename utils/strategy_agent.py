from __future__ import annotations

import json
import logging
from dataclasses import dataclass
import inspect
from typing import Any, Dict, List, Optional, TypedDict

from utils.config import validate_config
from utils.strategy_schema import DEFAULT_STRATEGY, normalize_strategy

logger = logging.getLogger(__name__)


try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, StateGraph
except Exception as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "LangGraph dependencies are required. Install: langgraph, langchain, langchain-openai"
    ) from exc


class StrategyState(TypedDict, total=False):
    user_text: str
    plan: Dict[str, Any]
    draft: Dict[str, Any]
    strategy: Dict[str, Any]
    errors: List[str]
    attempts: int


@dataclass
class StrategyBuildResult:
    strategy: Dict[str, Any]
    plan: Optional[Dict[str, Any]]
    errors: List[str]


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


_PLAN_PROMPT = """
You are a trading strategy analyst. Extract the user's intent into a compact JSON plan.

Return ONLY valid JSON with the keys:
- market: {assetClass, assets, timeframe, frequency}
- indicators: list of {name, params, enabled}
- rules: {entryConditions, exitConditions, shortEntryConditions, shortExitConditions, allowShortSelling, allowHedging}
- risk: {positionSizing, maxRiskPerTrade, stopLossType, stopLossValue, takeProfitRatio, maxOpenPositions, maxLeverage, maxCorrelation}
- backtest: {startDate, endDate, initialCapital, commissionPct, slippagePct, spreadBps, regimes}
- objectives: {strategyType, targetReturn, maxDrawdown, minSharpe, riskTolerance}
- notes: {missing, assumptions}

Constraints:
- Use only these indicator names: {indicators}
- Use only these operators: {operators}
- Use MA(20), EMA(50), RSI(14), ATR(14), ADX(14), BBU(20), BBL(20), BBM(20) in rules.
- If any field is missing from the user's text, set it to null and add a short note in notes.missing.
- Ensure lists are JSON arrays, booleans are true/false, numbers are numbers.
""".strip().format(indicators=", ".join(_ALLOWED_INDICATORS), operators=", ".join(_ALLOWED_OPERATORS))


_DRAFT_PROMPT = """
You are a JSON compiler that outputs a complete strategy config for the backtester.

Return ONLY valid JSON and follow this template structure (fill missing fields using the template defaults):
{template}

Rules:
- Keep the same top-level keys as the template.
- Operators must be one of: {operators}
- Indicators must be from: {indicators}
- Every rule condition must include indicator, operator, value, logic.
- Dates must be YYYY-MM-DD.
- Ensure indicators referenced in rules are present in indicators.indicators with suitable params.
""".strip().format(
    template=json.dumps(DEFAULT_STRATEGY, indent=2),
    indicators=", ".join(_ALLOWED_INDICATORS),
    operators=", ".join(_ALLOWED_OPERATORS),
)


_REPAIR_PROMPT = """
You are fixing a strategy JSON config based on validation errors.
Return ONLY valid JSON.

Requirements:
- Keep the same top-level keys as the template.
- Fix ONLY what is required by the errors.
- Preserve the user's intent as much as possible.
""".strip()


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


def _plan_node(llm: ChatOpenAI, state: StrategyState) -> StrategyState:
    response = llm.invoke([SystemMessage(_PLAN_PROMPT), HumanMessage(state["user_text"])])
    errors = list(state.get("errors", []))
    try:
        plan = _safe_json_loads(response.content)
    except Exception as exc:  # pragma: no cover - model output variance
        errors.append(f"Failed to parse plan JSON: {exc}")
        plan = {}
    return {"plan": plan, "errors": errors}


def _draft_node(llm: ChatOpenAI, state: StrategyState) -> StrategyState:
    payload = {
        "user_text": state.get("user_text", ""),
        "plan": state.get("plan", {}),
    }
    response = llm.invoke(
        [SystemMessage(_DRAFT_PROMPT), HumanMessage(json.dumps(payload, indent=2))]
    )
    errors = list(state.get("errors", []))
    try:
        draft = _safe_json_loads(response.content)
    except Exception as exc:  # pragma: no cover - model output variance
        errors.append(f"Failed to parse draft JSON: {exc}")
        draft = {}
    return {"draft": draft, "errors": errors}


def _validate_node(state: StrategyState) -> StrategyState:
    strategy = normalize_strategy(state.get("draft", {}))
    errors: List[str] = list(state.get("errors", []))

    try:
        validate_config(strategy)
    except Exception as exc:
        errors.append(str(exc))

    if not errors:
        return {"strategy": strategy, "errors": [], "attempts": state.get("attempts", 0)}

    return {
        "strategy": strategy,
        "errors": errors,
        "attempts": state.get("attempts", 0) + 1,
    }


def _repair_node(llm: ChatOpenAI, state: StrategyState) -> StrategyState:
    payload = {"errors": state.get("errors", []), "strategy": state.get("strategy", {})}
    response = llm.invoke(
        [SystemMessage(_REPAIR_PROMPT), HumanMessage(json.dumps(payload, indent=2))]
    )
    errors = list(state.get("errors", []))
    try:
        draft = _safe_json_loads(response.content)
        errors = []
    except Exception as exc:  # pragma: no cover - model output variance
        errors.append(f"Failed to parse repaired JSON: {exc}")
        draft = state.get("strategy", {})
    return {"draft": draft, "errors": errors}


def _route(state: StrategyState, max_attempts: int) -> str:
    if state.get("errors") and state.get("attempts", 0) < max_attempts:
        return "repair"
    return END


def build_strategy_from_text(
    text: str,
    model: str = "gpt-4o-mini",
    max_retries: int = 2,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> StrategyBuildResult:
    llm_kwargs: Dict[str, Any] = {"model": model, "temperature": temperature}
    if api_key:
        llm_kwargs["api_key"] = api_key
    if base_url:
        llm_kwargs["base_url"] = base_url

    supported = set(inspect.signature(ChatOpenAI).parameters)
    llm_kwargs = {key: value for key, value in llm_kwargs.items() if key in supported}
    llm = ChatOpenAI(**llm_kwargs)

    graph = StateGraph(StrategyState)
    graph.add_node("plan", lambda state: _plan_node(llm, state))
    graph.add_node("draft", lambda state: _draft_node(llm, state))
    graph.add_node("validate", _validate_node)
    graph.add_node("repair", lambda state: _repair_node(llm, state))

    graph.set_entry_point("plan")
    graph.add_edge("plan", "draft")
    graph.add_edge("draft", "validate")
    graph.add_conditional_edges(
        "validate",
        lambda state: _route(state, max_retries),
        {"repair": "repair", END: END},
    )
    graph.add_edge("repair", "validate")

    compiled = graph.compile()
    state = compiled.invoke({"user_text": text, "attempts": 0, "errors": []})

    strategy = state.get("strategy") or normalize_strategy({})
    return StrategyBuildResult(strategy=strategy, plan=state.get("plan"), errors=state.get("errors", []))
