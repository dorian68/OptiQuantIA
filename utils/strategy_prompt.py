from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from utils.config import validate_config
from utils.strategy_chat_agent import StrategyChatResult, chat_step
from utils.strategy_schema import normalize_strategy


_FR_WORDS = {
    "strategie",
    "entree",
    "sortie",
    "risque",
    "actif",
    "marche",
    "crypto",
    "actions",
    "levier",
    "stop",
    "take",
    "profit",
    "date",
    "periode",
    "objectif",
    "rendement",
}

_PEDAGOGY_FR = {
    "market.assets": (
        "Aide: indique un ou plusieurs actifs a trader. Exemple: `BTC/USDT` ou `AAPL`."
    ),
    "market.timeframe": "Aide: choisis l unite de temps des bougies (ex: `1h`, `4h`, `1d`).",
    "market.assetClass": "Aide: precise la classe d actif (`crypto` ou `equity`).",
    "rules.entryConditions": (
        "Aide: regle d entree = condition pour ouvrir un trade. Exemple: "
        "`EMA(50) crosses above MA(20)`."
    ),
    "rules.exitConditions": (
        "Aide: regle de sortie = condition pour fermer un trade. Exemple: "
        "`EMA(50) crosses below MA(20)`."
    ),
    "risk.maxRiskPerTrade": (
        "Aide: risque max par trade en %. Exemple: `2` veut dire 2% du capital."
    ),
    "risk.stopLossValue": (
        "Aide: stop loss. Exemple: `5` pour 5% (si stopLossType = percentage)."
    ),
    "risk.takeProfitRatio": (
        "Aide: take profit en multiple du stop. Exemple: `2` = TP a 2x le stop."
    ),
    "backtest.startDate": "Aide: date de debut au format `YYYY-MM-DD`.",
    "backtest.endDate": "Aide: date de fin au format `YYYY-MM-DD`.",
}

_PEDAGOGY_EN = {
    "market.assets": "Help: list one or more assets. Example: `BTC/USDT` or `AAPL`.",
    "market.timeframe": "Help: choose a candle timeframe (e.g. `1h`, `4h`, `1d`).",
    "market.assetClass": "Help: specify asset class (`crypto` or `equity`).",
    "rules.entryConditions": (
        "Help: entry rule = condition to open a trade. Example: "
        "`EMA(50) crosses above MA(20)`."
    ),
    "rules.exitConditions": (
        "Help: exit rule = condition to close a trade. Example: "
        "`EMA(50) crosses below MA(20)`."
    ),
    "risk.maxRiskPerTrade": "Help: max risk per trade in %. Example: `2` = 2% of equity.",
    "risk.stopLossValue": "Help: stop loss. Example: `5` for 5% (if percentage).",
    "risk.takeProfitRatio": "Help: take profit as stop multiple. Example: `2` = 2x stop.",
    "backtest.startDate": "Help: start date in `YYYY-MM-DD`.",
    "backtest.endDate": "Help: end date in `YYYY-MM-DD`.",
}


def _detect_language(text: str) -> str:
    lowered = text.lower()
    if any(word in lowered for word in _FR_WORDS):
        return "fr"
    return "en"


def _append_pedagogy(reply: str, missing: list[str], language: str) -> str:
    if not missing:
        return reply

    if re.search(r"\b(exemple|example)\b", reply, flags=re.IGNORECASE):
        return reply

    hints = _PEDAGOGY_FR if language == "fr" else _PEDAGOGY_EN
    hint = hints.get(missing[0])
    if not hint:
        return reply

    return f"{reply}\n\n{hint}"


@dataclass
class StrategyPromptSession:
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    pedagogy: bool = True
    state: Optional[dict] = None
    last_result: Optional[StrategyChatResult] = None
    language: Optional[str] = None

    def step(
        self,
        user_text: str,
        assistant_reply: Optional[str] = None,
        append_reply: bool = True,
    ) -> StrategyChatResult:
        if not self.language:
            self.language = _detect_language(user_text)

        result, state = chat_step(
            user_text=user_text,
            state=self.state,
            model=self.model,
            temperature=self.temperature,
            api_key=self.api_key,
            base_url=self.base_url,
            assistant_reply_override=assistant_reply,
            append_reply=append_reply,
        )

        self.state = state

        if self.pedagogy:
            result.reply = _append_pedagogy(result.reply, result.missing, self.language or "en")

        self.last_result = result
        return result

    def ready(self) -> bool:
        if not self.last_result:
            return False
        return self.last_result.finalize and not self.last_result.missing and not self.last_result.errors

    def strategy(self) -> Dict[str, Any]:
        if not self.state:
            return normalize_strategy({})
        return normalize_strategy(self.state.get("strategy", {}))

    def validate(self) -> list[str]:
        errors: list[str] = []
        try:
            validate_config(self.strategy())
        except Exception as exc:
            errors.append(str(exc))
        return errors

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.strategy(), indent=indent)
