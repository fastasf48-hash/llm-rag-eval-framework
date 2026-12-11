"""Token pricing and deterministic token estimates.

Prices are USD per million tokens. Override or extend them with a JSON/YAML file passed as
EVAL_PRICING_FILE, shaped like ``{"my-model": {"input_per_mtok": 1.0, "output_per_mtok": 5.0}}``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml
from pydantic import BaseModel


class ModelPrice(BaseModel):
    input_per_mtok: float
    output_per_mtok: float


DEFAULT_PRICES: dict[str, ModelPrice] = {
    "claude-fable-5-2": ModelPrice(input_per_mtok=8.00, output_per_mtok=40.00),
    "claude-opus-5-5": ModelPrice(input_per_mtok=4.00, output_per_mtok=20.00),
    "claude-opus-5": ModelPrice(input_per_mtok=5.00, output_per_mtok=25.00),
    "claude-opus-4-8": ModelPrice(input_per_mtok=5.00, output_per_mtok=25.00),
    "claude-sonnet-5-5": ModelPrice(input_per_mtok=2.00, output_per_mtok=10.00),
    "claude-sonnet-5": ModelPrice(input_per_mtok=2.00, output_per_mtok=10.00),
    "claude-haiku-5-5": ModelPrice(input_per_mtok=0.10, output_per_mtok=0.50),
    "claude-haiku-4-5": ModelPrice(input_per_mtok=1.00, output_per_mtok=5.00),
}


class PricingTable(BaseModel):
    prices: dict[str, ModelPrice]

    def knows(self, model: str) -> bool:
        return model in self.prices

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Estimated USD cost. Unknown models cost 0 (and `knows()` returns False)."""
        price = self.prices.get(model)
        if price is None:
            return 0.0
        return round((input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1_000_000, 8)


def load_pricing(path: str | Path | None = None) -> PricingTable:
    prices = dict(DEFAULT_PRICES)
    if path:
        text = Path(path).read_text(encoding="utf-8")
        data = json.loads(text) if str(path).endswith(".json") else yaml.safe_load(text)
        prices.update({model: ModelPrice(**p) for model, p in data.items()})
    return PricingTable(prices=prices)


def estimate_tokens(text: str) -> int:
    """Deterministic approximation (~4 characters per token) used when no API call is made."""
    return max(1, math.ceil(len(text) / 4)) if text else 0
