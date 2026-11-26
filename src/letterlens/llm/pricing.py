"""Token prices per model, loaded from `llm_prices.toml` (config, not code)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

_PER_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class Price:
    input_per_mtok: Decimal
    output_per_mtok: Decimal

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (
            Decimal(input_tokens) * self.input_per_mtok
            + Decimal(output_tokens) * self.output_per_mtok
        ) / _PER_MILLION


class PriceTable:
    def __init__(self, prices: dict[str, Price]) -> None:
        self._prices = prices

    @classmethod
    def from_file(cls, path: Path) -> PriceTable:
        if not path.is_file():
            return cls({})
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls(
            {
                model: Price(Decimal(str(p["input"])), Decimal(str(p["output"])))
                for model, p in data.get("models", {}).items()
            }
        )

    def cost_usd(self, model: str, input_tokens: int, output_tokens: int) -> Decimal | None:
        """Cost in USD, or None if the model has no price entry (we never guess)."""
        price = self._prices.get(model)
        return None if price is None else price.cost(input_tokens, output_tokens)
