"""Numbers as people write them."""

from __future__ import annotations

import math


def plain(value: float, digits: int = 4) -> str:
    """A number with about ``digits`` figures and never in the 3.3e+05 style:
    0.05, 12.35, 330,412. Big numbers keep every whole digit."""
    value = float(value)
    if not math.isfinite(value) or value == 0:
        return "0" if value == 0 else str(value)
    if abs(value) >= 10**digits:
        return f"{value:,.0f}"
    places = max(0, digits - 1 - math.floor(math.log10(abs(value))))
    text = f"{value:.{min(places, 12)}f}"
    return (text.rstrip("0").rstrip(".") if "." in text else text) or "0"
