"""
Oil price data helpers.

For the final project, Brent crude is used because it better reflects global
seaborne oil-market conditions and Middle East chokepoint risk than WTI.

To hardcode a FRED key for local coursework use, replace FRED_API_KEY below.
Do not commit a real API key to a public repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# Local-use placeholder. Replace with your actual key on your machine if desired.
FRED_API_KEY = "4761e44bc0f62b00af269161a40c9818"


@dataclass
class OilPriceResult:
    price: float
    date: str
    source: str


def fetch_latest_brent_price(default_price: float = 85.0) -> OilPriceResult:
    """
    Fetch latest Brent crude oil price from FRED.

    FRED series:
    DCOILBRENTEU = Crude Oil Prices: Brent - Europe, Dollars per Barrel

    Returns a default value if fredapi is not installed, no key is supplied,
    or the data request fails.
    """

    if not FRED_API_KEY or FRED_API_KEY == "YOUR_FRED_API_KEY_HERE":
        return OilPriceResult(
            price=default_price,
            date="Manual/default input",
            source="Default value; FRED key not configured",
        )

    try:
        from fredapi import Fred

        fred = Fred(api_key=FRED_API_KEY)
        data = fred.get_series("DCOILBRENTEU").dropna()
        latest_date = data.index[-1].strftime("%Y-%m-%d")
        latest_price = float(data.iloc[-1])
        return OilPriceResult(
            price=latest_price,
            date=latest_date,
            source="FRED DCOILBRENTEU Brent crude oil price",
        )
    except Exception as exc:
        return OilPriceResult(
            price=default_price,
            date="Manual/default input",
            source=f"Default value; FRED fetch failed: {exc}",
        )
