"""
Core simulation model for the U.S.-Iran game theory project.

Stage 5 backend upgrade:
- scripted mode is kept for controlled scenario analysis and report examples
- auto mode lets the model choose actions probabilistically
- manual/user mode is supported by passing explicit action pairs
- results are returned in UI-ready structures and converted to DataFrames

The model is intended for decision-support exploration, not prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import random
from typing import Iterable, Optional

import pandas as pd

from config import (
    DEFAULT_SCRIPTED_ACTIONS,
    IRAN_ACTIONS,
    PAYOFF_MATRIX,
    US_ACTIONS,
    SimulationConfig,
)


@dataclass
class SimulationState:
    round_num: int
    oil_price: float
    us_pressure: float
    iran_pressure: float
    regional_risk: float
    us_escalation_probability: float
    iran_escalation_probability: float
    note: str = ""


@dataclass
class RoundResult:
    round_num: int
    us_action: str
    iran_action: str

    us_payoff: int
    iran_payoff: int

    oil_before: float
    oil_after: float
    oil_change: float

    us_pressure_before: float
    us_pressure_after: float
    us_pressure_change: float

    iran_pressure_before: float
    iran_pressure_after: float
    iran_pressure_change: float

    regional_risk_before: float
    regional_risk_after: float
    regional_risk_change: float

    us_escalation_probability: float
    iran_escalation_probability: float

    threshold_note: str


@dataclass
class SimulationRun:
    config: SimulationConfig
    mode: str
    initial_state: SimulationState
    rounds: list[RoundResult]

    def to_dataframe(self, include_initial_state: bool = True) -> pd.DataFrame:
        rows: list[dict] = []

        if include_initial_state:
            rows.append(
                {
                    "round_num": 0,
                    "us_action": "Initial",
                    "iran_action": "Initial",
                    "us_payoff": 0,
                    "iran_payoff": 0,
                    "oil_before": self.initial_state.oil_price,
                    "oil_after": self.initial_state.oil_price,
                    "oil_change": 0.0,
                    "us_pressure_before": self.initial_state.us_pressure,
                    "us_pressure_after": self.initial_state.us_pressure,
                    "us_pressure_change": 0.0,
                    "iran_pressure_before": self.initial_state.iran_pressure,
                    "iran_pressure_after": self.initial_state.iran_pressure,
                    "iran_pressure_change": 0.0,
                    "regional_risk_before": self.initial_state.regional_risk,
                    "regional_risk_after": self.initial_state.regional_risk,
                    "regional_risk_change": 0.0,
                    "us_escalation_probability": self.initial_state.us_escalation_probability,
                    "iran_escalation_probability": self.initial_state.iran_escalation_probability,
                    "threshold_note": "Initial state.",
                }
            )

        rows.extend(asdict(row) for row in self.rounds)
        return pd.DataFrame(rows)

    def summary(self) -> dict:
        final_row = self.rounds[-1] if self.rounds else None
        return {
            "mode": self.mode,
            "rounds_completed": len(self.rounds),
            "starting_oil_price": self.initial_state.oil_price,
            "oil_price_date": self.config.oil_price_date,
            "final_oil_price": final_row.oil_after if final_row else self.initial_state.oil_price,
            "final_us_pressure": final_row.us_pressure_after if final_row else self.initial_state.us_pressure,
            "final_iran_pressure": final_row.iran_pressure_after if final_row else self.initial_state.iran_pressure,
        }


class IranConflictSimulation:
    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()
        self.rng = random.Random(self.config.random_seed)
        self.reset()

    def reset(self) -> None:
        self.oil_price = self.config.starting_oil_price
        self.us_pressure = self.config.starting_us_pressure
        self.iran_pressure = self.config.starting_iran_pressure
        self.regional_risk = self.config.starting_regional_risk
        self.us_escalation_probability = self.config.starting_us_escalation_probability
        self.iran_escalation_probability = self.config.starting_iran_escalation_probability

    @property
    def initial_state(self) -> SimulationState:
        return SimulationState(
            round_num=0,
            oil_price=self.config.starting_oil_price,
            us_pressure=self.config.starting_us_pressure,
            iran_pressure=self.config.starting_iran_pressure,
            regional_risk=self.config.starting_regional_risk,
            us_escalation_probability=self.config.starting_us_escalation_probability,
            iran_escalation_probability=self.config.starting_iran_escalation_probability,
            note="Initial state before any strategic action.",
        )

    @staticmethod
    def logistic(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    def get_payoff(self, us_action: str, iran_action: str) -> tuple[int, int]:
        if us_action not in US_ACTIONS:
            raise ValueError(f"Invalid U.S. action: {us_action}. Valid options: {US_ACTIONS}")
        if iran_action not in IRAN_ACTIONS:
            raise ValueError(f"Invalid Iran action: {iran_action}. Valid options: {IRAN_ACTIONS}")
        return PAYOFF_MATRIX[(us_action, iran_action)]

    def choose_us_action(self) -> str:
        if self.us_pressure >= self.config.us_threshold:
            return "Hold"
        return "Strike" if self.rng.random() < self.us_escalation_probability else "Hold"

    def choose_iran_action(self) -> str:
        if self.iran_pressure >= self.config.iran_threshold:
            return "De-escalate"
        return "Disrupt" if self.rng.random() < self.iran_escalation_probability else "De-escalate"

    def update_escalation_probabilities(self, us_payoff: int, iran_payoff: int) -> None:
        """
        Logistic-style probability update.

        Higher strategic benefit increases escalation probability.
        Higher accumulated pressure decreases escalation probability.

        This is not trained logistic regression. It is a transparent scoring
        rule that makes escalation probabilistic and interpretable.
        """
        us_score = (
            self.config.us_base_benefit
            + 0.35 * us_payoff
            - self.config.pressure_sensitivity * self.us_pressure
        )
        iran_score = (
            self.config.iran_base_benefit
            + 0.35 * iran_payoff
            - self.config.pressure_sensitivity * self.iran_pressure
        )

        self.us_escalation_probability = self.logistic(us_score)
        self.iran_escalation_probability = self.logistic(iran_score)

        if self.us_pressure >= self.config.us_threshold:
            self.us_escalation_probability = self.config.threshold_escalation_probability
        if self.iran_pressure >= self.config.iran_threshold:
            self.iran_escalation_probability = self.config.threshold_escalation_probability

    def update_state(self, us_action: str, iran_action: str, us_payoff: int, iran_payoff: int) -> tuple[float, float, float, float]:
        oil_change = 0.0
        us_pressure_change = 0.0
        iran_pressure_change = 0.0
        regional_risk_change = 0.0

        if iran_action == "Disrupt":
            disruption_effect = self.rng.uniform(*self.config.iran_disrupt_oil_range)
            oil_change += disruption_effect

            backlash = self.rng.uniform(*self.config.iran_disrupt_backlash_range)
            iran_pressure_change += backlash
            regional_risk_change += backlash * 0.75

        if us_action == "Strike":
            strike_oil_effect = self.rng.uniform(*self.config.us_strike_oil_range)
            oil_change += strike_oil_effect

            us_military_cost = self.rng.uniform(*self.config.us_strike_military_cost_range)
            iran_military_damage = self.rng.uniform(*self.config.iran_strike_damage_range)

            us_pressure_change += us_military_cost
            iran_pressure_change += iran_military_damage
            regional_risk_change += 4.0

        if us_action == "Hold" and iran_action == "De-escalate":
            oil_drop = self.rng.uniform(*self.config.deescalation_oil_drop_range)
            oil_change -= oil_drop

            us_relief = self.rng.uniform(*self.config.us_deescalation_relief_range)
            iran_relief = self.rng.uniform(*self.config.iran_deescalation_relief_range)

            us_pressure_change -= us_relief
            iran_pressure_change -= iran_relief
            regional_risk_change -= 3.0

        # Oil price changes affect both players, but more strongly affect U.S.
        # pressure in this simplified scenario because oil shock raises domestic
        # economic and political pressure on the U.S.
        us_pressure_change += max(oil_change, 0) * self.config.us_oil_pressure_weight
        iran_pressure_change += max(oil_change, 0) * self.config.iran_oil_pressure_weight

        if oil_change < 0:
            us_pressure_change += oil_change * 0.10
            iran_pressure_change += oil_change * 0.05

        # Positive payoff reduces perceived strategic pressure slightly.
        if us_payoff > 0:
            us_pressure_change -= 1.5
        if iran_payoff > 0:
            iran_pressure_change -= 1.5

        self.oil_price = max(0.0, self.oil_price + oil_change)
        self.us_pressure = min(100.0, max(0.0, self.us_pressure + us_pressure_change))
        self.iran_pressure = min(100.0, max(0.0, self.iran_pressure + iran_pressure_change))
        self.regional_risk = min(100.0, max(0.0, self.regional_risk + regional_risk_change))

        return oil_change, us_pressure_change, iran_pressure_change, regional_risk_change

    def threshold_note(self) -> str:
        notes = []
        if self.us_pressure >= self.config.us_threshold:
            notes.append("U.S. pressure threshold reached; U.S. strongly biased toward holding/de-escalation.")
        if self.iran_pressure >= self.config.iran_threshold:
            notes.append("Iran pressure threshold reached; Iran strongly biased toward de-escalation.")
        return " ".join(notes) if notes else "No threshold reached."

    def step(self, round_num: int, us_action: Optional[str] = None, iran_action: Optional[str] = None) -> RoundResult:
        oil_before = self.oil_price
        us_pressure_before = self.us_pressure
        iran_pressure_before = self.iran_pressure
        regional_risk_before = self.regional_risk

        us_action = us_action or self.choose_us_action()
        iran_action = iran_action or self.choose_iran_action()

        us_payoff, iran_payoff = self.get_payoff(us_action, iran_action)
        oil_change, us_pressure_change, iran_pressure_change, regional_risk_change = self.update_state(
            us_action, iran_action, us_payoff, iran_payoff
        )
        self.update_escalation_probabilities(us_payoff, iran_payoff)

        return RoundResult(
            round_num=round_num,
            us_action=us_action,
            iran_action=iran_action,
            us_payoff=us_payoff,
            iran_payoff=iran_payoff,
            oil_before=oil_before,
            oil_after=self.oil_price,
            oil_change=oil_change,
            us_pressure_before=us_pressure_before,
            us_pressure_after=self.us_pressure,
            us_pressure_change=us_pressure_change,
            iran_pressure_before=iran_pressure_before,
            iran_pressure_after=self.iran_pressure,
            iran_pressure_change=iran_pressure_change,
            regional_risk_before=regional_risk_before,
            regional_risk_after=self.regional_risk,
            regional_risk_change=regional_risk_change,
            us_escalation_probability=self.us_escalation_probability,
            iran_escalation_probability=self.iran_escalation_probability,
            threshold_note=self.threshold_note(),
        )

    def run_scripted(self, actions: Optional[Iterable[tuple[str, str]]] = None, max_rounds: Optional[int] = None) -> SimulationRun:
        self.reset()
        action_list = list(actions or DEFAULT_SCRIPTED_ACTIONS)
        if max_rounds is not None:
            action_list = action_list[:max_rounds]

        rounds = [self.step(i, us, iran) for i, (us, iran) in enumerate(action_list, start=1)]
        return SimulationRun(self.config, "scripted", self.initial_state, rounds)

    def run_auto(self, max_rounds: Optional[int] = None) -> SimulationRun:
        self.reset()
        total_rounds = max_rounds or self.config.max_rounds
        rounds = [self.step(i) for i in range(1, total_rounds + 1)]
        return SimulationRun(self.config, "auto", self.initial_state, rounds)

    def run_manual(self, actions: Iterable[tuple[str, str]]) -> SimulationRun:
        # Manual mode means actions are supplied externally, such as from a CLI
        # argument or future Streamlit widgets.
        return self.run_scripted(actions=actions)


def parse_action_sequence(action_text: str) -> list[tuple[str, str]]:
    """
    Parse CLI action strings such as:
        "Strike:Disrupt,Hold:De-escalate,Hold:De-escalate"
    """
    if not action_text.strip():
        raise ValueError("Manual mode requires at least one action pair.")

    parsed: list[tuple[str, str]] = []
    for item in action_text.split(","):
        if ":" not in item:
            raise ValueError(f"Invalid action pair '{item}'. Use format US:Iran.")
        us_action, iran_action = [part.strip() for part in item.split(":", 1)]
        if us_action not in US_ACTIONS:
            raise ValueError(f"Invalid U.S. action '{us_action}'. Valid options: {US_ACTIONS}")
        if iran_action not in IRAN_ACTIONS:
            raise ValueError(f"Invalid Iran action '{iran_action}'. Valid options: {IRAN_ACTIONS}")
        parsed.append((us_action, iran_action))
    return parsed
