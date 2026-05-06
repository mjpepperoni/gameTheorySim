"""
Equilibrium analysis helpers for the U.S.-Iran game theory simulation.

This module provides equilibrium analysis for the static 2x2 payoff matrix used
in the project. When PyGambit is installed, it builds a Gambit strategic-form
game and uses Gambit's Nash solvers to compute pure and mixed equilibria. It also
keeps direct 2x2 fallback solvers so the project remains runnable and the results
remain easy to inspect if PyGambit is unavailable.

Important: this module is for the static payoff matrix only. The repeated,
state-dependent simulation remains in simulation.py because Gambit/PyGambit is
better suited to static game analysis than to the evolving oil-price/pressure
simulation used here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import IRAN_ACTIONS, PAYOFF_MATRIX, US_ACTIONS


@dataclass
class PureEquilibrium:
    us_action: str
    iran_action: str
    us_payoff: int
    iran_payoff: int


@dataclass
class MixedEquilibrium:
    us_strategy: dict[str, float]
    iran_strategy: dict[str, float]


@dataclass
class EquilibriumAnalysis:
    pure_equilibria: list[PureEquilibrium]
    mixed_equilibrium: MixedEquilibrium | None
    pygambit_available: bool
    method_note: str

    def to_text(self) -> str:
        lines: list[str] = []
        lines.append("Equilibrium Analysis for Static Payoff Matrix")
        lines.append("=" * 48)
        lines.append(self.method_note)
        lines.append("")

        if self.pure_equilibria:
            lines.append("Pure-strategy Nash equilibria:")
            for eq in self.pure_equilibria:
                lines.append(
                    f"- U.S. {eq.us_action} / Iran {eq.iran_action} "
                    f"-> payoff ({eq.us_payoff}, {eq.iran_payoff})"
                )
        else:
            lines.append("Pure-strategy Nash equilibria: none found.")

        lines.append("")
        if self.mixed_equilibrium:
            lines.append("Mixed-strategy equilibrium:")
            lines.append(
                "- U.S.: "
                + ", ".join(
                    f"{action}: {prob:.2f}"
                    for action, prob in self.mixed_equilibrium.us_strategy.items()
                )
            )
            lines.append(
                "- Iran: "
                + ", ".join(
                    f"{action}: {prob:.2f}"
                    for action, prob in self.mixed_equilibrium.iran_strategy.items()
                )
            )
        else:
            lines.append("Mixed-strategy equilibrium: not available for this payoff structure.")

        lines.append("")
        lines.append("Interpretation:")
        lines.append(
            "The equilibrium analysis applies only to the static payoff matrix. "
            "The dynamic simulation extends this by adding state variables such as "
            "oil price, pressure indices, regional risk, and escalation probabilities."
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pure_equilibria": [eq.__dict__ for eq in self.pure_equilibria],
            "mixed_equilibrium": None
            if self.mixed_equilibrium is None
            else {
                "us_strategy": self.mixed_equilibrium.us_strategy,
                "iran_strategy": self.mixed_equilibrium.iran_strategy,
            },
            "pygambit_available": self.pygambit_available,
            "method_note": self.method_note,
        }


def pygambit_is_available() -> bool:
    try:
        import pygambit  # noqa: F401
        return True
    except Exception:
        return False


def _to_float(value: Any) -> float:
    """Convert PyGambit Rational/Decimal/etc. probabilities into float safely."""
    try:
        return float(value)
    except Exception:
        return float(str(value))


def build_pygambit_game():
    """
    Build a PyGambit strategic-form game from the project payoff matrix.

    This follows the PyGambit quickstart pattern:
    1. Create a normal-form game with Game.new_table.
    2. Label players and strategies.
    3. Assign outcome payoffs using strategy labels and player labels.
    """
    import pygambit as gbt

    game = gbt.Game.new_table(
        [len(US_ACTIONS), len(IRAN_ACTIONS)],
        title="U.S.-Iran Strategic Interaction",
    )

    game.players[0].label = "U.S."
    game.players[1].label = "Iran"

    for i, action in enumerate(US_ACTIONS):
        game.players[0].strategies[i].label = action

    for j, action in enumerate(IRAN_ACTIONS):
        game.players[1].strategies[j].label = action

    for us_action in US_ACTIONS:
        for iran_action in IRAN_ACTIONS:
            us_payoff, iran_payoff = PAYOFF_MATRIX[(us_action, iran_action)]
            game[us_action, iran_action]["U.S."] = us_payoff
            game[us_action, iran_action]["Iran"] = iran_payoff

    return game


def _get_equilibrium_profiles(result: Any) -> list[Any]:
    """
    Normalize PyGambit NashComputationResult output.

    Current PyGambit exposes equilibria through result.equilibria. Some versions
    may also allow direct iteration.
    """
    if hasattr(result, "equilibria"):
        return list(result.equilibria)
    return list(result)


def _extract_strategy_probabilities(profile: Any) -> tuple[dict[str, float], dict[str, float]]:
    """
    Extract probabilities from a PyGambit MixedStrategyProfile.

    PyGambit profiles can be accessed by player label and strategy label:
        profile["U.S."]["Strike"]
    """
    us_strategy = {action: _to_float(profile["U.S."][action]) for action in US_ACTIONS}
    iran_strategy = {action: _to_float(profile["Iran"][action]) for action in IRAN_ACTIONS}
    return us_strategy, iran_strategy


def _profile_is_pure(
    us_strategy: dict[str, float],
    iran_strategy: dict[str, float],
    tolerance: float = 1e-9,
) -> bool:
    """Return True if both players assign probability 1 to exactly one action."""
    us_probs = list(us_strategy.values())
    iran_probs = list(iran_strategy.values())

    us_pure = (
        any(abs(prob - 1.0) <= tolerance for prob in us_probs)
        and all(abs(prob) <= tolerance or abs(prob - 1.0) <= tolerance for prob in us_probs)
    )
    iran_pure = (
        any(abs(prob - 1.0) <= tolerance for prob in iran_probs)
        and all(abs(prob) <= tolerance or abs(prob - 1.0) <= tolerance for prob in iran_probs)
    )

    return us_pure and iran_pure


def _pure_equilibrium_from_profile(profile: Any) -> PureEquilibrium | None:
    us_strategy, iran_strategy = _extract_strategy_probabilities(profile)

    if not _profile_is_pure(us_strategy, iran_strategy):
        return None

    us_action = max(us_strategy, key=us_strategy.get)
    iran_action = max(iran_strategy, key=iran_strategy.get)
    us_payoff, iran_payoff = PAYOFF_MATRIX[(us_action, iran_action)]

    return PureEquilibrium(
        us_action=us_action,
        iran_action=iran_action,
        us_payoff=us_payoff,
        iran_payoff=iran_payoff,
    )


def _mixed_equilibrium_from_profile(profile: Any) -> MixedEquilibrium:
    us_strategy, iran_strategy = _extract_strategy_probabilities(profile)
    return MixedEquilibrium(us_strategy=us_strategy, iran_strategy=iran_strategy)


def compute_pygambit_pure_equilibria() -> list[PureEquilibrium]:
    """
    Compute pure-strategy Nash equilibria using PyGambit.

    If PyGambit is not installed or the solver raises an exception, this returns
    an empty list so the caller can fall back to the transparent direct solver.
    """
    try:
        import pygambit as gbt

        game = build_pygambit_game()
        result = gbt.nash.enumpure_solve(game)
        profiles = _get_equilibrium_profiles(result)

        equilibria: list[PureEquilibrium] = []
        seen: set[tuple[str, str]] = set()

        for profile in profiles:
            eq = _pure_equilibrium_from_profile(profile)
            if eq is None:
                continue

            key = (eq.us_action, eq.iran_action)
            if key not in seen:
                equilibria.append(eq)
                seen.add(key)

        return equilibria

    except Exception:
        return []


def compute_pygambit_mixed_equilibrium() -> MixedEquilibrium | None:
    """
    Compute a mixed-strategy equilibrium using PyGambit.

    For a 2x2 game, PyGambit's mixed solver may return pure equilibria and/or
    mixed equilibria depending on the payoff structure and solver behavior.
    This function prefers a non-pure mixed profile when available. If PyGambit
    is unavailable or does not return a usable mixed profile, it returns None.
    """
    try:
        import pygambit as gbt

        game = build_pygambit_game()
        result = gbt.nash.enummixed_solve(game)
        profiles = _get_equilibrium_profiles(result)

        fallback_profile: Any | None = None

        for profile in profiles:
            us_strategy, iran_strategy = _extract_strategy_probabilities(profile)

            if not _profile_is_pure(us_strategy, iran_strategy):
                return MixedEquilibrium(us_strategy=us_strategy, iran_strategy=iran_strategy)

            fallback_profile = profile

        if fallback_profile is not None:
            return _mixed_equilibrium_from_profile(fallback_profile)

        return None

    except Exception:
        return None


# -----------------------------
# Transparent direct fallback solvers
# -----------------------------

def _is_best_response_for_us(us_action: str, iran_action: str) -> bool:
    actual_payoff = PAYOFF_MATRIX[(us_action, iran_action)][0]
    best_payoff = max(PAYOFF_MATRIX[(candidate, iran_action)][0] for candidate in US_ACTIONS)
    return actual_payoff == best_payoff


def _is_best_response_for_iran(us_action: str, iran_action: str) -> bool:
    actual_payoff = PAYOFF_MATRIX[(us_action, iran_action)][1]
    best_payoff = max(PAYOFF_MATRIX[(us_action, candidate)][1] for candidate in IRAN_ACTIONS)
    return actual_payoff == best_payoff


def find_pure_nash_equilibria() -> list[PureEquilibrium]:
    equilibria: list[PureEquilibrium] = []
    for us_action in US_ACTIONS:
        for iran_action in IRAN_ACTIONS:
            if _is_best_response_for_us(us_action, iran_action) and _is_best_response_for_iran(us_action, iran_action):
                us_payoff, iran_payoff = PAYOFF_MATRIX[(us_action, iran_action)]
                equilibria.append(PureEquilibrium(us_action, iran_action, us_payoff, iran_payoff))
    return equilibria


def compute_mixed_equilibrium_2x2() -> MixedEquilibrium | None:
    """
    Direct mixed equilibrium calculation for a 2x2 normal-form game.

    Rows are U.S. actions: [Strike, Hold]
    Columns are Iran actions: [Disrupt, De-escalate]

    q = probability Iran chooses Disrupt, making U.S. indifferent.
    p = probability U.S. chooses Strike, making Iran indifferent.
    """
    if len(US_ACTIONS) != 2 or len(IRAN_ACTIONS) != 2:
        return None

    us_row_1, us_row_2 = US_ACTIONS
    iran_col_1, iran_col_2 = IRAN_ACTIONS

    a = PAYOFF_MATRIX[(us_row_1, iran_col_1)][0]
    b = PAYOFF_MATRIX[(us_row_1, iran_col_2)][0]
    c = PAYOFF_MATRIX[(us_row_2, iran_col_1)][0]
    d = PAYOFF_MATRIX[(us_row_2, iran_col_2)][0]

    e = PAYOFF_MATRIX[(us_row_1, iran_col_1)][1]
    f = PAYOFF_MATRIX[(us_row_1, iran_col_2)][1]
    g = PAYOFF_MATRIX[(us_row_2, iran_col_1)][1]
    h = PAYOFF_MATRIX[(us_row_2, iran_col_2)][1]

    q_denominator = a - b - c + d
    p_denominator = e - f - g + h

    if q_denominator == 0 or p_denominator == 0:
        return None

    q = (d - b) / q_denominator
    p = (h - g) / p_denominator

    if not (0 <= p <= 1 and 0 <= q <= 1):
        return None

    return MixedEquilibrium(
        us_strategy={us_row_1: p, us_row_2: 1 - p},
        iran_strategy={iran_col_1: q, iran_col_2: 1 - q},
    )


def compute_equilibrium_analysis() -> EquilibriumAnalysis:
    available = pygambit_is_available()

    if available:
        pygambit_pure = compute_pygambit_pure_equilibria()
        pygambit_mixed = compute_pygambit_mixed_equilibrium()

        pure_equilibria = pygambit_pure if pygambit_pure else find_pure_nash_equilibria()
        mixed_equilibrium = pygambit_mixed if pygambit_mixed else compute_mixed_equilibrium_2x2()

        method_note = (
            "Method: Equilibria were computed using PyGambit for the static payoff matrix."
        )
    else:
        pure_equilibria = find_pure_nash_equilibria()
        mixed_equilibrium = compute_mixed_equilibrium_2x2()

        method_note = (
            "Method: PyGambit was not available, so the project used a direct 2x2 Nash equilibrium solver."
        )

    return EquilibriumAnalysis(
        pure_equilibria=pure_equilibria,
        mixed_equilibrium=mixed_equilibrium,
        pygambit_available=available,
        method_note=method_note,
    )


if __name__ == "__main__":
    print(compute_equilibrium_analysis().to_text())
