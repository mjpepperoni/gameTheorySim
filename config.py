"""
Configuration values for the U.S.–Iran game theory simulation.

These values are scenario assumptions, not exact real-world measurements.
They are designed to make the simulation interpretable for an applied game
Theory / decision-support project.
"""

from dataclasses import dataclass


# Core payoff matrix:
# Each tuple is (US payoff, Iran payoff).
PAYOFF_MATRIX = {
    ("Strike", "Disrupt"): (-5, -6),
    ("Strike", "De-escalate"): (3, -5),
    ("Hold", "Disrupt"): (-3, 3),
    ("Hold", "De-escalate"): (2, 2),
}

US_ACTIONS = ["Strike", "Hold"]
IRAN_ACTIONS = ["Disrupt", "De-escalate"]

# Controlled scenario used for report/demo/stress testing.
DEFAULT_SCRIPTED_ACTIONS = [
    ("Strike", "Disrupt"),
    ("Strike", "Disrupt"),
    ("Hold", "De-escalate"),
    ("Strike", "De-escalate"),
    ("Strike", "Disrupt"),
    ("Strike", "Disrupt"),
    ("Hold", "De-escalate"),
    ("Hold", "De-escalate"),
]


@dataclass
class SimulationConfig:
    """
    Tunable model settings.

    Pressure indices are on a 0-100 scale:
    0 = no accumulated pressure
    100 = maximum tolerated pressure in this simplified model
    """

    starting_oil_price: float = 85.0
    oil_price_date: str = "Manual/default input"

    starting_us_pressure: float = 10.0
    starting_iran_pressure: float = 12.0
    starting_regional_risk: float = 10.0

    us_threshold: float = 75.0
    iran_threshold: float = 60.0

    max_rounds: int = 20
    random_seed: int = 7

    # Bounded random ranges for oil updates.
    # These represent uncertainty in market response.
    iran_disrupt_oil_range: tuple[float, float] = (8.0, 15.0)
    us_strike_oil_range: tuple[float, float] = (2.0, 6.0)
    deescalation_oil_drop_range: tuple[float, float] = (5.0, 10.0)

    # Pressure update weights.
    # These are scenario weights, not empirical coefficients.
    us_oil_pressure_weight: float = 0.30
    iran_oil_pressure_weight: float = 0.10

    us_strike_military_cost_range: tuple[float, float] = (3.0, 6.0)
    iran_strike_damage_range: tuple[float, float] = (10.0, 18.0)
    iran_disrupt_backlash_range: tuple[float, float] = (3.0, 8.0)

    # Pressure relief when de-escalation occurs.
    us_deescalation_relief_range: tuple[float, float] = (2.0, 5.0)
    iran_deescalation_relief_range: tuple[float, float] = (5.0, 10.0)

    # Escalation probability parameters.
    # Higher strategic benefit increases escalation probability.
    # Higher accumulated pressure decreases escalation probability.
    us_base_benefit: float = 3.0
    iran_base_benefit: float = 3.5
    pressure_sensitivity: float = 0.08

    # Below threshold, this is the starting probability for escalation.
    starting_us_escalation_probability: float = 0.50
    starting_iran_escalation_probability: float = 0.50

    # Once a threshold is reached, escalation becomes unlikely.
    # This models a strong bias toward de-escalation, not a literal guarantee.
    threshold_escalation_probability: float = 0.10
