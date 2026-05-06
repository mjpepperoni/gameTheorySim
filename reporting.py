"""Text formatting helpers for terminal output, report excerpts, and dashboard display."""

from __future__ import annotations

import pandas as pd


def format_simulation_report(df: pd.DataFrame, max_rounds: int = 5) -> str:
    """Format the first rounds of a simulation, including initial conditions."""
    lines: list[str] = []
    display_rows = df.head(max_rounds + 1)

    for _, row in display_rows.iterrows():
        if int(row["round_num"]) == 0:
            lines.append("Initial Conditions:")
            lines.append(f"Starting Oil Price (Brent Crude) per Barrel: {row['oil_after']:.2f}")
            lines.append(f"Starting U.S. Pressure: {row['us_pressure_after']:.2f}")
            lines.append(f"Starting Iran Pressure: {row['iran_pressure_after']:.2f}")
            lines.append(f"Starting Regional Risk: {row['regional_risk_after']:.2f}")
            lines.append(
                "Starting Escalation Probabilities: "
                f"US={row['us_escalation_probability']:.2f}, "
                f"Iran={row['iran_escalation_probability']:.2f}"
            )
            lines.append("")
            continue

        lines.append(f"Round {int(row['round_num'])}:")
        lines.append(f"US: {row['us_action']} | Iran: {row['iran_action']}")
        lines.append(f"Payoff: ({int(row['us_payoff'])}, {int(row['iran_payoff'])})")
        lines.append(
            f"Oil Price: {row['oil_before']:.2f} -> {row['oil_after']:.2f} "
            f"({row['oil_change']:+.2f})"
        )
        lines.append(
            f"US Pressure: {row['us_pressure_before']:.2f} -> {row['us_pressure_after']:.2f} "
            f"({row['us_pressure_change']:+.2f})"
        )
        lines.append(
            f"Iran Pressure: {row['iran_pressure_before']:.2f} -> {row['iran_pressure_after']:.2f} "
            f"({row['iran_pressure_change']:+.2f})"
        )
        lines.append(
            f"Escalation Probabilities: US={row['us_escalation_probability']:.2f}, "
            f"Iran={row['iran_escalation_probability']:.2f}"
        )
        lines.append(f"Threshold note: {row['threshold_note']}")
        lines.append("")

    return "\n".join(lines)
