"""
Visualization helpers for the simulation.

These figures are used in both the report and the Streamlit dashboard:
- payoff heatmap
- oil price graph
- pressure index graph
- escalation probability graph
- simulation timeline
- combined event/oil overlay
- decision space visualization
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import PAYOFF_MATRIX, SimulationConfig


def plot_payoff_heatmap() -> plt.Figure:
    rows = ["US Strike", "US Hold"]
    cols = ["Iran Disrupt", "Iran De-escalate"]
    combined = [
        [sum(PAYOFF_MATRIX[("Strike", "Disrupt")]), sum(PAYOFF_MATRIX[("Strike", "De-escalate")])],
        [sum(PAYOFF_MATRIX[("Hold", "Disrupt")]), sum(PAYOFF_MATRIX[("Hold", "De-escalate")])],
    ]

    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(combined)

    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(rows)))
    ax.set_xticklabels(cols)
    ax.set_yticklabels(rows)

    for i in range(len(rows)):
        for j in range(len(cols)):
            us_action = "Strike" if i == 0 else "Hold"
            iran_action = "Disrupt" if j == 0 else "De-escalate"
            payoff = PAYOFF_MATRIX[(us_action, iran_action)]
            ax.text(j, i, f"{payoff}\nTotal={combined[i][j]}", ha="center", va="center")

    ax.set_title("Payoff Matrix Heatmap: Combined Strategic Outcome")
    fig.colorbar(im, ax=ax, label="Combined payoff")
    fig.tight_layout()
    return fig


def create_payoff_heatmap(output_path: str | Path) -> None:
    fig = plot_payoff_heatmap()
    fig.savefig(Path(output_path), dpi=200)
    plt.close(fig)


def plot_oil_price_graph(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["round_num"], df["oil_after"], marker="o")

    for _, row in df.iterrows():
        label = "Initial" if int(row["round_num"]) == 0 else f"{row['us_action']} / {row['iran_action']}"
        ax.annotate(
            label,
            (row["round_num"], row["oil_after"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )

    ax.set_title("Simulated Oil Price Across Rounds")
    ax.set_xlabel("Round")
    ax.set_ylabel("Oil price")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def create_oil_price_graph(df: pd.DataFrame, output_path: str | Path) -> None:
    fig = plot_oil_price_graph(df)
    fig.savefig(Path(output_path), dpi=200)
    plt.close(fig)


def plot_pressure_graph(df: pd.DataFrame, config: SimulationConfig | None = None) -> plt.Figure:
    config = config or SimulationConfig()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    us_line, = ax.plot(df["round_num"], df["us_pressure_after"], marker="o", label="U.S. pressure")
    iran_line, = ax.plot(df["round_num"], df["iran_pressure_after"], marker="o", label="Iran pressure")

    ax.axhline(config.us_threshold, linestyle="--", color=us_line.get_color(), label="U.S. threshold")
    ax.axhline(config.iran_threshold, linestyle="--", color=iran_line.get_color(), label="Iran threshold")

    ax.set_title("Pressure Indices Across Simulation Rounds")
    ax.set_xlabel("Round")
    ax.set_ylabel("Pressure index (0-100)")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def create_pressure_graph(df: pd.DataFrame, output_path: str | Path, config: SimulationConfig | None = None) -> None:
    fig = plot_pressure_graph(df, config=config)
    fig.savefig(Path(output_path), dpi=200)
    plt.close(fig)


def plot_escalation_probability_graph(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["round_num"], df["us_escalation_probability"], marker="o", label="U.S. escalation probability")
    ax.plot(df["round_num"], df["iran_escalation_probability"], marker="o", label="Iran escalation probability")

    ax.set_title("Escalation Probability Across Simulation Rounds")
    ax.set_xlabel("Round")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def create_escalation_probability_graph(df: pd.DataFrame, output_path: str | Path) -> None:
    fig = plot_escalation_probability_graph(df)
    fig.savefig(Path(output_path), dpi=200)
    plt.close(fig)


def plot_simulation_timeline(df: pd.DataFrame) -> plt.Figure:
    event_df = df[df["round_num"] > 0].copy()

    # Widen the figure as rounds increase so labels remain readable.
    width = max(9, 0.55 * max(len(event_df), 1))
    fig, ax = plt.subplots(figsize=(width, 4.2))

    if event_df.empty:
        ax.text(0.5, 0.5, "No simulation events yet", ha="center", va="center")
        ax.set_axis_off()
        return fig

    y_us = 1
    y_iran = 0
    ax.scatter(event_df["round_num"], [y_us] * len(event_df), marker="s", label="U.S. action")
    ax.scatter(event_df["round_num"], [y_iran] * len(event_df), marker="s", label="Iran action")

    for _, row in event_df.iterrows():
        ax.text(row["round_num"], y_us + 0.08, row["us_action"], ha="center", fontsize=8)
        ax.text(
            row["round_num"],
            y_iran - 0.16,
            row["iran_action"],
            ha="right",
            va="top",
            fontsize=8,
            rotation=45,
        )

    ax.set_title("Simulation Timeline: Round-by-Round Strategic Actions")
    ax.set_xlabel("Round")
    ax.set_yticks([y_iran, y_us])
    ax.set_yticklabels(["Iran", "United States"])
    ax.set_ylim(-0.65, 1.5)
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def create_simulation_timeline(df: pd.DataFrame, output_path: str | Path) -> None:
    fig = plot_simulation_timeline(df)
    fig.savefig(Path(output_path), dpi=200)
    plt.close(fig)

def plot_decision_space(df: pd.DataFrame, config: SimulationConfig | None = None) -> plt.Figure:
    config = config or SimulationConfig()
    fig, ax = plt.subplots(figsize=(7.5, 5))

    scatter = ax.scatter(
        df["us_pressure_after"],
        df["iran_pressure_after"],
        c=df["round_num"],
        s=90,
        alpha=0.85,
    )

    for _, row in df.iterrows():
        label = "Initial" if int(row["round_num"]) == 0 else f"R{int(row['round_num'])}"
        ax.annotate(label, (row["us_pressure_after"], row["iran_pressure_after"]), textcoords="offset points", xytext=(5, 5), fontsize=8)

    # Match threshold line colors to the pressure graphs for consistency.
    ax.axvline(config.us_threshold, linestyle="--", color="tab:blue", label="U.S. threshold")
    ax.axhline(config.iran_threshold, linestyle="--", color="tab:orange", label="Iran threshold")
    ax.set_title("Decision Space: Pressure Tradeoff Trajectory")
    ax.set_xlabel("U.S. pressure index")
    ax.set_ylabel("Iran pressure index")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    fig.colorbar(scatter, ax=ax, label="Round")
    ax.legend()
    fig.tight_layout()
    return fig


def create_decision_space(df: pd.DataFrame, output_path: str | Path, config: SimulationConfig | None = None) -> None:
    fig = plot_decision_space(df, config=config)
    fig.savefig(Path(output_path), dpi=200)
    plt.close(fig)
