"""
Streamlit dashboard for the U.S.–Iran game theory simulation.

Run:
    streamlit run app.py

The dashboard is intentionally designed as a decision-support prototype. It does
not predict real-world conflict outcomes. It lets users explore how strategic
actions, oil-price shocks, pressure thresholds, and escalation probabilities
interact across repeated rounds.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import DEFAULT_SCRIPTED_ACTIONS, IRAN_ACTIONS, PAYOFF_MATRIX, US_ACTIONS, SimulationConfig
from gambit_analysis import compute_equilibrium_analysis
from oil_data import fetch_latest_brent_price
from reporting import format_simulation_report
from simulation import IranConflictSimulation
from visualizations import (
    plot_decision_space,
    plot_escalation_probability_graph,
    plot_oil_price_graph,
    plot_payoff_heatmap,
    plot_pressure_graph,
    plot_simulation_timeline,
)

st.set_page_config(
    page_title="U.S.–Iran Game Theory Simulation",
    page_icon="🌐",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_fred_oil_price(default_price: float) -> dict:
    result = fetch_latest_brent_price(default_price=default_price)
    return {"price": result.price, "date": result.date, "source": result.source}


def build_config() -> tuple[SimulationConfig, str, str]:
    st.sidebar.header("Simulation Settings")
    DEFAULT_BASELINE_PRICE = 85.0

    mode = st.sidebar.radio(
        "Simulation mode",
        ["Auto simulation", "Manual user choices", "Scripted scenario"],
        index=0,
        help="Scripted mode is for controlled demonstrations; auto mode lets the model choose; manual mode lets users choose actions.",
    )

    # --- Scripted scenario explanation (shown immediately under mode selection) ---
    if mode == "Scripted scenario":
        st.sidebar.markdown("### Scripted Scenario: Escalation Cycles")

        st.sidebar.caption(
            "This scenario demonstrates repeated cycles of escalation and de-escalation. "
            "It shows how pressure builds during escalation phases and partially recovers during de-escalation, "
            "highlighting the dynamic balance between strategic actions and economic constraints."
        )

        with st.sidebar.expander("View scripted actions"):
            st.write(DEFAULT_SCRIPTED_ACTIONS[: SimulationConfig.max_rounds])

    oil_source_choice = st.sidebar.radio(
        "Starting oil price source",
        ["FRED Brent crude", "Manual input", "Default baseline"],
        index=0,
        help="Use Brent crude because it better reflects global seaborne oil market risk.",
    )
    st.sidebar.caption(
        "FRED Brent crude price refers to the global benchmark price of oil (Brent crude) "
        "retrieved from the Federal Reserve Economic Data (FRED) database. It reflects "
        "real-world oil market conditions and is commonly used to represent international "
        "oil prices."
    )

    oil_price_input = st.sidebar.number_input(
        "Brent price",
        min_value=0.0,
        value=DEFAULT_BASELINE_PRICE,
        step=1.0,
        disabled=(oil_source_choice == "Default baseline"),
        help=(
            "Used directly for manual input. For FRED, this value is used only as a fallback "
            "if the latest Brent price cannot be retrieved."
        ),
    )

    if oil_source_choice == "Default baseline":
        starting_oil_price = DEFAULT_BASELINE_PRICE
        oil_price_date = "Fixed baseline"
        oil_source = f"Default baseline (${DEFAULT_BASELINE_PRICE:.2f})"
        st.sidebar.caption(
            f"Uses a fixed Brent crude baseline of ${DEFAULT_BASELINE_PRICE:.2f}. "
            "This is useful for consistent comparisons across simulation runs."
        )

    elif oil_source_choice == "Manual input":
        starting_oil_price = oil_price_input
        oil_price_date = "Manual input"
        oil_source = "Manual input"
        st.sidebar.caption(
            "Uses the oil price entered by the user. This is useful for exploring custom scenarios."
        )

    else:
        oil_data = get_fred_oil_price(default_price=oil_price_input)
        starting_oil_price = oil_data["price"]
        oil_price_date = oil_data["date"]
        oil_source = oil_data["source"]
        st.sidebar.caption(
            "Uses the latest Brent crude price from FRED. "
            "If the data cannot be retrieved, the simulation will use the user entered Brent price instead."
        )

    st.sidebar.subheader("Initial state")
    starting_us_pressure = st.sidebar.slider("Starting U.S. pressure", 0.0, 100.0, 10.0, 1.0)
    starting_iran_pressure = st.sidebar.slider("Starting Iran pressure", 0.0, 100.0, 12.0, 1.0)
    starting_regional_risk = st.sidebar.slider("Starting regional risk", 0.0, 100.0, 10.0, 1.0)

    st.sidebar.subheader("Tolerance thresholds")
    us_threshold = st.sidebar.slider("U.S. pressure threshold", 0.0, 100.0, 75.0, 1.0)
    iran_threshold = st.sidebar.slider("Iran pressure threshold", 0.0, 100.0, 60.0, 1.0)

    st.sidebar.caption(
        "Pressure thresholds represent the maximum level of economic and strategic stress "
        "each player can tolerate. The pressure index ranges from 0 to 100.\n\n"
        "- U.S. threshold: When reached, economic and political costs strongly discourage further escalation.\n"
        "- Iran threshold: When reached, economic pressure, sanctions, and instability force de-escalation.\n\n"
        "As pressure approaches these thresholds, the model increasingly favors de-escalation."
    )

    st.sidebar.subheader("Run controls")
    max_rounds = st.sidebar.slider("Maximum rounds", 1, 20, 8, 1)
    random_seed = st.sidebar.number_input(
        "Random seed",
        value=7,
        step=1,
        help="Controls the random number generator used for bounded uncertainty in oil-price shocks, military costs, and pressure changes.",
    )
    st.sidebar.caption(
        "The simulation uses a random number generator to model uncertainty, such as how much oil prices change after "
        "escalation, as well as military costs and pressure changes. The seed determines which random values are used. "
        "Using the same seed will produce the same results every time. Changing the seed produces a different version "
        "of the scenario. The model rules and ranges do not change—only the randomly generated values change."
    )

    with st.sidebar.expander("Advanced model weights", expanded=False):
        st.caption(
            "These values are scenario assumptions, not empirical coefficients. They control how strongly "
            "oil shocks, pressure, and strategic incentives affect the simulation."
        )
        us_oil_weight = st.slider(
            "U.S. oil pressure weight",
            0.0,
            1.0,
            0.30,
            0.05,
            help="How strongly oil-price increases add to the U.S. pressure index.",
        )
        iran_oil_weight = st.slider(
            "Iran oil pressure weight",
            0.0,
            1.0,
            0.10,
            0.05,
            help="How strongly oil-price increases add to Iran's pressure index.",
        )
        pressure_sensitivity = st.slider(
            "Pressure sensitivity in escalation probability",
            0.01,
            0.20,
            0.08,
            0.01,
            help="How strongly accumulated pressure reduces the probability of future escalation.",
        )
        us_base_benefit = st.slider(
            "U.S. base escalation benefit",
            0.0,
            6.0,
            3.0,
            0.25,
            help="Baseline strategic incentive for the U.S. to escalate before pressure penalties are applied.",
        )
        iran_base_benefit = st.slider(
            "Iran base escalation benefit",
            0.0,
            6.0,
            3.5,
            0.25,
            help="Baseline strategic incentive for Iran to escalate before pressure penalties are applied.",
        )
        st.markdown(
            """
            **How to read these values:** higher oil-pressure weights make oil shocks more costly.
            Higher base benefits make escalation more attractive. Higher pressure sensitivity makes players
            back away from escalation sooner as pressure accumulates.
            """
        )

    config = SimulationConfig(
        starting_oil_price=starting_oil_price,
        oil_price_date=oil_price_date,
        starting_us_pressure=starting_us_pressure,
        starting_iran_pressure=starting_iran_pressure,
        starting_regional_risk=starting_regional_risk,
        us_threshold=us_threshold,
        iran_threshold=iran_threshold,
        max_rounds=max_rounds,
        random_seed=int(random_seed),
        us_oil_pressure_weight=us_oil_weight,
        iran_oil_pressure_weight=iran_oil_weight,
        pressure_sensitivity=pressure_sensitivity,
        us_base_benefit=us_base_benefit,
        iran_base_benefit=iran_base_benefit,
    )
    return config, oil_source, mode


def get_manual_actions(max_rounds: int) -> list[tuple[str, str]]:
    actions: list[tuple[str, str]] = []
    st.sidebar.subheader("Manual actions")
    manual_rounds = st.sidebar.slider("Manual rounds", 1, max_rounds, min(5, max_rounds), 1)

    for i in range(1, manual_rounds + 1):
        with st.sidebar.expander(f"Round {i}", expanded=i <= 3):
            us_action = st.selectbox(f"U.S. action R{i}", US_ACTIONS, key=f"us_manual_{i}")
            iran_action = st.selectbox(f"Iran action R{i}", IRAN_ACTIONS, key=f"iran_manual_{i}")
        actions.append((us_action, iran_action))

    return actions


def run_selected_simulation(config: SimulationConfig, mode: str, manual_actions: list[tuple[str, str]] | None):
    sim = IranConflictSimulation(config)
    if mode == "Scripted scenario":
        return sim.run_scripted(actions=DEFAULT_SCRIPTED_ACTIONS, max_rounds=config.max_rounds)
    if mode == "Auto simulation":
        return sim.run_auto(max_rounds=config.max_rounds)
    if mode == "Manual user choices":
        return sim.run_manual(manual_actions or [])
    raise ValueError(f"Unknown mode: {mode}")


config, oil_source, mode = build_config()

st.title("U.S.–Iran Game Theory Simulation Dashboard")
st.caption("Decision-support prototype for exploring escalation, economic pressure, oil-price effects, and strategic tradeoffs.")

manual_actions = get_manual_actions(config.max_rounds) if mode == "Manual user choices" else None

run = run_selected_simulation(config, mode, manual_actions)
df = run.to_dataframe(include_initial_state=True)
summary = run.summary()

# Header metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Starting Brent price", f"${config.starting_oil_price:.2f}")
col2.metric("Oil price date", config.oil_price_date)
col3.metric("Final Brent price", f"${summary['final_oil_price']:.2f}", f"{summary['final_oil_price'] - summary['starting_oil_price']:+.2f}")
col4.metric("Rounds completed", summary["rounds_completed"])

st.info(
    f"Oil source: {oil_source}. This simulation is a scenario exploration tool, not a real-world forecasting model. "
    "Bounded randomness is used to represent uncertainty while keeping outcomes interpretable."
)

overview_tab, simulator_tab, visuals_tab, equilibrium_tab, model_tab, data_tab = st.tabs(
    ["Overview", "Simulation", "Visualizations", "Equilibrium Analysis", "Model Details", "Data / Outputs"]
)

with overview_tab:
    st.header("Project Purpose")
    st.write(
        "This dashboard models the strategic interaction between the United States and Iran as a repeated game. "
        "The United States can Strike or Hold, while Iran can Disrupt or De-escalate. The model connects those "
        "actions to oil-price changes, pressure indices, regional risk, and escalation probabilities."
    )

    st.subheader("State Variables")
    st.markdown(
        """
        - **Oil price**: Brent crude price used as the main economic state variable.
        - **U.S. pressure index**: Simplified proxy for accumulated economic, military, and political strain on the United States.
        - **Iran pressure index**: Simplified proxy for sanctions burden, military vulnerability, economic instability, and regional backlash.
        - **Regional risk index**: Simplified representation of broader instability and potential spillover effects.
        - **Escalation probabilities**: Logistic-style probabilities based on strategic benefit minus accumulated pressure.
        """
    )

    st.subheader("Payoff Matrix")
    payoff_df = pd.DataFrame(
        {
            "Iran Disrupt": [PAYOFF_MATRIX[("Strike", "Disrupt")], PAYOFF_MATRIX[("Hold", "Disrupt")]],
            "Iran De-escalate": [PAYOFF_MATRIX[("Strike", "De-escalate")], PAYOFF_MATRIX[("Hold", "De-escalate")]],
        },
        index=["US Strike", "US Hold"],
    )
    st.dataframe(payoff_df, use_container_width=True)

with simulator_tab:
    st.header("Round-by-Round Summary")
    st.write(
        "This section presents the simulation as a readable narrative sequence. The data table contains the same "
        "information in spreadsheet form, while this view is easier for quickly following what happened round by round."
    )
    st.code(format_simulation_report(df, max_rounds=len(df) - 1), language="text")

    st.subheader("Final State")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("U.S. pressure", f"{summary['final_us_pressure']:.2f}", f"Threshold {config.us_threshold:.0f}")
    c2.metric("Iran pressure", f"{summary['final_iran_pressure']:.2f}", f"Threshold {config.iran_threshold:.0f}")
    c3.metric("Final oil price", f"${summary['final_oil_price']:.2f}")
    c4.metric("Mode", mode)

with visuals_tab:
    st.header("Visualizations")
    st.write("These visuals correspond to the figures planned across Stages 3 and 4.")

    st.subheader("Payoff Matrix Heatmap")
    st.write(
        "This heatmap shows the combined payoff for each pair of strategies. Lower values represent costly or "
        "unstable outcomes, while higher values represent more favorable or stable outcomes."
    )
    st.pyplot(plot_payoff_heatmap())

    st.subheader("Simulation Timeline")
    st.write(
        "This timeline shows the actions selected by each player in every round. It is useful for quickly seeing "
        "whether the interaction is escalating, de-escalating, or alternating between different strategic postures."
    )
    st.pyplot(plot_simulation_timeline(df))

    st.subheader("Oil Price Graph")
    st.write(
        "This graph shows how the simulated Brent crude oil price changes across rounds. In the model, disruption "
        "and escalation tend to increase prices, while de-escalation tends to stabilize or reduce them."
    )
    st.pyplot(plot_oil_price_graph(df))

    st.subheader("Pressure Index Graph")
    st.write(
        "This graph shows accumulated pressure on each player. When a player approaches its threshold, the model "
        "strongly biases that player toward de-escalation."
    )
    st.caption(
        "How it is calculated: pressure starts from the initial values in the sidebar. Each round updates pressure "
        "using the selected actions, oil-price change, payoff result, military-cost ranges, disruption/backlash ranges, "
        "and de-escalation relief ranges. Oil shocks increase pressure using the U.S. and Iran oil-pressure weights."
    )
    st.pyplot(plot_pressure_graph(df, config=config))

    st.subheader("Escalation Probability Graph")
    st.write(
        "This graph shows the probability that each player will escalate in future rounds. Higher pressure lowers "
        "escalation probability, while strategic advantage can increase it."
    )
    st.caption(
        "How it is calculated: the model uses a logistic-style rule: base escalation benefit + payoff effect - "
        "pressure sensitivity × accumulated pressure. If a player reaches its pressure threshold, escalation probability "
        "is strongly reduced."
    )
    st.pyplot(plot_escalation_probability_graph(df))

    st.subheader("Decision Space Visualization")
    st.write(
        "This plot shows the simulation path through pressure space. The x-axis is U.S. pressure and the y-axis is "
        "Iran pressure; each point is a round. It helps show which player is absorbing more pressure and whether the "
        "system is moving toward either player's threshold."
    )
    st.caption(
        "How it is calculated: each point uses the pressure values after a simulation round. The path connects these "
        "points in order, so users can see how action choices, oil shocks, military costs, and regional risk move the "
        "system closer to or farther from each player's threshold."
    )
    st.pyplot(plot_decision_space(df, config=config))


with equilibrium_tab:
    st.header("Static Game-Theory Equilibrium Analysis")
    st.write(
        "This section analyzes the static payoff matrix using Nash equilibrium concepts. "
        "It complements the dynamic simulation, but does not replace it. The simulation adds oil price, "
        "pressure indices, regional risk, and escalation probabilities over repeated rounds."
    )

    equilibrium = compute_equilibrium_analysis()
    st.info(equilibrium.method_note)

    st.subheader("Pure-Strategy Nash Equilibria")
    if equilibrium.pure_equilibria:
        pure_rows = [
            {
                "U.S. action": eq.us_action,
                "Iran action": eq.iran_action,
                "U.S. payoff": eq.us_payoff,
                "Iran payoff": eq.iran_payoff,
            }
            for eq in equilibrium.pure_equilibria
        ]
        st.dataframe(pd.DataFrame(pure_rows), use_container_width=True)
    else:
        st.write("No pure-strategy Nash equilibrium was found for the current payoff matrix.")

    st.subheader("Mixed-Strategy Equilibrium Estimate")
    if equilibrium.mixed_equilibrium:
        c1, c2 = st.columns(2)
        with c1:
            st.write("**U.S. strategy probabilities**")
            st.dataframe(
                pd.DataFrame(
                    equilibrium.mixed_equilibrium.us_strategy.items(),
                    columns=["Action", "Probability"],
                ),
                use_container_width=True,
            )
        with c2:
            st.write("**Iran strategy probabilities**")
            st.dataframe(
                pd.DataFrame(
                    equilibrium.mixed_equilibrium.iran_strategy.items(),
                    columns=["Action", "Probability"],
                ),
                use_container_width=True,
            )
    else:
        st.write("A mixed-strategy estimate was not available for the current payoff structure.")

    st.download_button(
        "Download equilibrium analysis",
        equilibrium.to_text(),
        "equilibrium_analysis.txt",
        "text/plain",
    )

with model_tab:
    st.header("Model Details")

    st.subheader("How State Variables Update")
    st.markdown(
        f"""
        The payoff matrix defines the strategic structure, while the state variables define the evolving environment.
        The current model uses rule-based update functions with bounded randomness.

        **Oil-price update logic:**
        - Iran Disrupts: oil price increases by a random value in `{config.iran_disrupt_oil_range}`.
        - U.S. Strikes: oil price increases by a random value in `{config.us_strike_oil_range}`.
        - Mutual de-escalation: oil price decreases by a random value in `{config.deescalation_oil_drop_range}`.

        **Pressure update logic:**
        - U.S. pressure increases with oil-price shocks using weight `{config.us_oil_pressure_weight}`.
        - Iran pressure increases with oil-price shocks using weight `{config.iran_oil_pressure_weight}`.
        - U.S. Strike increases Iran pressure through military damage.
        - Iran Disrupt increases Iran pressure through backlash and regional risk.
        - De-escalation reduces pressure for both players.
        """
    )

    st.subheader("Escalation Probability Rule")
    st.write(
        "Escalation probability is updated using a logistic-style scoring rule. Higher strategic benefit raises escalation "
        "probability, while higher accumulated pressure lowers it. This is not a trained ML model; it is an interpretable "
        "decision-support approximation."
    )
    st.code(
        "P(escalate) = logistic(base_benefit + payoff_weight * payoff - pressure_sensitivity * pressure)",
        language="text",
    )

    st.subheader("Thresholds")
    st.write(
        f"The U.S. threshold is currently {config.us_threshold:.0f}, while Iran's threshold is {config.iran_threshold:.0f}. "
        "These values are adjustable scenario assumptions. When pressure reaches a threshold, the player becomes strongly "
        "biased toward de-escalation rather than continuing escalation indefinitely."
    )

with data_tab:
    st.header("Data / Outputs")
    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download simulation CSV", csv, "simulation_results.csv", "text/csv")

    report_text = format_simulation_report(df, max_rounds=len(df) - 1)
    st.download_button("Download text output", report_text, "sample_output.txt", "text/plain")
