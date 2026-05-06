# U.S.-Iran Game Theory Simulation Prototype

Stage 5 backend upgrade for an Applied Game Theory final project.

The simulation models U.S.-Iran strategic interaction as a repeated game with:

- static payoff matrix
- dynamic state variables
- controlled randomness
- pressure thresholds
- logistic-style escalation probabilities
- scripted, auto, and manual simulation modes
- report-ready visualizations
- optional static payoff-matrix equilibrium analysis with pygambit/fallback solver

## Files

- `config.py` stores payoff matrix, thresholds, scripted demo sequence, and model parameters.
- `oil_data.py` optionally fetches Brent crude oil price from FRED.
- `simulation.py` contains the simulation engine.
- `gambit_analysis.py` computes pure and mixed Nash equilibrium information for the static payoff matrix.
- `reporting.py` formats terminal/report output.
- `visualizations.py` creates report figures.
- `run_simulation.py` runs the model and saves outputs.
- `outputs/` contains generated results.

## Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Streamlit app:

```bash prompt:
streamlit run app.py
```

## Run the controlled scripted scenario

```bash
python run_simulation.py
```

## Run automatic probabilistic simulation (auto is the default mode if no mode is selected)

```bash
python run_simulation.py --mode auto
```

## Run manual scenario

```bash
python run_simulation.py --mode manual --actions "Strike:Disrupt,Hold:De-escalate,Hold:De-escalate"
```

## Use manual starting oil price

```bash
python run_simulation.py --oil-price 92
```

## Use FRED Brent crude oil price

Open `oil_data.py`, replace `YOUR_FRED_API_KEY_HERE` with your API key, then run:

```bash
python run_simulation.py --use-fred
```

## Outputs

The script generates:

- `outputs/simulation_results.csv`
- `outputs/sample_output.txt`
- `outputs/run_summary.txt`
- `outputs/equilibrium_analysis.txt`
- `outputs/oil_price_graph.png`
- `outputs/pressure_index_graph.png`
- `outputs/payoff_heatmap.png`
- `outputs/escalation_probability_graph.png`

## Equilibrium analysis

The project includes `gambit_analysis.py`. It checks whether `pygambit` is installed, but also includes a direct 2x2 fallback solver so the project still runs if pygambit is unavailable. The equilibrium analysis is for the static payoff matrix only; the dynamic simulation remains in `simulation.py`.
