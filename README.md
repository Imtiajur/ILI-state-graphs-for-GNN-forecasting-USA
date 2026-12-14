# ILI State Graphs for GNN Forecasting (USA)
Fork the notebook on Molab and run all 

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Imtiajur/ILI-state-graphs-for-GNN-forecasting-USA/blob/main/ili_state_graphs.py)

Interactive marimo/molab notebook that builds geographic (nearest-state) and functional (lagged-correlation) graphs between US states from CDC ILINet flu data. Pick a week window and a 1/3/5-week forecast horizon to explore state relations for GNN forecasting.

## What it shows
- **Geographic graph**: each state linked to its 4 nearest states (centroid distance).
- **Functional graph**: for each state, the 3 states whose weekly ILI change best predicts it *h* weeks ahead (directed i → j).
- US map of both graphs, lagged-correlation heatmap, distance vs. correlation plot.
- Focus view for one state (New York by default): its neighbours, its predictors and the states it predicts.
- Downloadable edge list (CSV) for use as `edge_index` / `edge_weight` in a GNN.

## Data
State-level % ILI from CDC ILINet, loaded from the [Delphi Epidata API](https://cmu-delphi.github.io/delphi-epidata/) (2015 onward). Contiguous 48 states + DC.

## Run
Click the **Open in molab** badge, or run locally:
```bash
pip install marimo numpy pandas plotly
marimo edit ili_state_graphs.py
```
<p align="center">
  <a href="https://molab.marimo.io/github/Imtiajur/ILI-state-graphs-for-GNN-forecasting-USA/blob/main/ili_state_graphs.py">
    <img src="https://marimo.io/molab-shield.svg" alt="Open in molab" height="100">
  </a>
</p>
<p align="center"><b>▶ Click to open and run the notebook in molab</b><br>
(choose <b>Preview ▾ → Server</b> and sign in to run it)</p>
## Example output

> These figures use **synthetic data** (fake flu waves spreading from Texas), only to show what the notebook produces. Run the notebook in molab to get the real CDC ILINet results.

**Geographic vs functional graph** – blue = 4 nearest states, red = state *i* predicts state *j* one week ahead; darker dots lead more states.

<img src="example_map.png" width="800">

**New York and its related states** – blue = neighbours, red = states that predict New York.

<img src="example_newyork.png" width="800">

**Lagged correlation heatmap** – states ordered west → east.

<img src="example_heatmap.png" width="600">

**Does the relation weaken with distance?**

<img src="example_distance.png" width="600">
