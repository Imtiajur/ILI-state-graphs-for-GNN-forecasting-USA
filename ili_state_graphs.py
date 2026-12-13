# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo", "numpy", "pandas", "plotly"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import json
    import urllib.request
    import datetime as dt

    return dt, go, json, mo, np, pd, urllib


@app.cell
def _(mo):
    mo.md("""
    # ILI state graphs for GNN forecasting (USA)

    This notebook goes step by step:

    0. Imports
    1. Settings and state locations
    2. Load weekly ILI data for every state
    3. Look at the raw data
    4. Choose the **week window** and **forecast horizon**
    5. Build the **geographic graph** (who is near whom)
    6. Build the **functional graph** (who predicts whom *h* weeks ahead)
    7. Draw both graphs on a US map
    8. Compare the two graphs
    9. Export the edges for your GNN
    10. Focus on New York and its related states
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Step 1 - Settings and state locations
    Each state is one **node**. We store its name and the latitude/longitude of its centre,
    which we need for distances and for the map.
    """)


@app.cell
def _():
    K_GEO = 4   # geographic graph: each state linked to its 4 nearest states
    K_FUNC = 3  # functional graph: each state gets its 3 best "predictor" states

    # code: (name, latitude, longitude) of the state centre
    # Contiguous 48 states + DC. Alaska and Hawaii are left out: they are
    # geographically isolated and have no land neighbours.
    STATES = {
        "AL": ("Alabama", 32.8, -86.8),
        "AZ": ("Arizona", 34.2, -111.7), "AR": ("Arkansas", 34.9, -92.4),
        "CA": ("California", 37.2, -119.5), "CO": ("Colorado", 39.0, -105.5),
        "CT": ("Connecticut", 41.6, -72.7), "DE": ("Delaware", 39.0, -75.5),
        "DC": ("District of Columbia", 38.9, -77.0), "FL": ("Florida", 28.6, -82.4),
        "GA": ("Georgia", 32.7, -83.4),
        "ID": ("Idaho", 44.4, -114.6), "IL": ("Illinois", 40.0, -89.2),
        "IN": ("Indiana", 39.9, -86.3), "IA": ("Iowa", 42.1, -93.5),
        "KS": ("Kansas", 38.5, -98.4), "KY": ("Kentucky", 37.5, -85.3),
        "LA": ("Louisiana", 31.1, -92.0), "ME": ("Maine", 45.4, -69.2),
        "MD": ("Maryland", 39.0, -76.8), "MA": ("Massachusetts", 42.3, -71.8),
        "MI": ("Michigan", 44.3, -85.4), "MN": ("Minnesota", 46.3, -94.3),
        "MS": ("Mississippi", 32.7, -89.7), "MO": ("Missouri", 38.4, -92.5),
        "MT": ("Montana", 47.0, -109.6), "NE": ("Nebraska", 41.5, -99.8),
        "NV": ("Nevada", 39.3, -116.6), "NH": ("New Hampshire", 43.7, -71.6),
        "NJ": ("New Jersey", 40.2, -74.7), "NM": ("New Mexico", 34.4, -106.1),
        "NY": ("New York", 42.9, -75.5), "NC": ("North Carolina", 35.6, -79.4),
        "ND": ("North Dakota", 47.5, -100.5), "OH": ("Ohio", 40.3, -82.8),
        "OK": ("Oklahoma", 35.6, -97.5), "OR": ("Oregon", 43.9, -120.6),
        "PA": ("Pennsylvania", 40.9, -77.8), "RI": ("Rhode Island", 41.7, -71.5),
        "SC": ("South Carolina", 33.9, -80.9), "SD": ("South Dakota", 44.4, -100.2),
        "TN": ("Tennessee", 35.9, -86.4), "TX": ("Texas", 31.5, -99.3),
        "UT": ("Utah", 39.3, -111.7), "VT": ("Vermont", 44.1, -72.7),
        "VA": ("Virginia", 37.5, -78.9), "WA": ("Washington", 47.4, -120.5),
        "WV": ("West Virginia", 38.6, -80.6), "WI": ("Wisconsin", 44.6, -89.9),
        "WY": ("Wyoming", 43.0, -107.5),
    }
    return K_FUNC, K_GEO, STATES


@app.cell
def _(mo):
    mo.md("""
    ## Step 2 - Load weekly ILI data
    We download state-level **% ILI** (CDC ILINet) from the Delphi Epidata API, from 2015 on.
    Result: a table with one row per week and one column per state.
    If the API cannot be reached, a synthetic dataset is used so the notebook still runs.
    """)


@app.cell
def _(dt, pd):
    def epiweek_to_date(ew):
        """Convert a CDC epiweek like 202405 to the Saturday that ends that week."""
        year, week = divmod(int(ew), 100)
        jan4 = dt.date(year, 1, 4)
        first_sunday = jan4 - dt.timedelta(days=(jan4.weekday() + 1) % 7)
        return pd.Timestamp(first_sunday + dt.timedelta(weeks=week - 1, days=6))

    return (epiweek_to_date,)


@app.cell
def _(dt, epiweek_to_date, json, pd, urllib):
    def fetch_ilinet(codes, first="201540"):
        """Download % ILI for the given states from the Delphi Epidata API."""
        last = f"{dt.date.today().year}53"
        rows = []
        for k in range(0, len(codes), 5):  # 5 states per request (API row limit)
            regions = ",".join(c.lower() for c in codes[k : k + 5])
            url = ("https://api.delphi.cmu.edu/epidata/fluview/"
                   f"?regions={regions}&epiweeks={first}-{last}")
            with urllib.request.urlopen(url, timeout=30) as r:
                rows += json.load(r).get("epidata") or []

        df = pd.DataFrame(rows)
        df["value"] = pd.to_numeric(df["ili"], errors="coerce")
        df["date"] = df["epiweek"].map(epiweek_to_date)
        df["state"] = df["region"].str.upper()

        table = df.pivot_table(index="date", columns="state", values="value").sort_index()
        table = table.loc[:, table.notna().mean() > 0.8]  # drop states with little data
        return table.interpolate(limit_direction="both")  # fill small gaps

    return (fetch_ilinet,)


@app.cell
def _(STATES, np, pd):
    def synthetic_ili(codes, n_weeks=520):
        """Fake seasonal flu waves that start in Texas and spread outward (offline backup)."""
        rng = np.random.default_rng(0)
        dates = pd.date_range("2015-10-10", periods=n_weeks, freq="7D")
        t = np.arange(n_weeks)[:, None]
        lat = np.radians([STATES[c][1] for c in codes])
        lon = np.radians([STATES[c][2] for c in codes])
        lat0, lon0 = np.radians(31.5), np.radians(-99.3)
        km = 6371 * np.arccos(np.clip(
            np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(lat0) * np.cos(lon - lon0), -1, 1))
        delay = km / 700.0  # farther states peak later (weeks)
        x = np.ones((n_weeks, len(codes)))
        for season in range(n_weeks // 52 + 1):
            peak = 52 * season + 18 + rng.normal(0, 2) + delay
            x += rng.uniform(3, 7) * np.exp(-(((t - peak) / 4.0) ** 2))
        x += rng.normal(0, 0.25, x.shape)
        return pd.DataFrame(np.clip(x, 0, None), index=dates, columns=codes)

    return (synthetic_ili,)


@app.cell
def _(STATES, fetch_ilinet, synthetic_ili):
    try:
        ili = fetch_ilinet(list(STATES))
        data_source = f"CDC ILINet via Delphi Epidata - {ili.shape[1]} states, {len(ili)} weeks"
    except Exception as e:
        ili = synthetic_ili(list(STATES))
        data_source = f"⚠️ SYNTHETIC data (Delphi API not reachable: {type(e).__name__})"
    return data_source, ili


@app.cell
def _(mo):
    mo.md("""
    ## Step 3 - Look at the raw data
    Every line is one state. Flu seasons peak in winter; the question is which states
    rise **first** and which **follow**.
    """)


@app.cell
def _(data_source, go, ili, mo):
    _fig = go.Figure([go.Scatter(x=ili.index, y=ili[s], name=s, mode="lines",
                                 line=dict(width=1)) for s in ili.columns])
    _fig.update_layout(height=350, yaxis_title="% ILI", showlegend=False,
                       margin=dict(t=20, b=20))
    mo.vstack([mo.md(f"**Data:** {data_source}"), _fig])


@app.cell
def _(mo):
    mo.md("""
    ## Step 4 - Choose the week window and forecast horizon
    - **Week window**: the weeks used to measure relations between states.
    - **Horizon h**: how many weeks ahead we want to forecast (1, 3 or 5).
    """)


@app.cell
def _(ili, mo):
    _n = len(ili)
    window = mo.ui.range_slider(start=0, stop=_n - 1, step=1,
                                value=[max(0, _n - 53), _n - 1],
                                label="Week window", full_width=True, show_value=False)
    horizon = mo.ui.radio(options={"1 week": 1, "3 weeks": 3, "5 weeks": 5},
                          value="1 week", label="Forecast horizon", inline=True)
    return horizon, window


@app.cell
def _(horizon, ili, mo, window):
    start, end = window.value
    h = horizon.value
    mo.vstack([
        window,
        mo.md(f"Window: **{ili.index[start]:%Y-%m-%d} → {ili.index[end]:%Y-%m-%d}** "
              f"({end - start + 1} weeks)"),
        horizon,
    ])
    return end, h, start


@app.cell
def _(mo):
    mo.md("""
    ## Step 5 - Geographic graph
    Distance between every pair of state centres (great-circle km).
    Each state is linked to its `K_GEO` nearest states. Edges are undirected.
    """)


@app.cell
def _(K_GEO, STATES, ili, np):
    states = list(ili.columns)
    N = len(states)
    LAT = np.array([STATES[s][1] for s in states])
    LON = np.array([STATES[s][2] for s in states])

    # 5a. distance matrix (haversine formula)
    _la, _lo = np.radians(LAT), np.radians(LON)
    _a = (np.sin((_la[:, None] - _la[None, :]) / 2) ** 2
          + np.cos(_la[:, None]) * np.cos(_la[None, :])
          * np.sin((_lo[:, None] - _lo[None, :]) / 2) ** 2)
    DIST_KM = 2 * 6371 * np.arcsin(np.sqrt(_a))

    # 5b. k nearest neighbours -> adjacency matrix
    _D = DIST_KM + np.diag(np.full(N, np.inf))  # a state is not its own neighbour
    A_geo = np.zeros((N, N))
    for _j in range(N):
        A_geo[np.argsort(_D[:, _j])[:K_GEO], _j] = 1
    A_geo = np.maximum(A_geo, A_geo.T)  # make it symmetric
    return A_geo, DIST_KM, LAT, LON, N, states


@app.cell
def _(mo):
    mo.md(r"""
    ## Step 6 - Functional graph (depends on window and horizon)
    1. Take the weeks inside the window.
    2. Use the **weekly change** in ILI (removes the shared seasonal shape).
    3. For every pair compute the lagged correlation
       $F[i,j] = \text{corr}(\Delta x_i(t),\ \Delta x_j(t+h))$ → *state i leads state j by h weeks*.
    4. For each state *j*, keep the `K_FUNC` states *i* with the highest positive $F[i,j]$.
       Edges are directed **i → j**, like incoming messages in a GNN layer.
    """)


@app.cell
def _(K_FUNC, N, end, h, ili, mo, np, start):
    # 6.1 data inside the window
    X = ili.iloc[start : end + 1].to_numpy()
    mo.stop(len(X) < h + 5,
            mo.callout(mo.md(f"Window too short: choose at least {h + 5} weeks."), kind="warn"))

    # 6.2 weekly change
    dX = np.diff(X, axis=0)

    # 6.3 lagged correlation: past of i vs future (t+h) of j
    past, future = dX[:-h], dX[h:]
    zp = (past - past.mean(0)) / (past.std(0) + 1e-9)
    zf = (future - future.mean(0)) / (future.std(0) + 1e-9)
    F = zp.T @ zf / len(zp)

    # 6.4 keep the top K_FUNC sources for each target
    _Fm = F.copy()
    np.fill_diagonal(_Fm, -np.inf)
    A_func = np.zeros((N, N))
    for _j in range(N):
        for _i in np.argsort(_Fm[:, _j])[::-1][:K_FUNC]:
            if F[_i, _j] > 0:
                A_func[_i, _j] = F[_i, _j]

    lead_score = A_func.sum(1)  # how strongly a state "feeds" other states
    return A_func, F, lead_score


@app.cell
def _(mo):
    mo.md("""
    ## Step 7 - The graphs on a US map
    Dots = states. **Blue lines** = geographic neighbours. **Red lines** = functional links
    (one state's ILI change predicts the other's *h* weeks later).
    Dot colour = *lead score* (darker = this state predicts many others).
    """)


@app.cell
def _(LAT, LON, go, np, states):
    def edge_lines(A, color, name, width):
        """Turn an adjacency matrix into map lines."""
        pairs = zip(*np.nonzero(np.triu(A) if (A == A.T).all() else A))
        lons, lats = [], []
        for i, j in pairs:
            lons += [LON[i], LON[j], None]
            lats += [LAT[i], LAT[j], None]
        return go.Scattergeo(lon=lons, lat=lats, mode="lines", name=name,
                             line=dict(color=color, width=width), hoverinfo="skip")

    def state_dots(values, title):
        return go.Scattergeo(
            lon=LON, lat=LAT, text=states, mode="markers+text",
            textposition="top center", textfont=dict(size=9), name="states",
            marker=dict(size=9, color=values, colorscale="YlOrRd", showscale=True,
                        colorbar=dict(title=title, len=0.6),
                        line=dict(width=0.5, color="#333")),
            hovertemplate="%{text}<extra></extra>")

    def us_map(traces, title):
        fig = go.Figure(traces)
        fig.update_layout(title=title, height=480, margin=dict(l=0, r=0, t=40, b=0),
                          geo=dict(scope="usa", projection_type="albers usa"),
                          legend=dict(orientation="h"))
        return fig

    return edge_lines, state_dots, us_map


@app.cell
def _(A_func, A_geo, edge_lines, h, lead_score, mo, state_dots, us_map):
    _overlay = us_map([edge_lines(A_geo, "rgba(76,120,168,0.35)", "geographic", 3),
                       edge_lines(A_func, "#E45756", "functional", 1.2),
                       state_dots(lead_score, "lead score")],
                      f"Overlay (h = {h}): blue = geographic, red = functional")
    _geo = us_map([edge_lines(A_geo, "#4C78A8", "geographic", 1.5),
                   state_dots(A_geo.sum(1), "neighbours")],
                  "Geographic graph")
    _func = us_map([edge_lines(A_func, "#E45756", "functional (i → j)", 1.5),
                    state_dots(lead_score, "lead score")],
                   f"Functional graph: who predicts whom {h} week(s) ahead")
    mo.ui.tabs({"Overlay": _overlay, "Geographic": _geo, "Functional": _func})


@app.cell
def _(mo):
    mo.md("""
    ## Step 8 - Compare geographic vs functional relations
    - **Overlap**: share of functional links that connect geographic neighbours.
    - **Spearman ρ**: negative = closer states are more strongly related.
    - The heatmap orders states west → east, so regional blocks become visible.
    """)


@app.cell
def _(A_func, A_geo, DIST_KM, F, N, h, mo, np):
    _fe = A_func > 0
    overlap = (_fe & (A_geo > 0)).sum() / max(_fe.sum(), 1)

    _iu = np.triu_indices(N, 1)
    _rank = lambda v: np.argsort(np.argsort(v))
    rho = np.corrcoef(_rank(DIST_KM[_iu]), _rank(((F + F.T) / 2)[_iu]))[0, 1]

    mo.hstack([
        mo.stat(value=f"{h} wk", label="Horizon"),
        mo.stat(value=f"{overlap:.0%}", label="Functional links that are also geographic"),
        mo.stat(value=f"{rho:+.2f}", label="Spearman ρ: distance vs lagged corr."),
        mo.stat(value=str(N), label="States"),
    ], justify="space-around")


@app.cell
def _(A_geo, DIST_KM, F, LON, N, go, h, mo, np, states):
    # 8a. heatmap of lagged correlations
    _o = np.argsort(LON)
    _lab = [states[k] for k in _o]
    _Fd = F.copy()
    np.fill_diagonal(_Fd, np.nan)
    _heat = go.Figure(go.Heatmap(z=_Fd[np.ix_(_o, _o)], x=_lab, y=_lab,
                                 colorscale="RdBu_r", zmid=0, colorbar=dict(title="corr")))
    _heat.update_layout(title=f"Lagged correlation: row leads column by {h} week(s)",
                        height=560, margin=dict(t=50),
                        xaxis=dict(tickfont=dict(size=8)),
                        yaxis=dict(tickfont=dict(size=8), autorange="reversed"))

    # 8b. distance vs correlation for every pair of states
    _iu = np.triu_indices(N, 1)
    _nb = A_geo[_iu] > 0
    _fs = ((F + F.T) / 2)[_iu]
    _names = np.array([f"{states[i]}–{states[j]}" for i, j in zip(*_iu)])
    _sc = go.Figure([
        go.Scatter(x=DIST_KM[_iu][~_nb], y=_fs[~_nb], mode="markers", text=_names[~_nb],
                   name="not neighbours", marker=dict(size=4, color="#BBBBBB")),
        go.Scatter(x=DIST_KM[_iu][_nb], y=_fs[_nb], mode="markers", text=_names[_nb],
                   name="geographic neighbours", marker=dict(size=6, color="#4C78A8")),
    ])
    _sc.update_layout(title="Does the relation get weaker with distance?", height=420,
                      xaxis_title="distance between states (km)",
                      yaxis_title=f"lagged correlation (h = {h})")
    mo.vstack([_heat, _sc])


@app.cell
def _(mo):
    mo.md("""
    ## Step 9 - Edge list for your GNN
    Strongest lead → follow pairs, and a CSV with both graphs
    (`source, target, type, weight`) you can load as `edge_index` / `edge_weight`.
    """)


@app.cell
def _(A_func, A_geo, DIST_KM, F, end, h, mo, np, pd, start, states):
    _rows = []
    for _i, _j in zip(*np.nonzero(A_func)):
        _rows.append(dict(source=states[_i], target=states[_j], type="functional",
                          weight=round(F[_i, _j], 3), dist_km=round(DIST_KM[_i, _j]),
                          also_geographic=bool(A_geo[_i, _j])))
    for _i, _j in zip(*np.nonzero(A_geo)):
        _rows.append(dict(source=states[_i], target=states[_j], type="geographic",
                          weight=1.0, dist_km=round(DIST_KM[_i, _j]), also_geographic=True))
    edges = pd.DataFrame(_rows)

    _top = (edges[edges.type == "functional"]
            .sort_values("weight", ascending=False).head(15).reset_index(drop=True))
    mo.vstack([
        mo.ui.table(_top, selection=None),
        mo.download(data=edges.to_csv(index=False).encode(),
                    filename=f"ili_edges_w{start}-{end}_h{h}.csv",
                    label="Download edge list (CSV)"),
    ])


@app.cell
def _(mo):
    mo.md("""
    ## Step 10 - New York and its related states
    - **Blue** = geographic neighbours of New York.
    - **Red** = states that *predict* New York *h* weeks ahead (incoming edges, i → NY).
    - **Green** = states that New York *predicts* *h* weeks ahead (outgoing edges, NY → j).

    Change the state below to look at any other state.
    """)


@app.cell
def _(mo, states):
    focus = mo.ui.dropdown(options=sorted(states),
                           value="NY" if "NY" in states else sorted(states)[0],
                           label="State")
    focus
    return (focus,)


@app.cell
def _(A_func, A_geo, DIST_KM, F, LAT, LON, focus, go, h, mo, np, pd, states):
    _k = states.index(focus.value)
    _geo_nb = [i for i in np.nonzero(A_geo[:, _k])[0]]
    _in = [i for i in np.nonzero(A_func[:, _k])[0]]   # i -> focus
    _out = [j for j in np.nonzero(A_func[_k, :])[0]]  # focus -> j

    def _lines(idx, color, name, width):
        lons, lats = [], []
        for i in idx:
            lons += [LON[_k], LON[i], None]
            lats += [LAT[_k], LAT[i], None]
        return go.Scattergeo(lon=lons, lat=lats, mode="lines", name=name,
                             line=dict(color=color, width=width), hoverinfo="skip")

    _related = set(_geo_nb) | set(_in) | set(_out)
    _col = ["#D62728" if i == _k else ("#FFB000" if i in _related else "#DDDDDD")
            for i in range(len(states))]
    _size = [16 if i == _k else (11 if i in _related else 6) for i in range(len(states))]
    _dots = go.Scattergeo(lon=LON, lat=LAT, text=states, mode="markers+text",
                          textposition="top center", textfont=dict(size=9),
                          marker=dict(size=_size, color=_col, line=dict(width=0.5, color="#333")),
                          name="states", hovertemplate="%{text}<extra></extra>")

    _fig = go.Figure([
        _lines(_geo_nb, "rgba(76,120,168,0.5)", "geographic neighbour", 4),
        _lines(_in, "#E45756", f"predicts {focus.value} (in)", 2),
        _lines(_out, "#2CA02C", f"{focus.value} predicts (out)", 2),
        _dots,
    ])
    _fig.update_layout(title=f"{focus.value}: geographic and functional connections (h = {h})",
                       height=480, margin=dict(l=0, r=0, t=40, b=0),
                       geo=dict(scope="usa", projection_type="albers usa"),
                       legend=dict(orientation="h"))

    # Table: every other state with its relation to the focus state
    _tab = pd.DataFrame({
        "state": states,
        "dist_km": DIST_KM[:, _k].round(),
        f"corr: state → {focus.value}": F[:, _k].round(3),
        f"corr: {focus.value} → state": F[_k, :].round(3),
        "geographic neighbour": A_geo[:, _k] > 0,
        f"edge in (→{focus.value})": A_func[:, _k] > 0,
        f"edge out ({focus.value}→)": A_func[_k, :] > 0,
    }).drop(index=_k).sort_values(f"corr: state → {focus.value}", ascending=False)

    focus_in = _in
    mo.vstack([_fig, mo.ui.table(_tab.reset_index(drop=True), selection=None, page_size=10)])
    return (focus_in,)


@app.cell
def _(end, focus, focus_in, go, h, ili, mo, pd, start, states):
    # Check by eye: shift each predictor h weeks forward; if it leads,
    # its curve should line up with the focus state's curve.
    _w = ili.iloc[start : end + 1]
    _z = (_w - _w.mean()) / (_w.std() + 1e-9)
    _traces = [go.Scatter(x=_z.index, y=_z[focus.value], name=focus.value,
                          line=dict(color="black", width=3))]
    for _i in focus_in:
        _s = states[_i]
        _traces.append(go.Scatter(x=_z.index + pd.Timedelta(weeks=h),
                                  y=_z[_s], name=f"{_s} (shifted +{h} wk)",
                                  line=dict(width=1.5, dash="dot")))
    _fig = go.Figure(_traces)
    _fig.update_layout(title=f"{focus.value} vs its predictor states, shifted forward {h} week(s)",
                       height=380, yaxis_title="standardised % ILI", margin=dict(t=50))
    mo.vstack([
        mo.md("If a predictor really leads, its dotted curve (moved forward by *h* weeks) "
              f"should line up with {focus.value}'s black curve."),
        _fig,
    ])


if __name__ == "__main__":
    app.run()
