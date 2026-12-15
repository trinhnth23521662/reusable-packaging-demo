import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

PALETTE = [[31, 119, 180], [255, 127, 14], [44, 160, 44], [148, 103, 189], [140, 86, 75], [227, 119, 194],
           [127, 127, 127], [188, 189, 34], [23, 190, 207], [214, 39, 40]]


def default_data_dir():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/main_s42")
    args, _ = ap.parse_known_args()
    return args.data


# ----------------------------------------------------------------------------------------------
# Loading (cached)
# ----------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_points(data_dir):
    pts = pd.read_csv(Path(data_dir) / "points.csv")
    depot = pts[pts.point_id == "DEPOT"]
    cust = pts[pts.point_id != "DEPOT"].reset_index(drop=True)
    if len(depot):
        depot_xy = (float(depot.iloc[0]["lon"]), float(depot.iloc[0]["lat"]))
    else:
        depot_xy = (float(cust["lon"].mean()), float(cust["lat"].mean()))
    return cust, depot_xy


@st.cache_data(show_spinner=False)
def discover_runs(data_dir):
    rows = []
    for f in sorted(Path(data_dir).glob("t3_6_*_daily.csv")):
        tag = f.name[len("t3_6_"):-len("_daily.csv")]
        if not (Path(data_dir) / f"t3_6_{tag}_routes.csv").exists():
            continue
        cfg_path = Path(data_dir) / f"t3_6_{tag}_config.json"
        cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
        solver = cfg.get("solver", "ortools")
        rows.append({
            "tag": tag,
            "source": cfg.get("demand_source", tag.split("_")[0]),
            "scenario": f"demand x{cfg.get('demand_scale', 1.0):g} / delivery x{cfg.get('delivery_scale', 1.0):g}",
            "solver": "OR-Tools" if solver == "ortools" else solver,
            "time_limit": cfg.get("time_limit", np.nan),
            "demand_scale": cfg.get("demand_scale", 1.0),
            "round": cfg.get("round", "round"),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_run(data_dir, tag):
    daily = pd.read_csv(Path(data_dir) / f"t3_6_{tag}_daily.csv")
    routes = pd.read_csv(Path(data_dir) / f"t3_6_{tag}_routes.csv")
    return daily, routes


@st.cache_data(show_spinner=False)
def load_demand(data_dir, source):
    """Return (actual, forecast) test-day x point DataFrames (unscaled), same logic as t3_6_rolling_horizon.py."""
    d = Path(data_dir)
    cust, _ = load_points(data_dir)
    ids = cust.point_id.tolist()
    feat = pd.read_csv(d / "features.csv", parse_dates=["date"])
    test = feat[feat.split == "test"]
    actual = test.pivot(index="date", columns="point_id", values="y")[ids]
    if source == "oracle":
        fc = actual.copy()
    elif source == "seasonal_naive":
        fc = test.pivot(index="date", columns="point_id", values="lag_7")[ids]
    elif source == "fixed_mean":
        mean = feat[feat.split == "train"].groupby("point_id")["y"].mean()[ids]
        fc = pd.DataFrame(np.tile(mean.to_numpy(), (len(actual), 1)), index=actual.index, columns=ids)
    else:
        pr = pd.read_csv(d / "t3_3_preds.csv", parse_dates=["date"])
        pr = pr[pr.model == f"{source}_t3_3"]
        fc = pr.pivot(index="date", columns="point_id", values="y_hat")[ids].reindex(actual.index)
    actual.index = actual.index.strftime("%Y-%m-%d")
    fc.index = fc.index.strftime("%Y-%m-%d")
    return actual, fc


# ----------------------------------------------------------------------------------------------
# Configuration picker (scenario x demand source x solver -> run tag)
# ----------------------------------------------------------------------------------------------
def pick_config(runs, key, title, default_idx=0):
    st.sidebar.markdown(f"**{title}**")
    scen = st.sidebar.selectbox("Scenario", sorted(runs.scenario.unique()), index=min(default_idx, runs.scenario.nunique() - 1),
                                key=f"{key}_scen")
    sub = runs[runs.scenario == scen]
    src = st.sidebar.selectbox("Demand source", sorted(sub.source.unique()), key=f"{key}_src")
    sub = sub[sub.source == src]
    sol = st.sidebar.selectbox("Solver", sorted(sub.solver.unique()), key=f"{key}_sol")
    sub = sub[sub.solver == sol].iloc[0]
    return sub


# ----------------------------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------------------------
def route_paths(routes_day, cust, depot_xy):
    xy = {r.point_id: (float(r.lon), float(r.lat)) for r in cust.itertuples()}
    paths = []
    for i, r in enumerate(routes_day.itertuples()):
        dseq = [] if pd.isna(r.delivery_seq) else str(r.delivery_seq).split()
        pseq = [] if pd.isna(r.pickup_seq) else str(r.pickup_seq).split()
        nodes = [depot_xy] + [xy[p] for p in dseq + pseq if p in xy] + [depot_xy]
        paths.append({"path": [list(n) for n in nodes], "color": PALETTE[i % len(PALETTE)],
                      "name": f"route {r.route_id}: {r.distance_km:.1f} km"})
    return paths


def draw_map(cust, depot_xy, routes_day, forecast_day, height=520):
    pts = cust.copy()
    pts["forecast"] = forecast_day.reindex(pts.point_id).to_numpy()
    pts["radius"] = 60 + 40 * np.sqrt(np.clip(pts["forecast"].fillna(0), 0, None))
    layers = [
        pdk.Layer("PathLayer", data=route_paths(routes_day, cust, depot_xy), get_path="path", get_color="color",
                  width_min_pixels=2, get_width=3, pickable=True),
        pdk.Layer("ScatterplotLayer", data=pts, get_position=["lon", "lat"], get_radius="radius",
                  get_fill_color=[60, 60, 60, 160], pickable=True),
        pdk.Layer("ScatterplotLayer", data=pd.DataFrame([{"lon": depot_xy[0], "lat": depot_xy[1]}]),
                  get_position=["lon", "lat"], get_radius=220, get_fill_color=[214, 39, 40, 255]),
    ]
    view = pdk.data_utils.compute_view(pd.DataFrame(pts[["lon", "lat"]]).values.tolist() + [list(depot_xy)])
    tip = {"html": "<b>{point_id}</b><br/>forecast: {forecast}<br/>zone: {zone}<br/>{name}"}
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, tooltip=tip, height=height))


def kpis(daily_row):
    c = st.columns(5)
    c[0].metric("Vehicles", int(daily_row["n_vehicles"]) if pd.notna(daily_row["n_vehicles"]) else "-")
    c[1].metric("Distance (km)", f"{daily_row['distance_km']:.1f}" if pd.notna(daily_row["distance_km"]) else "-")
    c[2].metric("Planned / actual pickup", f"{int(daily_row['planned_pickup'])} / {int(daily_row['actual_pickup'])}")
    c[3].metric("Uncollected totes", int(daily_row["unserved"]))
    c[4].metric("Solve time (s)", f"{daily_row['solve_time_s']:.1f}")


def summarize(daily, label):
    ok = daily[daily["valid"]]
    coll, req = daily["collected"].sum(), daily["actual_pickup"].sum()
    return {
        "configuration": label, "days": len(daily),
        "mean vehicles": ok["n_vehicles"].mean(), "total distance (km)": ok["distance_km"].sum(),
        "uncollected totes": int(daily["unserved"].sum()), "responsiveness": coll / req if req else np.nan,
        "km per collected tote": ok["distance_km"].sum() / max(ok["collected"].sum(), 1),
        "mean solve time (s)": daily["solve_time_s"].mean(),
    }


# ----------------------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="IS254 - Demand forecasting and routing demo", layout="wide")
    st.title("Reusable-packaging collection: demand forecast + VRPB routing")
    st.caption("Simulated data. Routes are planned from the forecast of the day and replayed on the actual demand.")

    data_dir = st.sidebar.text_input("Data folder", default_data_dir())
    try:
        cust, depot_xy = load_points(data_dir)
        runs = discover_runs(data_dir)
    except Exception as e:  # noqa: BLE001
        st.error(f"Cannot read data from '{data_dir}': {e}")
        st.stop()
    if runs.empty:
        st.warning("No run found (t3_6_<tag>_daily.csv, _routes.csv). Run t3_6_rolling_horizon.py first.")
        st.stop()

    a = pick_config(runs, "A", "Configuration A", 0)
    st.sidebar.divider()
    b = pick_config(runs, "B", "Configuration B", 1)
    daily_a, routes_a = load_run(data_dir, a.tag)
    daily_b, routes_b = load_run(data_dir, b.tag)

    dates = sorted(set(daily_a.date) & set(daily_b.date))
    if not dates:
        st.error("The two configurations have no common day.")
        st.stop()
    st.sidebar.divider()
    day = st.sidebar.select_slider("Day", options=dates, value=dates[0])

    tab_map, tab_fc, tab_cmp = st.tabs(["Map and routes", "Demand forecast", "Metrics comparison"])

    with tab_map:
        cols = st.columns(2)
        for col, cfg, daily, routes, name in ((cols[0], a, daily_a, routes_a, "A"), (cols[1], b, daily_b, routes_b, "B")):
            with col:
                st.subheader(f"Configuration {name}")
                st.caption(f"{cfg.scenario} | demand: {cfg.source} | solver: {cfg.solver} | {cfg.time_limit:g}s per day")
                row = daily[daily.date == day].iloc[0]
                kpis(row)
                actual, fc = load_demand(data_dir, cfg.source)
                fc_day = fc.loc[day] * cfg.demand_scale
                draw_map(cust, depot_xy, routes[routes.date == day], fc_day)
                with st.expander("Routes of the day"):
                    st.dataframe(routes[routes.date == day].drop(columns=["date"]))

    with tab_fc:
        cfg = a
        actual, fc = load_demand(data_dir, cfg.source)
        table = pd.DataFrame({
            "zone": cust.set_index("point_id")["zone"],
            "delivery_qty": cust.set_index("point_id")["delivery_qty"],
            "forecast": (fc.loc[day] * cfg.demand_scale).round(2),
            "actual": (actual.loc[day] * cfg.demand_scale).round(2),
        })
        table["error (actual - forecast)"] = (table["actual"] - table["forecast"]).round(2)
        st.write(f"Per-customer demand on **{day}** (configuration A, source: {cfg.source}, scale x{cfg.demand_scale:g})")
        st.dataframe(table.sort_values("forecast", ascending=False), height=360)
        st.write("Daily total pickup demand: planned (forecast, rounded) vs actual")
        chart = pd.DataFrame({
            "actual": daily_a.set_index("date")["actual_pickup"],
            "planned A": daily_a.set_index("date")["planned_pickup"],
            "planned B": daily_b.set_index("date")["planned_pickup"],
        })
        st.line_chart(chart)

    with tab_cmp:
        label_a = f"A: {a.source} | {a.scenario} | {a.solver}"
        label_b = f"B: {b.source} | {b.scenario} | {b.solver}"
        tbl = pd.DataFrame([summarize(daily_a, label_a), summarize(daily_b, label_b)]).set_index("configuration")
        st.write("Whole test period")
        st.dataframe(tbl.style.format({"mean vehicles": "{:.2f}", "total distance (km)": "{:,.1f}",
                                       "responsiveness": "{:.2%}", "km per collected tote": "{:.3f}",
                                       "mean solve time (s)": "{:.1f}"}))
        st.write("Daily distance (km)")
        st.line_chart(pd.DataFrame({"A": daily_a.set_index("date")["distance_km"],
                                    "B": daily_b.set_index("date")["distance_km"]}))
        st.write("Daily uncollected totes")
        st.bar_chart(pd.DataFrame({"A": daily_a.set_index("date")["unserved"],
                                   "B": daily_b.set_index("date")["unserved"]}))


main()
