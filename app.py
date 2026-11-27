"""Chicago crime hotspot forecasts - Streamlit dashboard (Phase 10).

Shows the official test-period forecasts (2025-01 .. 2026-10) of the models in this project:
where next week's hotspots were predicted, how many crimes, which crime type, and how that compared with what happened.
"""
import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

import core

st.set_page_config(page_title="Chicago crime hotspot forecasts", page_icon="📍", layout="wide")


# ----------------------------------------------------------------------------- cached data
@st.cache_data(show_spinner=False)
def manifest():
    return core.manifest()


@st.cache_data(show_spinner="Loading cells ...")
def cells(grid):
    return core.cells(grid)


@st.cache_data(show_spinner="Loading forecasts ...")
def preds(grid):
    return core.read(f"pred_{grid}m.parquet")


@st.cache_data(show_spinner=False)
def weeks(grid):
    W = core.read(f"weeks_{grid}m.parquet")
    W["label"] = "Week of " + pd.to_datetime(W["week_start"]).dt.strftime("%d %b %Y")
    return W


@st.cache_data(show_spinner="Loading crime types ...")
def types():
    return core.read("types_500m.parquet"), core.read("types_K_500m.parquet")


@st.cache_data(show_spinner=False)
def shap():
    return core.read("shap_500m.parquet")


@st.cache_data(show_spinner=False)
def table(name):
    return core.read(name)


@st.cache_data(show_spinner=False)
def weekly(grid, model):
    return core.weekly_series(preds(grid), weeks(grid), model)


MAN = manifest()
LABEL = MAN["labels"]
TYPES = MAN["types"]
GRIDS = [500, 250, 1000]


# ----------------------------------------------------------------------------- map helpers
RAMP = np.array([[255, 255, 204], [255, 237, 160], [254, 178, 76], [253, 141, 60], [240, 59, 32], [189, 0, 38]], float)
OUTCOME_COL = {"Correct hotspot": [26, 152, 80, 200], "False alarm": [253, 174, 97, 200], "Missed hotspot": [117, 107, 177, 210], "Other": [200, 200, 200, 25]}
TYPE_COL = {"THEFT": [31, 119, 180, 190], "BATTERY": [214, 39, 40, 190], "CRIMINAL DAMAGE": [255, 127, 14, 190], "NARCOTICS": [44, 160, 44, 190],
            "ASSAULT": [148, 103, 189, 190], "BURGLARY": [140, 86, 75, 190], "": [200, 200, 200, 20]}


def ramp(v):
    """v in [0, 1] -> RGBA list."""
    v = np.clip(np.nan_to_num(v), 0, 1) * (len(RAMP) - 1)
    i = np.minimum(v.astype(int), len(RAMP) - 2)
    f = (v - i)[:, None]
    rgb = RAMP[i] * (1 - f) + RAMP[i + 1] * f
    a = 70 + 150 * (v / (len(RAMP) - 1))
    return [list(map(int, c)) + [int(x)] for c, x in zip(rgb, a)]


def grey_out(colors, keep):
    return [c if k else [200, 200, 200, 15] for c, k in zip(colors, keep)]


def percentile(x, mask):
    out = np.zeros(len(x))
    if mask.sum():
        r = pd.Series(np.asarray(x, float)[mask]).rank(pct=True).to_numpy()
        out[mask] = r
    return out


def draw_map(df, height=560, highlight=None):
    layers = [pdk.Layer("PolygonLayer", data=df, get_polygon="polygon", get_fill_color="color", get_line_color=[90, 90, 90, 40],
                        line_width_min_pixels=0.2, stroked=True, filled=True, pickable=True, auto_highlight=True)]
    if highlight is not None:
        layers.append(pdk.Layer("PolygonLayer", data=highlight, get_polygon="polygon", get_fill_color=[0, 0, 0, 0], get_line_color=[0, 0, 0, 255],
                                line_width_min_pixels=3, stroked=True, filled=False))
    deck = pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=41.835, longitude=-87.68, zoom=9.6, pitch=0),
                    map_provider="carto", map_style="light",
                    tooltip={"html": "<b>{title}</b><br/>{line1}<br/>{line2}<br/>{line3}", "style": {"fontSize": "12px"}})
    st.pydeck_chart(deck, use_container_width=True, height=height)


def fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def week_picker(Wk, key):
    labels = Wk["label"].tolist()
    lab = st.select_slider("Week", options=labels, value=labels[-1], key=key)
    row = Wk[Wk["label"] == lab].iloc[0]
    return int(row["week_idx"]), int(row["K"]), lab


def model_picker(grid, key, default="graph_wavenet"):
    opts = core.model_options(MAN, grid)
    keys = [k for k, _ in opts]
    idx = keys.index(default) if default in keys else 0
    return st.selectbox("Model", keys, index=idx, format_func=dict(opts).get, key=key)


def top_table(W, C, K, extra=None):
    T = W[W["predicted_hotspot"]].merge(C[["cell_id", "lat", "lon", "google_maps"]], on="cell_id").sort_values("rank")
    if extra is not None:
        T = T.merge(extra, on="cell_id", how="left")
    cols = ["rank", "cell_id", "lat", "lon", "prob", "pred_count", "actual_count", "actual_hot"] + ([c for c in extra.columns if c != "cell_id"] if extra is not None else []) + ["google_maps"]
    st.dataframe(T[cols].head(K), hide_index=True, use_container_width=True, height=380,
                 column_config={"rank": "Rank", "cell_id": "Cell", "lat": st.column_config.NumberColumn("Latitude", format="%.4f"),
                                "lon": st.column_config.NumberColumn("Longitude", format="%.4f"),
                                "prob": st.column_config.ProgressColumn("Hotspot score", min_value=0.0, max_value=1.0, format="%.2f"),
                                "pred_count": st.column_config.NumberColumn("Predicted crimes", format="%.1f"),
                                "actual_count": "Actual crimes", "actual_hot": "Was a hotspot",
                                "pred_type": "Predicted main type", "actual_type": "Actual main type",
                                "google_maps": st.column_config.LinkColumn("Location", display_text="Open in Google Maps")})
    return T


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("📍 Chicago hotspots")
PAGE = st.sidebar.radio("Page", ["Overview", "Hotspot map", "Area explorer", "Crime types", "Trends", "Model evaluation", "About"])
st.sidebar.caption(f"Test period: {MAN['test_dates'][0]} to {MAN['test_dates'][1]} · forecasts made one week ahead · data: City of Chicago crime records")


# ============================================================================= pages
if PAGE == "Overview":
    st.title("Where will next week's crime hotspots be?")
    st.write("Chicago is divided into square cells (250 m, 500 m or 1 km). Every week the models rank the cells and flag the **top 10%** as next week's "
             "hotspots, and they also predict **how many crimes** each cell will have and, at 500 m, **which crime types**. The forecasts shown here are "
             "the official test-period forecasts (January 2025 to October 2026). The models never saw these weeks while training, so the comparison "
             "with what actually happened is fair.")
    R = table("model_results.csv")
    if R is not None:
        r5 = R[(R["grid"] == 500) & ~R["model"].str.startswith("baseline")].sort_values("lift", ascending=False)
        b5 = R[(R["grid"] == 500) & R["model"].str.startswith("baseline")].iloc[0]
        best = r5.iloc[0]
        c = st.columns(4)
        c[0].metric("Best model (500 m)", best["model"])
        c[1].metric("Lift of its top 10%", f"{best['lift']:.2f}×", f"+{best['diff']:.3f} vs baseline")
        c[2].metric("Strongest simple baseline", f"{b5['lift']:.2f}×", b5["model"].replace("baseline: ", ""), delta_color="off")
        c[3].metric("Models beating it (500 m)", f"{int(r5['beats_baseline'].sum())} of {len(r5)}")
        st.caption("Lift = how many times more often a flagged cell turns out to be a real hotspot than a randomly chosen cell. "
                   "‘Beats’ = better than the strongest baseline on the test period with a Holm-corrected paired block bootstrap (p < 0.05).")
    P, Wk, C = preds(500), weeks(500), cells(500)
    w, K, lab = int(Wk["week_idx"].iloc[-1]), int(Wk["K"].iloc[-1]), Wk["label"].iloc[-1]
    W = core.rank_week(P, w, "graph_wavenet" if "prob_graph_wavenet" in P else core.model_options(MAN, 500)[0][0], K)
    stt = core.week_stats(W, K)
    st.subheader(f"Latest test week: {lab.lower()} (500 m, Graph WaveNet+)")
    c = st.columns(4)
    c[0].metric("Cells flagged", stt["K"])
    c[1].metric("Flagged cells that were real hotspots", f"{stt['hits']} ({stt['precision'] * 100:.0f}%)")
    c[2].metric("Real hotspots caught", f"{stt['recall'] * 100:.0f}%")
    c[3].metric("Crimes inside flagged cells", f"{stt['capture'] * 100:.0f}% of the city")
    M = W.merge(C, on="cell_id")
    M["color"] = [OUTCOME_COL[o] for o in M["outcome"]]
    M["title"] = "Cell " + M["cell_id"].astype(str) + " · " + M["outcome"]
    M["line1"] = "Hotspot score " + M["score"].map(lambda x: f"{x:.2f}") + " · predicted crimes " + M["pred_count"].map(lambda x: f"{x:.1f}")
    M["line2"] = "Actual crimes " + M["actual_count"].astype(str)
    M["line3"] = M["lat"].map(lambda x: f"{x:.4f}") + ", " + M["lon"].map(lambda x: f"{x:.4f}")
    draw_map(M[["polygon", "color", "title", "line1", "line2", "line3"]], height=470)
    st.caption("🟩 flagged and was a hotspot · 🟧 flagged, was not (false alarm) · 🟪 hotspot the model missed")

elif PAGE == "Hotspot map":
    st.title("Hotspot map")
    c1, c2, c3 = st.columns([1, 2, 2])
    grid = c1.selectbox("Cell size", GRIDS, format_func=lambda g: f"{g} m", key="hm_grid")
    with c2:
        model = model_picker(grid, "hm_model")
    view = c3.radio("Colour cells by", ["Forecast", "Forecast vs reality", "What actually happened"], horizontal=True)
    P, Wk, C = preds(grid), weeks(grid), cells(grid)
    w, K, lab = week_picker(Wk, "hm_week")
    W = core.rank_week(P, w, model, K)
    stt = core.week_stats(W, K)
    c = st.columns(5)
    c[0].metric("Cells flagged (top 10%)", K)
    c[1].metric("Correct", f"{stt['hits']} ({stt['precision'] * 100:.0f}%)")
    c[2].metric("Hotspots caught", f"{stt['recall'] * 100:.0f}%")
    c[3].metric("Lift this week", f"{fmt(stt['lift'], 2)}×")
    c[4].metric("Crimes: predicted / actual", f"{stt['predicted_crimes']:.0f} / {stt['actual_crimes']}")
    M = W.merge(C, on="cell_id")
    e = M["eligible"].to_numpy(bool)
    if view == "Forecast":
        M["color"] = grey_out(ramp(percentile(M["score"], e)), e)
    elif view == "Forecast vs reality":
        M["color"] = [OUTCOME_COL[o] for o in M["outcome"]]
    else:
        has = e & (M["actual_count"] > 0).to_numpy()
        M["color"] = grey_out(ramp(percentile(M["actual_count"], has)), has)
    M["title"] = "Cell " + M["cell_id"].astype(str) + np.where(M["predicted_hotspot"], " · flagged #" + M["rank"].astype(str), "")
    sc = "Hotspot score " + M["score"].map(lambda x: f"{x:.2f}") if model != "baseline" else "Baseline expected crimes " + M["score"].map(lambda x: f"{x:.1f}")
    M["line1"] = sc + " · predicted crimes " + M["pred_count"].map(lambda x: f"{x:.1f}")
    M["line2"] = "Actual crimes " + M["actual_count"].astype(str) + np.where(M["actual_hot"], " · was a hotspot", "")
    M["line3"] = M["lat"].map(lambda x: f"{x:.4f}") + ", " + M["lon"].map(lambda x: f"{x:.4f}")
    draw_map(M[["polygon", "color", "title", "line1", "line2", "line3"]])
    if view == "Forecast vs reality":
        st.caption("🟩 flagged and was a hotspot · 🟧 false alarm · 🟪 missed hotspot")
    else:
        st.caption("Darker red = higher" + (" forecast" if view == "Forecast" else " recorded crime count") + " (rank among the cells that week). Grey = not eligible / no crime.")
    st.subheader(f"Flagged cells, {lab.lower()}")
    extra = None
    if grid == 500:
        T, _ = types()
        if T is not None:
            extra = core.dominant_types(T, w, TYPES)[["cell_id", "pred_type", "actual_type"]]
    top_table(W, C, K, extra)
    csv = W.merge(C[["cell_id", "lat", "lon", "google_maps"]], on="cell_id").drop(columns=["polygon"], errors="ignore").to_csv(index=False).encode()
    st.download_button("Download this week (CSV)", csv, file_name=f"forecast_{grid}m_{model}_{Wk.loc[Wk['week_idx'] == w, 'week_start'].iloc[0]}.csv")

elif PAGE == "Area explorer":
    st.title("Area explorer")
    st.write("Pick one cell to see its forecast for every test week, its crime types and why the model scored it the way it did (500 m).")
    grid = 500
    P, Wk, C = preds(grid), weeks(grid), cells(grid)
    c1, c2 = st.columns([2, 3])
    with c1:
        model = model_picker(grid, "ae_model")
        w, K, lab = week_picker(Wk, "ae_week")
        W = core.rank_week(P, w, model, K)
        how = st.radio("Choose the cell", ["From this week's flagged cells", "By coordinates", "By cell id"])
        if how == "From this week's flagged cells":
            top = W[W["predicted_hotspot"]].sort_values("rank").merge(C[["cell_id", "lat", "lon"]], on="cell_id")
            cid = st.selectbox("Cell", top["cell_id"].tolist(), format_func=lambda x: (lambda r: f"#{r['rank']} · cell {x} · {r['lat']:.4f}, {r['lon']:.4f}")(top[top["cell_id"] == x].iloc[0]))
        elif how == "By coordinates":
            lat = st.number_input("Latitude", value=41.8781, format="%.4f")
            lon = st.number_input("Longitude", value=-87.6298, format="%.4f")
            cid = core.nearest_cell(C, lat, lon)
        else:
            cid = st.selectbox("Cell id", C["cell_id"].tolist())
    cell = C[C["cell_id"] == cid].iloc[0]
    row = W[W["cell_id"] == cid].iloc[0]
    with c2:
        Mh = W.merge(C, on="cell_id")
        Mh["color"] = ramp(percentile(Mh["score"], Mh["eligible"].to_numpy(bool)))
        Mh["title"] = "Cell " + Mh["cell_id"].astype(str)
        Mh["line1"] = "Predicted crimes " + Mh["pred_count"].map(lambda x: f"{x:.1f}")
        Mh["line2"] = "Actual crimes " + Mh["actual_count"].astype(str)
        Mh["line3"] = ""
        draw_map(Mh[["polygon", "color", "title", "line1", "line2", "line3"]], height=380, highlight=C[C["cell_id"] == cid][["polygon"]])
    st.markdown(f"**Cell {cid}** · {cell['lat']:.4f}, {cell['lon']:.4f} · [Open in Google Maps]({cell['google_maps']})")
    c = st.columns(4)
    c[0].metric("Hotspot score" if model != "baseline" else "Baseline score", fmt(row["score"], 2))
    c[1].metric("Rank this week", f"#{int(row['rank'])}" if row["eligible"] else "not eligible", "flagged" if row["predicted_hotspot"] else "not flagged", delta_color="off")
    c[2].metric("Predicted crimes", fmt(row["pred_count"], 1))
    c[3].metric("Actual crimes", int(row["actual_count"]), "was a hotspot" if row["actual_hot"] else "not a hotspot", delta_color="off")
    S = core.cell_series(P, cid, model).merge(Wk[["week_idx", "week_start"]], on="week_idx")
    S["week_start"] = pd.to_datetime(S["week_start"])
    L = S.melt(id_vars=["week_start"], value_vars=["pred_count", "actual_count"], var_name="series", value_name="crimes")
    L["series"] = L["series"].map({"pred_count": "Predicted", "actual_count": "Actual"})
    st.altair_chart(alt.Chart(L).mark_line(point=True).encode(x=alt.X("week_start:T", title="Week"), y=alt.Y("crimes:Q", title="Crimes in the cell"),
                    color=alt.Color("series:N", title=None)).properties(height=260, title="Weekly crimes in this cell: predicted vs actual"), use_container_width=True)
    cA, cB = st.columns(2)
    T, _ = types()
    if T is not None:
        X = T[(T["week_idx"] == w) & (T["cell_id"] == cid)]
        if len(X):
            X = X.iloc[0]
            D = pd.DataFrame([dict(type=t.title(), Predicted=float(X[f"count_{core.type_key(t)}"]), Actual=int(X[f"actual_{core.type_key(t)}"])) for t in TYPES])
            D = D.melt(id_vars="type", var_name="series", value_name="crimes")
            cA.altair_chart(alt.Chart(D).mark_bar().encode(y=alt.Y("type:N", title=None), x=alt.X("crimes:Q", title="Crimes"), color=alt.Color("series:N", title=None),
                            yOffset="series:N").properties(height=260, title=f"Crime types, {lab.lower()} (ST-ResNet+)"), use_container_width=True)
    SH = shap()
    if SH is not None:
        X = SH[(SH["week_idx"] == w) & (SH["cell_id"] == cid)]
        if len(X):
            D = X.melt(id_vars=["model"], value_vars=list(core.GROUPS), var_name="group", value_name="shap")
            D["group"] = D["group"].map(core.GROUPS)
            D["model"] = D["model"].map(LABEL)
            cB.altair_chart(alt.Chart(D).mark_bar().encode(y=alt.Y("group:N", title=None), x=alt.X("shap:Q", title="Push on the hotspot score (SHAP, log-odds)"),
                            color=alt.condition("datum.shap > 0", alt.value("#d7301f"), alt.value("#2b8cbe")), row=alt.Row("model:N", title=None))
                            .properties(height=90, title="Why: what pushed the score up (red) or down (blue)"), use_container_width=True)
        else:
            cB.info("No explanation for this cell-week (explanations exist for eligible cells only).")

elif PAGE == "Crime types":
    st.title("Crime types (500 m, ST-ResNet+)")
    T, KT = types()
    if T is None:
        st.warning("Crime-type data not found.")
        st.stop()
    Wk, C = weeks(500), cells(500)
    c1, c2 = st.columns([1, 3])
    mode = c1.radio("Show", ["One crime type", "Main type per cell"])
    with c2:
        w, _, lab = week_picker(Wk, "ct_week")
    if mode == "One crime type":
        t = st.selectbox("Crime type", TYPES, format_func=str.title)
        k = core.type_key(t)
        K = int(KT.loc[KT["week_idx"] == w, f"K_{k}"].iloc[0])
        X = T[T["week_idx"] == w][["week_idx", "cell_id", f"prob_{k}", f"count_{k}", f"actual_{k}", f"hot_{k}", f"elig_{k}"]].copy()
        X.columns = ["week_idx", "cell_id", "prob_m", "count_m", "actual_count", "actual_hot", "eligible"]
        W = core.rank_week(X, w, "m", K)
        stt = core.week_stats(W, K)
        c = st.columns(4)
        c[0].metric("Cells flagged", K)
        c[1].metric("Correct", f"{stt['hits']} ({fmt(stt['precision'] * 100, 0)}%)")
        c[2].metric("Hotspots caught", f"{fmt(stt['recall'] * 100, 0)}%")
        c[3].metric(f"{t.title()}: predicted / actual", f"{stt['predicted_crimes']:.0f} / {stt['actual_crimes']}")
        M = W.merge(C, on="cell_id")
        e = M["eligible"].to_numpy(bool)
        M["color"] = grey_out(ramp(percentile(M["score"], e)), e)
        M["title"] = "Cell " + M["cell_id"].astype(str) + np.where(M["predicted_hotspot"], " · flagged", "")
        M["line1"] = f"Predicted {t.lower()} " + M["pred_count"].map(lambda x: f"{x:.1f}")
        M["line2"] = f"Actual {t.lower()} " + M["actual_count"].astype(str)
        M["line3"] = M["lat"].map(lambda x: f"{x:.4f}") + ", " + M["lon"].map(lambda x: f"{x:.4f}")
        draw_map(M[["polygon", "color", "title", "line1", "line2", "line3"]])
        top_table(W, C, K)
    else:
        mn = st.slider("Only cells with at least this many predicted crimes (six types)", 0.0, 5.0, 1.0, 0.5)
        X = core.dominant_types(T, w, TYPES, min_pred=mn).merge(C, on="cell_id")
        X["color"] = [TYPE_COL[t] for t in X["pred_type"]]
        X["title"] = "Cell " + X["cell_id"].astype(str) + " · predicted: " + X["pred_type"].str.title()
        X["line1"] = "Share of the predicted crimes " + (X["pred_share"] * 100).map(lambda x: f"{x:.0f}%")
        X["line2"] = "Actual main type: " + X["actual_type"].replace("", "none / tie").str.title()
        X["line3"] = X["lat"].map(lambda x: f"{x:.4f}") + ", " + X["lon"].map(lambda x: f"{x:.4f}")
        draw_map(X[["polygon", "color", "title", "line1", "line2", "line3"]])
        st.caption(" · ".join(f"<span style='color:rgb({c[0]},{c[1]},{c[2]})'>■</span> {t.title()}" for t, c in TYPE_COL.items() if t), unsafe_allow_html=True)
        V = X[(X["actual_type"] != "") & (X["pred_type"] != "")]
        if len(V):
            st.metric("Main type predicted correctly this week", f"{(V['pred_type'] == V['actual_type']).mean() * 100:.0f}% of {len(V)} cells")
        st.caption("The main type is hard to predict: most cells have only one or two crimes a week, so which type happens is partly chance. "
                   "Over the whole test period ST-ResNet+ was right 43% of the time (Historical frequency 42.5%, ‘always theft’ 34%).")

elif PAGE == "Trends":
    st.title("Trends over the test period")
    c1, c2 = st.columns([1, 3])
    grid = c1.selectbox("Cell size", GRIDS, format_func=lambda g: f"{g} m", key="tr_grid")
    with c2:
        model = model_picker(grid, "tr_model")
    with st.spinner("Computing weekly results ..."):
        S = weekly(grid, model)
        B = weekly(grid, "baseline")
    L = pd.concat([S.assign(series="Predicted (" + dict(core.model_options(MAN, grid))[model] + ")")[["week_start", "predicted_crimes", "series"]].rename(columns={"predicted_crimes": "crimes"}),
                   S.assign(series="Actual")[["week_start", "actual_crimes", "series"]].rename(columns={"actual_crimes": "crimes"})])
    st.altair_chart(alt.Chart(L).mark_line().encode(x=alt.X("week_start:T", title="Week"), y=alt.Y("crimes:Q", title="Crimes in Chicago", scale=alt.Scale(zero=False)),
                    color=alt.Color("series:N", title=None)).properties(height=300, title="City-wide weekly crimes: predicted vs actual"), use_container_width=True)
    Lf = pd.concat([S.assign(series=dict(core.model_options(MAN, grid))[model]), B.assign(series="Baseline: " + MAN["baselines"][str(grid)])])
    st.altair_chart(alt.Chart(Lf).mark_line().encode(x=alt.X("week_start:T", title="Week"), y=alt.Y("lift:Q", title="Lift of the top 10%", scale=alt.Scale(zero=False)),
                    color=alt.Color("series:N", title=None)).properties(height=300, title="Weekly lift: model vs strongest baseline"), use_container_width=True)
    c = st.columns(3)
    c[0].metric("Weeks the model beat the baseline", f"{int((S['lift'].values > B['lift'].values).sum())} of {len(S)}")
    c[1].metric("Average weekly lift (model)", f"{S['lift'].mean():.2f}×")
    c[2].metric("Average weekly lift (baseline)", f"{B['lift'].mean():.2f}×")
    st.caption("Weekly values are for reading only; the official comparison (with confidence intervals) is on the Model evaluation page.")

elif PAGE == "Model evaluation":
    st.title("Model evaluation (official test results)")
    R = table("model_results.csv")
    if R is not None:
        st.subheader("Hotspot ranking: lift of the top 10% (3-seed average, test 2025-01 to 2026-10)")
        grid = st.radio("Cell size", GRIDS, format_func=lambda g: f"{g} m", horizontal=True, key="ev_grid")
        X = R[R["grid"] == grid].copy()
        X["kind"] = np.where(X["model"].str.startswith("baseline"), "Strongest baseline", np.where(X["beats_baseline"] == True, "Beats the baseline", "Not significant"))
        base = alt.Chart(X).encode(y=alt.Y("model:N", sort="-x", title=None))
        st.altair_chart((base.mark_bar().encode(x=alt.X("lift:Q", title="Lift", scale=alt.Scale(zero=False)),
                                                color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Beats the baseline", "Not significant", "Strongest baseline"], range=["#1a9850", "#bdbdbd", "#4575b4"])))
                         + base.mark_rule().encode(x="lift_lo:Q", x2="lift_hi:Q")).properties(height=40 * len(X)), use_container_width=True)
        show = X[["model", "lift", "lift_lo", "lift_hi", "diff", "diff_lo", "diff_hi", "p_holm", "beats_baseline", "recall_at_K10", "capture_K10", "seeds_beating"]]
        st.dataframe(show, hide_index=True, use_container_width=True, column_config={c: st.column_config.NumberColumn(format="%.4f") for c in show.columns if c not in ("model", "beats_baseline", "seeds_beating")})
        st.subheader("Does the cell size matter? (RQ1)")
        G = R[~R["model"].str.startswith("baseline") & R["model"].isin(["Graph WaveNet+", "ST-ResNet+", "ConvLSTM+"])]
        st.altair_chart(alt.Chart(G).mark_line(point=True).encode(x=alt.X("grid:O", title="Cell size (m)"), y=alt.Y("gain_pct:Q", title="Gain over the strongest baseline (%)"),
                        color=alt.Color("model:N", title=None)).properties(height=280), use_container_width=True)
        st.caption("The gain over the strongest baseline grows as the cells get smaller.")
    for name, title, note in [("phase6C_count_metrics.csv", "Crime counts (6C)", "Error of the weekly crime-count forecast."),
                              ("phase6D_types_test.csv", "Crime types (6D)", "Each type compared with its own strongest baseline."),
                              ("phase6D_dominant_type.csv", "Main crime type per cell (6D)", None),
                              ("phase6E_evaluation_variants.csv", "Robustness (6E)", "Areas removed and other hotspot definitions."),
                              ("phase6E_ex2020_2021.csv", "Without 2020-2021 in training (6E)", None)]:
        D = table(name)
        if D is not None:
            with st.expander(title):
                if note:
                    st.caption(note)
                st.dataframe(D, hide_index=True, use_container_width=True)
    GI = table("phase7_group_importance.csv")
    if GI is not None and {"tag", "split", "group", "shap_share"}.issubset(GI.columns):
        st.subheader("What drives the forecasts? (RQ4, grouped SHAP, 500 m, test)")
        X = GI[(GI["split"] == "test") & GI["tag"].isin(["stresnet_500m", "graph_wavenet_500m", "convlstm_plus_500m"])]
        st.altair_chart(alt.Chart(X).mark_bar().encode(x=alt.X("shap_share:Q", title="Share of mean |SHAP|", axis=alt.Axis(format="%")), y=alt.Y("model:N", title=None),
                        color=alt.Color("group:N", title=None)).properties(height=160), use_container_width=True)
        STB = table("phase7_stability.csv")
        if STB is not None:
            with st.expander("Stability of the explanations"):
                st.dataframe(STB.groupby("kind")["spearman"].agg(["median", "min", "count"]).round(3), use_container_width=True)

else:
    st.title("About this dashboard")
    st.markdown(f"""
**What it shows.** Official one-week-ahead forecasts for the test period ({MAN['test_dates'][0]} to {MAN['test_dates'][1]}) from the
Chicago crime-hotspot project: five spatio-temporal deep-learning models at 500 m and the top three at 250 m and 1 km, each the average of three training seeds,
next to the strongest simple baseline of each cell size ({', '.join(f"{g} m: {MAN['baselines'][str(g)]}" for g in GRIDS)}).

**Definitions.**
- A *hotspot* is a cell in the top 10% of eligible cells by recorded crimes that week.
- The *hotspot score* is the model's ranking score: higher means more likely.
- *Lift* is how many times more often a flagged cell is a real hotspot than a random cell.
- *Capture* is the share of all recorded crimes that fell inside the flagged cells.

**How the models were trained.**
- Training data: 2018 to 2022.
- Settings were chosen on 2023–2024 (validation).
- The models were refit on 2018–2024.
- They were then tested once on 2025–2026, with rules written before the test.

**Limitations.**
- The data are *recorded* crimes, so reporting differs between areas and offences.
- Some records have no location.
- Very recent records may still be revised by the police department.
- Cells with no recent history that suddenly become hotspots are hard to predict.

**Responsible use.**
- The forecasts describe places, not people.
- They show where recorded crime has been concentrated, which can reflect past policing as well as crime.
- They are for research and planning discussion, not for decisions about individuals.
""")
