"""Data access and calculations for the Chicago hotspot dashboard (no Streamlit code here)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
GROUPS = {"shap_own": "Own history", "shap_neighbours": "Neighbour history", "shap_static": "Static cell information", "shap_calendar": "Calendar"}


def read(name):
    p = DATA / name
    if not p.exists():
        return None
    if p.suffix == ".csv":
        return pd.read_csv(p)
    try:
        return pd.read_parquet(p)
    except ImportError:                       # environments without pyarrow (local tests only)
        return pd.read_pickle(p)


def manifest():
    return json.load(open(DATA / "manifest.json"))


def type_key(t):
    return t.lower().replace(" ", "_")


def maps_link(lat, lon):
    return f"https://www.google.com/maps/search/?api=1&query={lat:.5f},{lon:.5f}"


def cells(grid):
    C = read(f"cells_{grid}m.parquet")
    C["polygon"] = [[[r.lon0, r.lat0], [r.lon1, r.lat1], [r.lon2, r.lat2], [r.lon3, r.lat3]] for r in C.itertuples()]
    C["google_maps"] = [maps_link(a, b) for a, b in zip(C["lat"], C["lon"])]
    return C


def model_options(man, grid):
    """(column key, label) pairs; 'baseline' uses the expected count of the strongest baseline."""
    opts = [(m, man["labels"][m]) for m in man["models"][str(grid)]]
    return opts + [("baseline", "Baseline: " + man["baselines"][str(grid)])]


def score_cols(model):
    return ("baseline_count", "baseline_count") if model == "baseline" else (f"prob_{model}", f"count_{model}")


def rank_week(P, week, model, K):
    """One row per cell for one week: score, predicted count, rank among eligible cells, top-K flag and outcome."""
    s_col, c_col = score_cols(model)
    W = P[P["week_idx"] == week].copy()
    W["score"] = W[s_col].astype(float)
    W["pred_count"] = W[c_col].astype(float)
    W["prob"] = W[s_col].astype(float) if model != "baseline" else np.nan
    e = W["eligible"].to_numpy(bool)
    s = np.where(e, W["score"].to_numpy(), -np.inf)
    order = np.argsort(-s, kind="stable")
    rank = np.empty(len(W), int)
    rank[order] = np.arange(1, len(W) + 1)
    W["rank"] = np.where(e, rank, 0)
    W["predicted_hotspot"] = e & (rank <= K)
    hot = W["actual_hot"].to_numpy(bool)
    top = W["predicted_hotspot"].to_numpy(bool)
    W["outcome"] = np.select([top & hot, top & ~hot, ~top & hot], ["Correct hotspot", "False alarm", "Missed hotspot"], "Other")
    return W


def week_stats(W, K):
    e = W["eligible"].to_numpy(bool)
    top = W["predicted_hotspot"].to_numpy(bool)
    hot = W["actual_hot"].to_numpy(bool)
    n_hot, n_el = int(hot.sum()), int(e.sum())
    hits = int((top & hot).sum())
    total = max(int(W["actual_count"].sum()), 1)
    prec = hits / K if K else np.nan
    return dict(K=int(K), hits=hits, n_hot=n_hot, n_eligible=n_el,
                precision=prec, recall=hits / n_hot if n_hot else np.nan,
                lift=prec / (n_hot / n_el) if n_hot and n_el else np.nan,
                capture=W.loc[top, "actual_count"].sum() / total,
                predicted_crimes=float(W["pred_count"].sum()), actual_crimes=int(W["actual_count"].sum()))


def weekly_series(P, Wk, model):
    """Per test week: predicted vs actual city total and the week's lift (top-K hits)."""
    rows = []
    for w, K in zip(Wk["week_idx"], Wk["K"]):
        st = week_stats(rank_week(P, w, model, int(K)), int(K))
        rows.append(dict(week_idx=w, **st))
    out = pd.DataFrame(rows).merge(Wk[["week_idx", "week_start"]], on="week_idx")
    out["week_start"] = pd.to_datetime(out["week_start"])
    return out


def cell_series(P, cell_id, model):
    s_col, c_col = score_cols(model)
    S = P.loc[P["cell_id"] == cell_id, ["week_idx", s_col, c_col, "actual_count", "actual_hot", "eligible"]].copy()
    S.columns = ["week_idx", "score", "pred_count", "actual_count", "actual_hot", "eligible"]
    return S


def dominant_types(T, week, types, min_pred=0.0):
    """Predicted dominant type = largest predicted count of the six types; actual = most frequent recorded type (unique only)."""
    X = T[T["week_idx"] == week].copy()
    keys = [type_key(t) for t in types]
    pc = X[[f"count_{k}" for k in keys]].to_numpy(float)
    ac = X[[f"actual_{k}" for k in keys]].to_numpy(float)
    X["pred_type"] = np.array(types)[pc.argmax(1)]
    X["pred_total"] = pc.sum(1)
    X["pred_share"] = pc.max(1) / np.maximum(pc.sum(1), 1e-9)
    mx = ac.max(1)
    unique = (ac == mx[:, None]).sum(1) == 1
    X["actual_type"] = np.where((mx > 0) & unique, np.array(types)[ac.argmax(1)], "")
    X["actual_total"] = ac.sum(1)
    X.loc[X["pred_total"] < min_pred, "pred_type"] = ""
    return X


def nearest_cell(C, lat, lon):
    d = (C["lat"] - lat) ** 2 + ((C["lon"] - lon) * np.cos(np.radians(lat))) ** 2
    return int(C.loc[d.idxmin(), "cell_id"])
