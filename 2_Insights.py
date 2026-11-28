"""Insights: click a neighbourhood on the globe/map to see its prices and how it differs.

The Ames data has no coordinates; positions come from ``utils/geo.COORDS`` (approximate).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from utils import eda, geo  # noqa: E402
from utils.eda import TARGET  # noqa: E402
from utils.input_schema import LABELS  # noqa: E402
from utils.styling import (GRAY, NAVY, TEAL, card, grid, hero, metric_card,  # noqa: E402
                           note, section, setup_page, show_chart, style_figure, usd)

ORANGE, RED = "#f59e0b", "#dc2626"
FULL = LABELS.get("Neighborhood", {})

setup_page("Insights", "🌍")
hero("Market insights", "Explore Ames on the globe",
     "Spin the globe, then click a neighbourhood on the map to see its prices, how it compares "
     "with the rest of the city and with the places around it.")


def table(df: pd.DataFrame) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def cards_row(items) -> None:
    for col, (label, value, sub) in zip(st.columns(len(items)), items):
        col.markdown(metric_card(label, value, sub), unsafe_allow_html=True)


def pretty(code: str) -> str:
    return f"{code} - {FULL[code]}" if code in FULL and FULL[code] != code else code


# --------------------------------------------------------------------------- data
def load_dataset() -> pd.DataFrame:
    has_local = eda.LOCAL_CSV.is_file()
    options = (["Project file (data/train.csv)"] if has_local else []) + \
              ["Upload a CSV", "Download the notebook's dataset (GitHub)"]
    with st.expander("Data source", expanded=not has_local):
        choice = st.radio("Dataset", options, horizontal=True, key="ins_source")
        upload = st.file_uploader("Ames train.csv", type=["csv"], key="ins_upload") \
            if choice == "Upload a CSV" else None
        if not has_local:
            st.caption("Tip: put `train.csv` in the project's `data/` folder to load it automatically.")
    if choice.startswith("Upload") and upload is None:
        st.info("Upload the Ames `train.csv` (or pick another source above) to start.")
        st.stop()
    try:
        if choice.startswith("Project"):
            return eda.load_local(str(eda.LOCAL_CSV), eda.LOCAL_CSV.stat().st_mtime)
        if choice.startswith("Upload"):
            return eda.load_bytes(upload.getvalue())
        return eda.load_url()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the dataset: {exc}")
        st.stop()


raw = load_dataset()
if "Neighborhood" not in raw.columns:
    st.error("The file has no `Neighborhood` column, so the map cannot be built.")
    st.stop()

if "YrSold" in raw and raw["YrSold"].nunique() > 1:
    lo, hi = int(raw["YrSold"].min()), int(raw["YrSold"].max())
    years = st.slider("Sale years", lo, hi, (lo, hi), key="ins_years")
    raw = raw[raw["YrSold"].between(*years)]

stats = geo.neighborhood_stats(raw)
unplaced = stats[stats["lat"].isna()].index.tolist()
stats = stats.dropna(subset=["lat"])
if len(stats) < 2:
    st.warning("Not enough neighbourhoods with known positions for the selected data.")
    st.stop()
city = geo.city_summary(raw)

# --------------------------------------------------------------------------- state
ss = st.session_state
names = stats.sort_values("Median", ascending=False).index.tolist()
if ss.get("sel_hood") not in names:
    ss["sel_hood"] = names[0]
ss.setdefault("map_ver", 0)
sel = ss["sel_hood"]

cards_row([
    ("Houses", f"{city['Count']:,}", f"{len(stats)} neighbourhoods on the map"),
    ("City median price", usd(city["Median"]), "all neighbourhoods"),
    ("Most expensive", names[0], usd(stats.loc[names[0], "Median"]) + " median"),
    ("Most affordable", names[-1], usd(stats.loc[names[-1], "Median"]) + " median"),
])
st.write("")

c1, c2 = st.columns([2, 1])
metric_key = c1.selectbox("Colour the map by", [k for k in geo.METRICS if k in stats.columns],
                          format_func=lambda k: geo.METRICS[k][0], key="ins_metric")
choice = c2.selectbox("Neighbourhood", names, index=names.index(sel), format_func=pretty,
                      key=f"ins_pick_{ss['map_ver']}")
if choice != sel:
    ss["sel_hood"], ss["map_ver"] = choice, ss["map_ver"] + 1
    st.rerun()

label, kind = geo.METRICS[metric_key]

# --------------------------------------------------------------------------- figures
def globe_figure() -> go.Figure:
    lat, lon = geo.AMES
    fig = go.Figure()
    fig.add_trace(go.Scattergeo(lat=[lat], lon=[lon], mode="markers", hoverinfo="skip", showlegend=False,
                                marker=dict(size=34, color="rgba(245,158,11,0.25)")))
    fig.add_trace(go.Scattergeo(lat=[lat], lon=[lon], mode="markers+text", text=["Ames, Iowa"],
                                textposition="top right", textfont=dict(color="#ffffff", size=13),
                                hovertemplate="Ames, Iowa, USA<extra></extra>", showlegend=False,
                                marker=dict(size=11, color=ORANGE, line=dict(width=2, color="#ffffff"))))
    fig.update_geos(
        projection_type="orthographic", projection_rotation=dict(lon=lon, lat=lat - 8, roll=0),
        showland=True, landcolor="#1f4e79", showocean=True, oceancolor="#0b1f3a",
        showcountries=True, countrycolor="#8fb4d9", showcoastlines=True, coastlinecolor="#8fb4d9",
        showlakes=True, lakecolor="#0b1f3a", showframe=False, bgcolor="rgba(0,0,0,0)",
        lataxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.12)"),
        lonaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.12)"))
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      dragmode="pan")
    return fig


def map_figure() -> go.Figure:
    Scatter = getattr(go, "Scattermap", None)  # plotly >= 5.24
    layout_key = "map" if Scatter is not None else "mapbox"
    Scatter = Scatter or go.Scattermapbox
    sizes = geo.bubble_sizes(stats["Count"])
    vals = stats[metric_key]
    hover = [f"<b>{pretty(n)}</b><br>{label}: {geo.fmt(v, kind)}<br>Median price: {usd(m)}"
             f"<br>{int(c)} sales<extra></extra>"
             for n, v, m, c in zip(stats.index, vals, stats["Median"], stats["Count"])]
    srow = stats.loc[sel]
    fig = go.Figure()
    fig.add_trace(Scatter(lat=[srow["lat"]], lon=[srow["lon"]], mode="markers", hoverinfo="skip",
                          showlegend=False, marker=dict(size=max(sizes) + 22, color=ORANGE, opacity=0.45)))
    fig.add_trace(Scatter(
        lat=stats["lat"], lon=stats["lon"], mode="markers+text", text=stats.index.tolist(),
        textposition="top center", textfont=dict(size=11, color=NAVY), customdata=stats.index.tolist(),
        hovertemplate=hover, showlegend=False,
        marker=dict(size=sizes, color=vals, colorscale="Tealgrn", opacity=0.88, showscale=True,
                    colorbar=dict(title=dict(text=label), thickness=12, len=0.7))))
    fig.update_layout(**{layout_key: dict(style="carto-positron", zoom=10.9,
                                         center=dict(lat=float(stats["lat"].mean()),
                                                     lon=float(stats["lon"].mean())))})
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      clickmode="event+select")
    return fig


def clicked_name(event) -> str | None:
    """Neighbourhood code from a Streamlit plotly selection event (works across versions)."""
    try:
        pts = event.selection.points
    except Exception:  # noqa: BLE001
        try:
            pts = event["selection"]["points"]
        except Exception:  # noqa: BLE001
            return None
    if not isinstance(pts, list) or not pts:
        return None
    p = pts[0]
    cd = p.get("customdata") if isinstance(p, dict) else None
    if isinstance(cd, (list, tuple)) and cd:
        cd = cd[0]
    if isinstance(cd, str) and cd in stats.index:
        return cd
    idx = p.get("point_index", p.get("point_number")) if isinstance(p, dict) else None
    if p.get("curve_number", 1) == 1 and isinstance(idx, int) and 0 <= idx < len(stats):
        return stats.index[idx]
    return None


g_col, m_col = st.columns([1, 1])
with g_col:
    st.markdown("**The globe** - drag to rotate")
    show_chart(globe_figure())
with m_col:
    st.markdown("**Zoom on Ames** - click a bubble")
    fig_map = map_figure()
    try:
        event = st.plotly_chart(fig_map, on_select="rerun", selection_mode="points",
                                key=f"ins_map_{ss['map_ver']}", width="stretch")
    except TypeError:  # older Streamlit: no click events - use the list above
        st.plotly_chart(fig_map, use_container_width=True)
        event = None
    hit = clicked_name(event) if event is not None else None
    if hit and hit != sel:
        ss["sel_hood"], ss["map_ver"] = hit, ss["map_ver"] + 1
        st.rerun()

note("Bubble <b>size</b> = number of sales, <b>colour</b> = the metric chosen above. "
     "Positions are <b>approximate</b> (the dataset has no coordinates). "
     + (f"Not placed on the map (unknown position): {', '.join(unplaced)}." if unplaced else ""))

# --------------------------------------------------------------------------- selected neighbourhood
row = stats.loc[sel]
section(pretty(sel), f"Rank <b>#{int(row['Rank'])}</b> of {len(stats)} by median price · "
                     f"{int(row['Count'])} sales")
if row["Count"] < 10:
    st.warning(f"Only {int(row['Count'])} sales here - treat these numbers as low-confidence.")


def vs_city(col: str) -> str:
    if col not in city or not city[col]:
        return ""
    return f"{100 * (row[col] / city[col] - 1):+.0f}% vs city"


cards_row([
    ("Median price", usd(row["Median"]), vs_city("Median")),
    ("Price range", f"{usd(row['Min'])} - {usd(row['Max'])}", f"middle 50%: {usd(row['Q1'])} - {usd(row['Q3'])}"),
    ("Price per sq ft", geo.fmt(row.get("PricePerSqFt", np.nan), "usd2"), vs_city("PricePerSqFt")),
])
st.write("")
cards_row([
    ("Avg quality", geo.fmt(row.get("AvgQual", np.nan), "num"), vs_city("AvgQual")),
    ("Avg house age", geo.fmt(row.get("AvgAge", np.nan), "num") + " yrs", vs_city("AvgAge")),
    ("Avg living area", geo.fmt(row.get("AvgArea", np.nan), "num0") + " sq ft", vs_city("AvgArea")),
])

left, right = st.columns(2)
with left:
    sub = raw[raw["Neighborhood"] == sel][TARGET]
    fig = go.Figure()
    fig.add_trace(go.Box(y=raw[TARGET], name="Whole city", marker_color=GRAY, boxpoints=False))
    fig.add_trace(go.Box(y=sub, name=sel, marker_color=TEAL, boxpoints="all", jitter=0.4, pointpos=0))
    fig.update_layout(title="Price distribution vs the whole city", showlegend=False)
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    show_chart(style_figure(fig, 400))
with right:
    near = geo.nearest(stats, sel, 4)
    st.markdown("**Closest neighbourhoods - how prices change over short distances**")
    if near.empty:
        st.caption("No position for this neighbourhood.")
    else:
        shown = near.assign(Neighborhood=near["Neighborhood"].map(pretty),
                            **{"Distance km": near["Distance km"].map(lambda v: f"{v:.1f}"),
                               "Median": near["Median"].map(usd),
                               "Diff %": near["Diff %"].map(lambda v: f"{v:+.0f}%")})
        shown = shown.rename(columns={"Median": "Median price", "Diff %": f"vs {sel}"})
        table(shown)
        far = near.iloc[(near["Diff %"].abs()).argmax()]
        st.caption(f"Within {near['Distance km'].max():.1f} km the price gap reaches "
                   f"{far['Diff %']:+.0f}% ({far['Neighborhood']}).")

# --------------------------------------------------------------------------- compare
section("Compare two places")
others = [n for n in names if n != sel]
other = st.selectbox("Compare with", others, format_func=pretty, key="ins_other")
table(geo.compare(stats, sel, other))
fa, fb = raw[raw["Neighborhood"] == sel][TARGET], raw[raw["Neighborhood"] == other][TARGET]
fig = go.Figure()
fig.add_trace(go.Box(y=fa, name=sel, marker_color=TEAL))
fig.add_trace(go.Box(y=fb, name=other, marker_color=NAVY))
fig.update_layout(title=f"Price: {sel} vs {other}", showlegend=False)
fig.update_yaxes(tickprefix="$", tickformat=",.0f")
show_chart(style_figure(fig, 380))

# --------------------------------------------------------------------------- ranking
section("All neighbourhoods", f"Ranked by {label.lower()} - the selected one is highlighted.")
rk = stats.sort_values(metric_key)
fig = go.Figure(go.Bar(x=rk[metric_key], y=rk.index, orientation="h",
                       marker_color=[ORANGE if n == sel else TEAL for n in rk.index],
                       customdata=rk["Count"],
                       hovertemplate="%{y}<br>%{x:,.1f}<br>%{customdata} sales<extra></extra>"))
fig.update_layout(title=label)
show_chart(style_figure(fig, max(420, 22 * len(rk) + 100)))
spread = stats["Median"].max() / stats["Median"].min()
note(f"The most expensive neighbourhood's median price is <b>{spread:.1f}x</b> the cheapest one's - "
     "location is one of the strongest price drivers in this dataset.")

full = stats.reset_index().rename(columns={"index": "Neighborhood"})
keep = [c for c in ["Neighborhood", "Rank", "Count", "Median", "Mean", "PricePerSqFt", "AvgQual", "AvgAge",
                    "AvgArea"] if c in full.columns]
table(full[keep].round(1).sort_values("Rank"))
