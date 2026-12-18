"""
Bike Rental Demand Forecasting & AI Marketing Agent — interactive dashboard
Data: UCI Bike Sharing Dataset (Capital Bikeshare, Washington D.C., 2011–2012)
Outputs: Google Colab forecasting notebook (Bike_Forecasting_Results.xlsx) + Make.com Marketing_Log sheet
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Bike Demand Forecasting Dashboard", page_icon="🚲", layout="wide")

DATA = Path(__file__).parent / "data"
WORKBOOK = DATA / "Bike_Forecasting_Results.xlsx"
HOURLY_CSV = DATA / "hour.csv"

# ---- Colours (validated categorical order; status colours reserved for states) ----
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#ececec", "#bdbdbd"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BAND = "rgba(37,125,224,0.15)"
GOOD, WARNING, CRITICAL = "#0aac23", "#fbb315", "#dc3c3d"
MODEL_COLORS = {"SARIMA": BLUE, "Holt-Winters (ETS)": ORANGE,
                "Moving Average (7-day)": AQUA, "Seasonal Naive": YELLOW}
BLUE_SCALE = [[0, "#cce3fd"], [0.25, "#84b9f3"], [0.5, "#338ced"], [0.75, "#1b64be"], [1, "#0e3d7e"]]


# ---------------------------------------------------------------- helpers
def style(fig, height=380, x_title=None, y_title=None, hover="x unified"):
    fig.update_layout(
        template="plotly_white", height=height, hovermode=hover,
        margin=dict(l=10, r=10, t=30, b=10), font=dict(color=INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(title=y_title, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def show(fig):
    try:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def to_bool(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def to_num(v, default=np.nan):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def status_chip(ok, good_text, bad_text, warn=False):
    if ok:
        return f":green[✅ {good_text}]"
    return f":orange[⚠️ {bad_text}]" if warn else f":red[⛔ {bad_text}]"


# ---------------------------------------------------------------- data
@st.cache_data
def load_results():
    x = pd.ExcelFile(WORKBOOK)
    daily = x.parse("Daily Data", parse_dates=["date"])
    metrics = x.parse("Daily Model Evaluation").sort_values("RMSE").reset_index(drop=True)
    holdout = x.parse("Daily Holdout Predictions", parse_dates=["date"])
    fc7 = x.parse("7-Day Daily Forecast", parse_dates=["date"])
    fc_h = x.parse("15-Day Hourly Forecast")
    fc_h["datetime"] = pd.to_datetime(fc_h["datetime"])
    fc_h = fc_h[["datetime", "forecast", "lower_95", "upper_95"]].copy()
    fc_h["date"] = fc_h["datetime"].dt.normalize()
    fc_h["hour"] = fc_h["datetime"].dt.hour
    totals = x.parse("15-Day Daily Totals")
    totals["date"] = pd.to_datetime(totals["date"])
    decomp = x.parse("Decomposition", parse_dates=["date"])
    di = x.parse("Decision Indicators")
    decision = dict(zip(di.iloc[:, 0].astype(str), di.iloc[:, 1]))
    return daily, metrics, holdout, fc7, fc_h, totals, decomp, decision


@st.cache_data
def load_hourly():
    h = pd.read_csv(HOURLY_CSV, parse_dates=["dteday"])
    h["datetime"] = h["dteday"] + pd.to_timedelta(h["hr"], unit="h")
    return h


@st.cache_data(ttl=300)
def load_marketing_log(url):
    return pd.read_csv(url)


daily, metrics, holdout, fc7, fc_h, totals, decomp, decision = load_results()
hourly = load_hourly()
best = metrics.iloc[0]
pct = to_num(decision.get("pct_change_vs_baseline"))
dec_thr = to_num(decision.get("decline_threshold"), -10.0)
sur_thr = to_num(decision.get("surge_threshold"), 10.0)
alert_type = str(decision.get("alert_type", "NORMAL"))
reliable = to_bool(decision.get("forecast_reliable"))
ROUTE = {"DEMAND_DECLINE": "Route A – demand-boost campaign",
         "DEMAND_SURGE": "Route B – peak-management campaign",
         "NORMAL": "Route C – routine marketing calendar"}

# ---------------------------------------------------------------- header
st.title("🚲 Bike Rental Demand Forecasting & AI Marketing Agent")
st.caption("Capital Bikeshare, Washington D.C. · UCI Bike Sharing Dataset 2011–2012 · "
           f"forecast run {decision.get('run_timestamp', '')} · model {decision.get('best_model', best['Model'])}")

tabs = st.tabs(["Overview", "Historical data", "Trends & seasonality", "Model comparison",
                "Forecasts", "Alerts & conditions", "AI agent"])

# ================================================================ 1. OVERVIEW
with tabs[0]:
    y11 = daily.loc[daily["yr"] == 0, "cnt"].sum()
    y12 = daily.loc[daily["yr"] == 1, "cnt"].sum()
    k = st.columns(6)
    k[0].metric("Total rentals 2011–12", f"{daily['cnt'].sum():,.0f}")
    k[1].metric("Average per day", f"{daily['cnt'].mean():,.0f}")
    k[2].metric("Growth 2012 vs 2011", f"{(y12 / y11 - 1) * 100:.1f}%")
    k[3].metric(f"Best model · WAPE {best['WAPE (%)']:.1f}%", best["Model"])
    k[4].metric("Forecast avg/day (next 15 days)", f"{to_num(decision.get('forecast_avg_daily')):,.0f}")
    k[5].metric(f"Change vs baseline · {alert_type}", f"{pct:+.2f}%")

    msg = (f"**{alert_type}** – demand {pct:+.2f}% vs {decision.get('baseline_used', 'baseline')} "
           f"(thresholds {dec_thr:.0f}% / +{sur_thr:.0f}%). Make.com sends **{ROUTE.get(alert_type, alert_type)}**; "
           "the marketing manager must approve before anything launches.")
    (st.warning if alert_type != "NORMAL" else st.info)(msg)

    st.subheader("Last 60 days and the next 7 days")
    recent = daily[daily["date"] > daily["date"].max() - pd.Timedelta(days=60)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc7["date"].tolist() + fc7["date"].tolist()[::-1],
                             y=fc7["upper_95"].tolist() + fc7["lower_95"].tolist()[::-1],
                             fill="toself", fillcolor=BAND, line=dict(width=0), mode="lines", name="95% interval",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=recent["date"], y=recent["cnt"], name="Actual rentals",
                             line=dict(color=INK, width=2)))
    fig.add_trace(go.Scatter(x=fc7["date"], y=fc7["forecast"], name=f"Forecast ({best['Model']})",
                             line=dict(color=BLUE, width=2, dash="dash"), mode="lines+markers",
                             marker=dict(size=8)))
    show(style(fig, 360, y_title="Rentals per day"))
    st.caption("The dip in late December is the holiday period; the shaded band is the model's 95% interval.")

# ================================================================ 2. HISTORICAL DATA
with tabs[1]:
    f1, f2, f3 = st.columns([2, 1, 2])
    dmin, dmax = daily["date"].min().date(), daily["date"].max().date()
    rng = f1.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    grain = f2.selectbox("Granularity", ["Daily", "Weekly", "Monthly"])
    riders = f3.multiselect("Rider type", ["Total (cnt)", "Registered", "Casual"], default=["Total (cnt)"])
    start, end = (rng if isinstance(rng, (list, tuple)) and len(rng) == 2 else (dmin, dmax))
    sel = daily[(daily["date"].dt.date >= start) & (daily["date"].dt.date <= end)].set_index("date")
    rule = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[grain]
    agg = sel[["cnt", "registered", "casual"]].resample(rule).sum()
    cols = {"Total (cnt)": ("cnt", INK), "Registered": ("registered", BLUE), "Casual": ("casual", ORANGE)}

    fig = go.Figure()
    for r in riders:
        c, colr = cols[r]
        fig.add_trace(go.Scatter(x=agg.index, y=agg[c], name=r, line=dict(color=colr, width=2)))
    if grain == "Daily" and "Total (cnt)" in riders:
        fig.add_trace(go.Scatter(x=agg.index, y=agg["cnt"].rolling(30).mean(), name="30-day average (total)",
                                 line=dict(color=AQUA, width=2)))
    show(style(fig, 380, y_title={"Daily": "Rentals per day", "Weekly": "Rentals per week", "Monthly": "Rentals per month"}[grain]))

    st.subheader("Monthly rentals, 2011 vs 2012")
    m = daily.groupby(["yr", "mnth"])["cnt"].sum().reset_index()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = go.Figure()
    for yr, colr, label in [(0, ORANGE, "2011"), (1, BLUE, "2012")]:
        d = m[m["yr"] == yr]
        fig.add_trace(go.Bar(x=[months[i - 1] for i in d["mnth"]], y=d["cnt"], name=label, marker_color=colr))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    show(style(fig, 340, y_title="Rentals per month", hover="x unified"))
    st.caption(f"Every month of 2012 beat 2011; total growth {(y12 / y11 - 1) * 100:.1f}%.")

    with st.expander("Descriptive statistics and data table"):
        c1, c2 = st.columns([1, 2])
        c1.dataframe(sel[["cnt", "casual", "registered", "temp_c", "hum_pct", "wind_kmh"]].describe().round(1))
        with c2:
            table(sel.reset_index()[["date", "cnt", "casual", "registered", "season_name", "weather_name",
                                     "temp_c", "workingday"]], height=300)
        st.download_button("Download selected daily data (CSV)", sel.reset_index().to_csv(index=False),
                           "daily_data.csv", "text/csv")

# ================================================================ 3. TRENDS & SEASONALITY
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average rentals by hour and weekday")
        days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
        hm = hourly.pivot_table(index="weekday", columns="hr", values="cnt", aggfunc="mean")
        fig = go.Figure(go.Heatmap(z=hm.values, x=list(range(24)), y=days, colorscale=BLUE_SCALE,
                                   colorbar=dict(title="Avg rides"),
                                   hovertemplate="%{y} %{x}:00<br>%{z:.0f} rides/hour<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        show(style(fig, 360, x_title="Hour of day", hover="closest"))
        st.caption("Weekday peaks at 08:00 and 17:00 (commuters); weekends peak around midday.")
    with c2:
        st.subheader("Hourly profile: working days vs weekends/holidays")
        prof = hourly.groupby(["workingday", "hr"])["cnt"].mean().reset_index()
        fig = go.Figure()
        for wd, colr, label in [(1, BLUE, "Working day"), (0, ORANGE, "Weekend / holiday")]:
            d = prof[prof["workingday"] == wd]
            fig.add_trace(go.Scatter(x=d["hr"], y=d["cnt"], name=label, line=dict(color=colr, width=2)))
        show(style(fig, 360, x_title="Hour of day", y_title="Average rentals per hour"))

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Daily rentals by season")
        order = ["Spring", "Summer", "Fall", "Winter"]
        fig = go.Figure()
        for s in order:
            fig.add_trace(go.Box(y=daily.loc[daily["season_name"] == s, "cnt"], name=s,
                                 marker_color=BLUE, line=dict(width=1.5), showlegend=False))
        show(style(fig, 340, y_title="Rentals per day", hover="closest"))
    with c4:
        st.subheader("Daily rentals by weather")
        fig = go.Figure()
        for w in daily["weather_name"].dropna().unique():
            fig.add_trace(go.Box(y=daily.loc[daily["weather_name"] == w, "cnt"], name=w,
                                 marker_color=BLUE, line=dict(width=1.5), showlegend=False))
        show(style(fig, 340, y_title="Rentals per day", hover="closest"))

    st.subheader("STL decomposition (weekly period)")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=("Observed", "Trend", "Weekly seasonal", "Residual"))
    for i, (col, colr) in enumerate([("observed", INK), ("trend", BLUE), ("seasonal_weekly", ORANGE),
                                     ("residual", MUTED)], start=1):
        fig.add_trace(go.Scatter(x=decomp["date"], y=decomp[col], name=col, line=dict(color=colr, width=1.5),
                                 showlegend=False), row=i, col=1)
    style(fig, 640)
    fig.update_annotations(font=dict(size=13, color=INK), x=0, xanchor="left")
    show(fig)
    st.caption("Trend shows growth plus the summer peak / winter trough; the weekly component is small "
               "compared with the trend; residual spikes are weather events (e.g. 29 Oct 2012, Hurricane Sandy).")

# ================================================================ 4. MODEL COMPARISON
with tabs[3]:
    st.subheader("Accuracy on the December 2012 hold-out (30 days)")
    show_m = metrics.copy()
    show_m.insert(0, "Rank", range(1, len(show_m) + 1))
    table(show_m.style.format({c: "{:,.2f}" for c in ["MAE", "RMSE", "MAPE (%)", "WAPE (%)", "MdAPE (%)"]})
          .apply(lambda r: ["background-color: #e8f1fc" if r.name == 0 else "" for _ in r], axis=1),
          hide_index=True)
    st.caption("MAPE is inflated by very low holiday demand (e.g. 441 rides on 26 Dec), so WAPE and RMSE "
               "are the fairer comparison. Lowest RMSE selects the model.")

    c1, c2 = st.columns([1, 2])
    with c1:
        metric = st.selectbox("Metric", ["RMSE", "MAE", "WAPE (%)", "MdAPE (%)", "MAPE (%)"])
        d = metrics.sort_values(metric)
        fig = go.Figure(go.Bar(x=d[metric], y=d["Model"], orientation="h",
                               marker_color=[MODEL_COLORS.get(mm, BLUE) for mm in d["Model"]],
                               text=d[metric].round(1), textposition="outside",
                               hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
        fig.update_traces(texttemplate="%{x:,.1f}", cliponaxis=False)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, d[metric].max() * 1.25])
        show(style(fig, 320, x_title=metric, hover="closest"))
    with c2:
        models = [mm for mm in MODEL_COLORS if mm in holdout.columns]
        pick = st.multiselect("Models to plot", models, default=[best["Model"], "Seasonal Naive"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=holdout["date"], y=holdout["actual"], name="Actual",
                                 line=dict(color=INK, width=2.5), mode="lines+markers", marker=dict(size=8)))
        for mm in pick:
            fig.add_trace(go.Scatter(x=holdout["date"], y=holdout[mm], name=mm,
                                     line=dict(color=MODEL_COLORS[mm], width=2, dash="dash")))
        show(style(fig, 360, y_title="Rentals per day"))

    st.subheader(f"Forecast errors of {best['Model']} (actual − forecast)")
    err = holdout["actual"] - holdout[best["Model"]]
    fig = go.Figure(go.Bar(x=holdout["date"], y=err, marker_color=[BLUE if e >= 0 else ORANGE for e in err],
                           hovertemplate="%{x|%d %b}: %{y:+,.0f}<extra></extra>"))
    fig.add_hline(y=0, line_color=AXIS)
    show(style(fig, 280, y_title="Error (rides)", hover="closest"))
    st.caption("Above zero = model under-forecast; below zero = over-forecast. The large over-forecasts are "
               "Christmas week.")

# ================================================================ 5. FORECASTS
with tabs[4]:
    view = st.radio("Forecast", ["15-day hourly", "7-day daily"], horizontal=True)
    if view == "7-day daily":
        hist = daily[daily["date"] > daily["date"].max() - pd.Timedelta(days=30)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fc7["date"].tolist() + fc7["date"].tolist()[::-1],
                                 y=fc7["upper_95"].tolist() + fc7["lower_95"].tolist()[::-1],
                                 fill="toself", fillcolor=BAND, line=dict(width=0), mode="lines", name="95% interval",
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=hist["date"], y=hist["cnt"], name="Actual", line=dict(color=INK, width=2)))
        fig.add_trace(go.Scatter(x=fc7["date"], y=fc7["forecast"], name="Forecast", mode="lines+markers",
                                 line=dict(color=BLUE, width=2, dash="dash"), marker=dict(size=8)))
        show(style(fig, 380, y_title="Rentals per day"))
        table(fc7.assign(date=fc7["date"].dt.date), hide_index=True)
    else:
        last_week = hourly[hourly["datetime"] > hourly["datetime"].max() - pd.Timedelta(days=7)]
        show_band = st.checkbox("Show 95% interval", value=False,
                                help="The hourly interval widens to several thousand rides by day 15, "
                                     "which flattens the chart.")
        fig = go.Figure()
        if show_band:
            fig.add_trace(go.Scatter(x=fc_h["datetime"].tolist() + fc_h["datetime"].tolist()[::-1],
                                     y=fc_h["upper_95"].tolist() + fc_h["lower_95"].tolist()[::-1],
                                     fill="toself", fillcolor=BAND, line=dict(width=0), mode="lines",
                                     name="95% interval", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=last_week["datetime"], y=last_week["cnt"], name="Actual (last 7 days)",
                                 line=dict(color=INK, width=1.5)))
        fig.add_trace(go.Scatter(x=fc_h["datetime"], y=fc_h["forecast"], name="Hourly forecast",
                                 line=dict(color=BLUE, width=2)))
        show(style(fig, 380, y_title="Rentals per hour"))
        st.caption("Limitation: the hourly forecast loses its daily commuter pattern and flattens after the "
                   "first days, and its 95% interval widens quickly — treat later days as indicative only.")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Forecast by hour and date")
            hm = fc_h.pivot_table(index="hour", columns="date", values="forecast")
            fig = go.Figure(go.Heatmap(z=hm.values, x=[d.strftime("%d %b") for d in hm.columns], y=hm.index,
                                       colorscale=BLUE_SCALE, colorbar=dict(title="Rides/h"),
                                       hovertemplate="%{x} %{y}:00<br>%{z:.0f} rides<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            show(style(fig, 420, y_title="Hour of day", hover="closest"))
        with c2:
            st.subheader("Daily totals and peak hour")
            fig = go.Figure(go.Bar(x=totals["date"], y=totals["forecast_total"], marker_color=BLUE,
                                   customdata=np.stack([totals["peak_hour"], totals["peak_hour_value"]], axis=-1),
                                   hovertemplate="%{x|%a %d %b}: %{y:,.0f} rides<br>peak %{customdata[0]}:00 "
                                                 "(%{customdata[1]} rides)<extra></extra>"))
            show(style(fig, 420, y_title="Forecast rides per day", hover="closest"))
        st.download_button("Download 15-day hourly forecast (CSV)", fc_h.to_csv(index=False),
                           "forecast_15day_hourly.csv", "text/csv")

# ================================================================ 6. ALERTS & CONDITIONS
with tabs[5]:
    st.subheader("Trigger conditions sent to Make.com")
    st.markdown(f"Current status: **{alert_type}** · severity **{decision.get('severity', '')}** · "
                f"Make.com route: **{ROUTE.get(alert_type, alert_type)}**")

    fig = go.Figure()
    lo, hi = min(-30, pct - 5), max(30, pct + 5)
    fig.add_shape(type="rect", x0=lo, x1=dec_thr, y0=0, y1=1, fillcolor="rgba(220,60,61,0.10)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=dec_thr, x1=sur_thr, y0=0, y1=1, fillcolor="#f2f2f2", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=sur_thr, x1=hi, y0=0, y1=1, fillcolor="rgba(251,179,21,0.15)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=[pct], y=[0.5], mode="markers+text", marker=dict(size=18, color=BLUE, symbol="diamond"),
                             text=[f"{pct:+.2f}%"], textposition="top center", textfont=dict(color=INK, size=13), cliponaxis=False, name="Forecast change",
                             hovertemplate="Change vs baseline: %{x:+.2f}%<extra></extra>"))
    for xv, label in [((lo + dec_thr) / 2, "DEMAND_DECLINE"), ((dec_thr + sur_thr) / 2, "NORMAL"),
                      ((sur_thr + hi) / 2, "DEMAND_SURGE")]:
        fig.add_annotation(x=xv, y=0.12, text=label, showarrow=False, font=dict(color=MUTED, size=12))
    fig.update_yaxes(visible=False, range=[0, 1])
    fig.update_xaxes(range=[lo, hi], ticksuffix="%")
    show(style(fig, 200, x_title="Forecast demand change vs baseline", hover="closest"))

    wape = to_num(best["WAPE (%)"])
    rows = [
        ("Demand decline", f"change ≤ {dec_thr:.0f}%", f"{pct:+.2f}%",
         status_chip(pct > dec_thr, "not triggered", "TRIGGERED → Route A", warn=True)),
        ("Demand surge", f"change ≥ +{sur_thr:.0f}%", f"{pct:+.2f}%",
         status_chip(pct < sur_thr, "not triggered", "TRIGGERED → Route B", warn=True)),
        ("Forecast reliable", "WAPE < 25%", f"{wape:.1f}%",
         status_chip(reliable, "reliable", "below reliability limit – plan is advisory", warn=True)),
        ("Human approval", "alert or unreliable forecast",
         str(to_bool(decision.get("requires_human_approval"))),
         ":orange[⚠️ required – manager approves in Marketing_Log]"
         if to_bool(decision.get("requires_human_approval")) else ":green[✅ not required]"),
        ("Valid payload", "forecast_horizon_hours = 360", str(decision.get("forecast_horizon_hours", "")),
         status_chip(str(decision.get("forecast_horizon_hours", "")).startswith("360"), "valid", "invalid")),
    ]
    for r in rows:
        a, b, c, d = st.columns([1.2, 1.4, 0.8, 2])
        a.markdown(f"**{r[0]}**")
        b.markdown(r[1])
        c.markdown(r[2])
        d.markdown(r[3])
    st.caption(f"Baseline used: {decision.get('baseline_used', '')} (the last actual week is Christmas, so the "
               "same period last year is the fairer comparison).")

    with st.expander("What-if: try different thresholds (simulation only – nothing is sent)"):
        s1, s2 = st.columns(2)
        t_dec = s1.slider("Decline threshold (%)", -30.0, 0.0, float(dec_thr), 0.5)
        t_sur = s2.slider("Surge threshold (%)", 0.0, 30.0, float(sur_thr), 0.5)
        sim = "DEMAND_DECLINE" if pct <= t_dec else "DEMAND_SURGE" if pct >= t_sur else "NORMAL"
        st.markdown(f"With these thresholds the forecast ({pct:+.2f}%) would be **{sim}** → **{ROUTE[sim]}**.")

# ================================================================ 7. AI AGENT
with tabs[6]:
    st.subheader("AI Marketing Agent (Make.com)")
    st.markdown(
        "Colab sends the forecast to a Make.com webhook. Filters check the objective conditions, the **AI agent** "
        "turns the numbers into a 15-day marketing plan, every plan is logged to the **Marketing_Log** Google "
        "Sheet as *Pending approval*, and the marketing manager approves or rejects it. "
        "The agent may only use the forecast numbers it receives.")

    url = ""
    try:
        url = st.secrets.get("MARKETING_LOG_CSV_URL", "")
    except Exception:
        url = ""
    src1, src2 = st.columns(2)
    url = src1.text_input("Marketing_Log CSV link (Google Sheets → File → Share → Publish to web → CSV)",
                          value=url, type="password")
    upload = src2.file_uploader("…or upload Marketing_Log as CSV", type="csv")

    log = None
    if upload is not None:
        log = pd.read_csv(upload)
    elif url:
        try:
            log = load_marketing_log(url)
        except Exception as e:
            st.error(f"Could not read the sheet link: {e}")

    if log is None or log.empty:
        st.info("Connect the Marketing_Log sheet (link or CSV upload) to see the agent's latest plan. "
                "Below is the forecast information the agent receives.")
    else:
        log = log.dropna(how="all")
        labels = [f"{r.get('Run_Time', '')} · {r.get('Alert_Type', '')} · {r.get('Run_Type', '')}"
                  for _, r in log.iterrows()]
        i = st.selectbox("Agent run", range(len(log)), index=len(log) - 1, format_func=lambda j: labels[j])
        run = log.iloc[i]
        status = str(run.get("Status", ""))
        badge = {"Approved": ":green[✅ Approved]", "Sent to campaign team": ":green[✅ Sent to campaign team]",
                 "Rejected": ":red[⛔ Rejected]"}.get(status, f":orange[⏳ {status or 'Pending approval'}]")
        st.markdown(f"### {run.get('Headline', 'Marketing plan')}")
        st.markdown(f"{badge} · approved by {run.get('Approved_By', '—') if pd.notna(run.get('Approved_By')) else '—'}")
        a, b = st.columns(2)
        with a:
            st.markdown("**Demand outlook**")
            st.write(run.get("Demand_Outlook", run.get("AI_Marketing_Plan", "")))
            st.markdown("**Risks**")
            st.write(run.get("Risks", ""))
        with b:
            st.markdown("**15-day marketing calendar**")
            st.text(str(run.get("Campaign_Calendar", "")))
            st.markdown("**Draft copy**")
            st.text(str(run.get("Draft_Copy", "")))
        with st.expander("All agent runs"):
            table(log, hide_index=True)

    st.markdown("#### Forecast facts passed to the agent")
    facts = {k: decision.get(k) for k in ["run_type", "alert_type", "severity", "pct_change_vs_baseline",
                                          "baseline_used", "forecast_avg_daily", "forecast_total_15d",
                                          "busiest_day", "quietest_day", "peak_hour_datetime", "peak_hour_value",
                                          "forecast_reliable", "requires_human_approval", "best_model"]}
    table(pd.DataFrame({"field": list(facts), "value": [str(v) for v in facts.values()]}), hide_index=True)

st.divider()
st.caption("Forecasts are estimates with uncertainty, not guarantees. Marketing actions require human approval. "
           "Data: UCI Machine Learning Repository – Bike Sharing Dataset (Fanaee-T & Gama, 2013).")
