"""Flood risk predictor - Streamlit app.
Run:  streamlit run app.py
Needs flood_model.joblib (created by the notebook) in the same folder.
Optional: results_summary.csv (created by the notebook) for the comparison tab.
"""
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Flood Risk Predictor", page_icon="🌊", layout="wide", initial_sidebar_state="expanded")

# Risk levels: (lower bound of probability, label, colour emoji)
# NOTE: these cut-offs are a design choice, not a scientific fact. Justify them in the report.
LEVELS = [
    (0.70, "Very High", "🔴"),
    (0.50, "High", "🟠"),
    (0.30, "Moderate", "🟡"),
    (0.00, "Low", "🟢"),
]
LEVEL_COLOR = {"Very High": "#C8372D", "High": "#E8832A", "Moderate": "#E2B93B", "Low": "#2E9E6B"}

# Factor groups for the sliders (any factor not listed lands in "Other factors")
GROUPS = [
    ("Climate and water", ["MonsoonIntensity", "ClimateChange", "CoastalVulnerability", "Landslides", "Watersheds"]),
    ("Rivers and infrastructure", ["RiverManagement", "DamsQuality", "DrainageSystems",
                                   "DeterioratingInfrastructure", "TopographyDrainage", "Siltation"]),
    ("Land use and people", ["Deforestation", "Urbanization", "AgriculturalPractices",
                             "Encroachments", "WetlandLoss", "PopulationScore"]),
    ("Governance", ["IneffectiveDisasterPreparedness", "InadequatePlanning", "PoliticalFactors"]),
]


def risk_level(p: float):
    for lo, name, icon in LEVELS:
        if p >= lo:
            return name, icon
    return LEVELS[-1][1], LEVELS[-1][2]


@st.cache_resource
def load_bundle():
    return joblib.load("flood_model.joblib")


try:
    B = load_bundle()
except FileNotFoundError:
    st.error("flood_model.joblib not found. Run the notebook first to train and save the model.")
    st.stop()

FEATURES = B["features"]
fmin, fmax, fmean = B["feat_min"], B["feat_max"], B["feat_mean"]


def preprocess(values: np.ndarray) -> np.ndarray:
    """Same preprocessing as the notebook: clip (IQR bounds) -> standardize."""
    x = np.clip(values, B["clip_low"], B["clip_high"])
    return B["scaler"].transform(pd.DataFrame(x, columns=FEATURES))


def predict(values: np.ndarray) -> np.ndarray:
    return B["model"].predict_proba(preprocess(values))[:, 1]


def linear_coefs(model):
    """Return the coefficient vector if the model (or its base estimator) is linear, else None."""
    for m in (model, getattr(model, "estimator_", None), getattr(model, "base_estimator_", None)):
        if m is not None and hasattr(m, "coef_"):
            return np.ravel(m.coef_)
    return None


def pretty(name: str) -> str:
    out = ""
    for i, ch in enumerate(name):
        out += (" " + ch) if (ch.isupper() and i > 0 and not name[i - 1].isupper()) else ch
    return out


# ---------------------------------------------------------------- look and feel
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&family=Manrope:wght@400;500;600;700&display=swap');
html, body, [class*="st-"], .stMarkdown { font-family: 'Manrope', system-ui, sans-serif; }
h1, h2, h3, .hero-title { font-family: 'Bricolage Grotesque', 'Manrope', sans-serif; letter-spacing: -0.01em; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu, .stDeployButton { display: none !important; }
.block-container { padding-top: 3.6rem; max-width: 1180px; }

.hero { padding: 0.2rem 0 1.1rem 0; }
.stMarkdown .hero p.hero-title { font-size: 2.6rem; font-weight: 700; color: #10323F; margin: 0; line-height: 1.1; }
.stMarkdown .hero p.hero-sub { color: #4A6670; font-size: 1.02rem; margin: 0.35rem 0 0.7rem 0; max-width: 640px; }
.hero svg { display: block; }

[class*="st-key-grp_"] { background: #FFFFFF; border: 1px solid #D5E3E5; border-radius: 6px 14px 6px 14px;
                         padding: 0.9rem 1.1rem 0.4rem 1.1rem; margin-bottom: 0.9rem; }
.stMarkdown p.grp-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 600; font-size: 1.12rem;
             color: #10323F; margin: 0 0 0.3rem 0; }

.st-key-gauge { position: sticky; top: 1.2rem; }
div[data-testid="stColumn"]:has(.st-key-gauge) { align-self: stretch; }
.gauge-card { background: #FFFFFF; border: 1px solid #D5E3E5; border-radius: 14px 6px 14px 6px; padding: 1rem 1.2rem 1rem 1.2rem; color: #10323F; }
.stMarkdown .gauge-card p.gauge-label { font-size: 0.92rem; color: #4A6670; margin: 0; }
.stMarkdown .gauge-card p.gauge-value { font-family: 'Bricolage Grotesque', sans-serif; font-size: 3.1rem; font-weight: 700; line-height: 1.05; margin: 0.1rem 0 0.4rem 0; }
.pill { display: inline-block; color: #fff; font-weight: 700; padding: 0.25rem 0.8rem; border-radius: 999px; font-size: 0.95rem; }
.stMarkdown .gauge-card p.gauge-note { font-size: 0.85rem; color: #4A6670; margin: 0.6rem 0 0 0; }

[data-testid="stSidebar"] { border-right: 1px solid #D5E3E5; }
.stMarkdown p.side-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.15rem; color: #10323F; margin: 0 0 0.2rem 0; }
.side-row { display: flex; justify-content: space-between; padding: 0.28rem 0; border-bottom: 1px solid #E3EDEE; font-size: 0.92rem; }
.side-row span:first-child { color: #4A6670; }
.side-row span:last-child { font-weight: 700; color: #10323F; }
.legend-dot { display: inline-block; width: 0.7rem; height: 0.7rem; border-radius: 50%; margin-right: 0.5rem; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


def gauge_svg(p: float, color: str) -> str:
    """River staff gauge: a vertical ruler whose 'water' rises with the flood probability."""
    top, bottom = 16.0, 344.0
    h = bottom - top

    def y(t):
        return bottom - h * t

    parts = [f'<svg viewBox="0 0 230 360" width="100%" style="max-width:260px;display:block;margin:0 auto" role="img" '
             f'aria-label="Flood probability gauge at {p:.0%}">']
    parts.append(f'<rect x="64" y="{top}" width="42" height="{h}" rx="3" fill="#F4F9F9" stroke="#10323F" stroke-width="1.5"/>')
    wy = y(min(max(p, 0.0), 1.0))
    parts.append(f'<rect x="65" y="{wy:.1f}" width="40" height="{bottom - wy:.1f}" fill="{color}" opacity="0.9"/>')
    # ticks every 10 %, labels every 20 %
    for k in range(11):
        t = k / 10
        long = k % 5 == 0
        parts.append(f'<line x1="{52 if long else 57}" y1="{y(t):.1f}" x2="64" y2="{y(t):.1f}" stroke="#10323F" stroke-width="1.2"/>')
        if k % 2 == 0:
            parts.append(f'<text x="48" y="{y(t) + 4:.1f}" font-size="11" text-anchor="end" fill="#4A6670">{int(t * 100)}%</text>')
    # level bands to the right of the ruler
    edges = [(0.0, 0.30, "Low"), (0.30, 0.50, "Moderate"), (0.50, 0.70, "High"), (0.70, 1.0, "Very High")]
    for lo, hi, name in edges:
        parts.append(f'<rect x="112" y="{y(hi):.1f}" width="9" height="{y(lo) - y(hi):.1f}" fill="{LEVEL_COLOR[name]}"/>')
        parts.append(f'<text x="128" y="{(y(lo) + y(hi)) / 2 + 4:.1f}" font-size="11.5" fill="#10323F">{name}</text>')
    # marker on the band strip
    parts.append(f'<polygon points="124,{wy - 6:.1f} 124,{wy + 6:.1f} 113,{wy:.1f}" fill="#10323F"/>')
    parts.append(f'<line x1="64" y1="{wy:.1f}" x2="112" y2="{wy:.1f}" stroke="#10323F" stroke-width="2"/>')
    parts.append("</svg>")
    return "".join(parts)


HERO_WAVE = (
    '<svg viewBox="0 0 320 14" width="320" height="14" aria-hidden="true">'
    '<path d="M0 7 Q 10 0 20 7 T 40 7 T 60 7 T 80 7 T 100 7 T 120 7 T 140 7 T 160 7 T 180 7 T 200 7 T 220 7 T 240 7 T 260 7 T 280 7 T 300 7 T 320 7" '
    'fill="none" stroke="#1B7F9E" stroke-width="2.5" stroke-linecap="round"/></svg>'
)
st.markdown(
    '<div class="hero"><p class="hero-title">Flood Risk Predictor</p>'
    '<p class="hero-sub">Set the condition of an area, read its flood probability off the gauge, '
    'and see which factors drive the result.</p>' + HERO_WAVE + "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar: model card
with st.sidebar:
    m = B["metrics"]
    st.markdown('<p class="side-title">About the model</p>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-row"><span>Model</span><span>{B["model_name"]}</span></div>'
        f'<div class="side-row"><span>Family</span><span>{B["family"]}</span></div>'
        f'<div class="side-row"><span>Labels used</span><span>{B["label_fraction"]:.0%}</span></div>'
        f'<div class="side-row"><span>Accuracy</span><span>{m["accuracy"]:.1%}</span></div>'
        f'<div class="side-row"><span>F1</span><span>{m["f1"]:.3f}</span></div>'
        f'<div class="side-row"><span>AUC</span><span>{m["auc"]:.3f}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<p class="side-title" style="margin-top:1.4rem">Risk levels</p>', unsafe_allow_html=True)
    bounds = {"Low": f"below {LEVELS[2][0]:.0%}", "Moderate": f"{LEVELS[2][0]:.0%} to {LEVELS[1][0]:.0%}",
              "High": f"{LEVELS[1][0]:.0%} to {LEVELS[0][0]:.0%}", "Very High": f"{LEVELS[0][0]:.0%} and above"}
    st.markdown(
        "".join(
            f'<div class="side-row"><span><span class="legend-dot" style="background:{LEVEL_COLOR[n]}"></span>{n}</span>'
            f"<span>{bounds[n]}</span></div>"
            for _, n, _ in reversed(LEVELS)
        ),
        unsafe_allow_html=True,
    )
    st.caption("The model itself decides flood / no flood at 50%. The four levels are a reading aid.")

tab1, tab2, tab3 = st.tabs(["Single area", "Batch (CSV)", "Semi-supervised methods"])

# ---------------------------------------------------------------- single prediction
for i, f in enumerate(FEATURES):
    st.session_state.setdefault(f, int(min(max(round(fmean[i]), fmin[i]), fmax[i])))


def set_preset(kind: str):
    rng = np.random.default_rng()
    for i, f in enumerate(FEATURES):
        lo, hi, mu = int(fmin[i]), int(fmax[i]), float(fmean[i])
        if kind == "low":
            v = round(mu - 2.5)
        elif kind == "high":
            v = round(mu + 2.5)
        elif kind == "random":
            v = int(rng.integers(lo, hi + 1))
        else:
            v = round(mu)
        st.session_state[f] = int(min(max(v, lo), hi))


with tab1:
    pc = st.columns([1, 1, 1, 1, 3])
    pc[0].button("Calm area", on_click=set_preset, args=("low",), use_container_width=True)
    pc[1].button("Average", on_click=set_preset, args=("avg",), use_container_width=True)
    pc[2].button("Stressed area", on_click=set_preset, args=("high",), use_container_width=True)
    pc[3].button("Random", on_click=set_preset, args=("random",), use_container_width=True)

    left, right = st.columns([3, 2], gap="large")

    with left:
        listed = {f for _, fs in GROUPS for f in fs}
        groups = [(t, [f for f in fs if f in FEATURES]) for t, fs in GROUPS]
        other = [f for f in FEATURES if f not in listed]
        if other:
            groups.append(("Other factors", other))
        for gi, (title, feats) in enumerate(groups):
            if not feats:
                continue
            with st.container(key=f"grp_{gi}"):
                st.markdown(f'<p class="grp-title">{title}</p>', unsafe_allow_html=True)
                cols = st.columns(3)
                for j, f in enumerate(feats):
                    i = FEATURES.index(f)
                    with cols[j % 3]:
                        st.slider(pretty(f), int(fmin[i]), int(fmax[i]), key=f)

    vals = [st.session_state[f] for f in FEATURES]
    x_raw = np.array([vals], dtype=float)
    p = float(predict(x_raw)[0])
    name, icon = risk_level(p)
    color = LEVEL_COLOR[name]
    verdict = "Flood (class 1)" if p >= 0.5 else "No flood (class 0)"

    with right:
        with st.container(key="gauge"):
            st.markdown(
                '<div class="gauge-card">'
                '<p class="gauge-label">Flood probability</p>'
                f'<p class="gauge-value">{p:.1%}</p>'
                f'<span class="pill" style="background:{color}">{name} risk</span>'
                f'{gauge_svg(p, color)}'
                f'<p class="gauge-note">Model decision at 50%: <b>{verdict}</b></p>'
                "</div>",
                unsafe_allow_html=True,
            )

    # ---- explanation of the prediction
    st.subheader("Why this risk?")
    coefs = linear_coefs(B["model"])
    if coefs is None:
        st.info("Factor-level explanation is available only for linear models (e.g. Logistic Regression).")
    else:
        z = preprocess(x_raw)[0]               # standardized values (0 = average area)
        contrib = coefs * z                    # contribution to the log-odds vs an average area
        ex = (pd.DataFrame({"Factor": [pretty(f) for f in FEATURES], "Contribution": contrib})
              .sort_values("Contribution", ascending=False))
        up = ex[ex["Contribution"] > 0].head(5)
        down = ex[ex["Contribution"] < 0].sort_values("Contribution").head(3)

        a, b = st.columns(2)
        with a:
            st.markdown("**Factors pushing the risk up**")
            if up.empty:
                st.write("None: every factor is at or below the average area.")
            else:
                st.bar_chart(up.set_index("Factor")["Contribution"], horizontal=True, color="#C8372D")
        with b:
            st.markdown("**Factors pulling the risk down**")
            if down.empty:
                st.write("None: every factor is at or above the average area.")
            else:
                st.bar_chart(down.set_index("Factor")["Contribution"], horizontal=True, color="#2E9E6B")
        st.caption(
            "Contribution = model coefficient × standardized factor value: how much each factor moves "
            "the log-odds of flooding compared with an average area. It describes the model, not a proven cause."
        )

# ---------------------------------------------------------------- batch prediction
with tab2:
    st.write(f"Upload a CSV with these {len(FEATURES)} columns (extra columns are ignored):")
    st.code(", ".join(FEATURES), language=None)
    up_file = st.file_uploader("CSV file", type="csv")
    if up_file is not None:
        d = pd.read_csv(up_file)
        missing = [c for c in FEATURES if c not in d.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            d["flood_probability"] = predict(d[FEATURES].values.astype(float))
            d["prediction"] = np.where(d["flood_probability"] >= 0.5, "Flood", "No flood")
            d["risk_level"] = d["flood_probability"].apply(lambda p: risk_level(p)[0])
            st.dataframe(d, use_container_width=True)
            st.bar_chart(d["risk_level"].value_counts().reindex([l[1] for l in reversed(LEVELS)]).fillna(0))
            st.download_button("Download results", d.to_csv(index=False).encode(), "predictions.csv", "text/csv")

# ---------------------------------------------------------------- semi-supervised methods comparison
with tab3:
    st.subheader("Comparison of the semi-supervised methods")
    if not os.path.exists("results_summary.csv"):
        st.info("results_summary.csv not found. Run the notebook (section 8) to create it.")
    else:
        S = pd.read_csv("results_summary.csv")
        S["label %"] = (S["frac"] * 100).round().astype(int)

        # best configuration of each family = highest mean F1 over all label fractions
        best = (S.groupby(["family", "model"])["f1_mean"].mean().reset_index()
                .sort_values("f1_mean", ascending=False).groupby("family").head(1))
        st.markdown("**Best configuration of each method** (mean F1 over all label fractions)")
        st.dataframe(best.rename(columns={"f1_mean": "mean F1"}).round(4), hide_index=True)

        curve = pd.DataFrame({
            f"{fam}: {mdl}": S[S["model"] == mdl].set_index("label %")["f1_mean"]
            for fam, mdl in best[["family", "model"]].values
        }).sort_index()
        st.markdown("**F1 on the test set vs. % of labeled training data**")
        st.line_chart(curve)

        by_frac = S.pivot_table(index="family", columns="label %", values="f1_mean", aggfunc="max").round(4)
        st.markdown("**Best F1 of each method at each label fraction**")
        st.dataframe(by_frac)

        top = best.sort_values("f1_mean", ascending=False).iloc[0]
        lo, hi = int(S["label %"].min()), int(S["label %"].max())
        f_lo = S[(S["model"] == top["model"]) & (S["label %"] == lo)]["f1_mean"].iloc[0]
        f_hi = S[(S["model"] == top["model"]) & (S["label %"] == hi)]["f1_mean"].iloc[0]
        st.success(
            f"Best method: **{top['model']}** (mean F1 {top['f1_mean']:.4f}). "
            f"With only {lo}% of the labels it reaches F1 {f_lo:.3f}, and with {hi}% it reaches {f_hi:.3f}."
        )

        with st.expander("All models × label fraction (F1, mean over random label masks)"):
            st.dataframe(S.pivot(index=["family", "model"], columns="label %", values="f1_mean").round(4))
