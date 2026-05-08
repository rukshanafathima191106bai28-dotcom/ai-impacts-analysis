"""
Student Performance Predictor
Glass-morphism UI | Naive Bayes + Agglomerative Clustering
Run: streamlit run app.py
"""

import time, warnings, numpy as np, pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────
st.set_page_config(page_title="EduPredict AI", page_icon="🎓",
                   layout="centered", initial_sidebar_state="collapsed")

# ══════════════════════════════════════════════════════════
# FULL CSS — gradient + glass + animations
# ══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

*, html, body {
    font-family: 'Inter', sans-serif !important;
    box-sizing: border-box;
}

/* ── page background gradient ── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #e0e7ff 0%, #f0fdf4 40%, #fdf4ff 70%, #fff7ed 100%);
    min-height: 100vh;
}
[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="collapsedControl"] { display:none !important; }
.block-container { max-width:720px !important; padding:0 1rem 3rem !important; margin:0 auto !important; }

/* ── glass card base ── */
.glass {
    background: rgba(255,255,255,0.55);
    backdrop-filter: blur(18px) saturate(180%);
    -webkit-backdrop-filter: blur(18px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.75);
    border-radius: 20px;
    box-shadow: 0 8px 32px rgba(99,102,241,0.10), 0 1.5px 6px rgba(0,0,0,0.04);
}
.glass-dark {
    background: rgba(255,255,255,0.72);
    backdrop-filter: blur(24px);
    border: 1px solid rgba(200,210,255,0.5);
    border-radius: 16px;
    box-shadow: 0 4px 20px rgba(99,102,241,0.08);
}

/* ── SPLASH ── */
.splash-outer {
    display:flex; flex-direction:column; align-items:center;
    justify-content:center; min-height:88vh; text-align:center; gap:1.1rem;
    animation: fadeIn 0.8s ease;
}
.splash-logo { font-size:5rem; line-height:1; animation: pulse 2s infinite; }
.splash-title {
    font-size:2.4rem; font-weight:800; letter-spacing:-.03em;
    background: linear-gradient(135deg,#6366f1,#8b5cf6,#06b6d4);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    margin:0;
}
.splash-sub { color:#64748b; font-size:.97rem; max-width:340px; line-height:1.6; margin:0; }
.splash-badge-row { display:flex; gap:.6rem; justify-content:center; flex-wrap:wrap; }
.sbadge {
    padding:.28rem .9rem; border-radius:999px; font-size:.76rem; font-weight:600;
    letter-spacing:.04em; border:1.5px solid;
}
.sbadge-nb  { background:#ede9fe; color:#7c3aed; border-color:#c4b5fd; }
.sbadge-cl  { background:#e0f2fe; color:#0369a1; border-color:#7dd3fc; }
.splash-progress {
    width:240px; height:4px; background:rgba(99,102,241,.15);
    border-radius:4px; overflow:hidden; margin-top:.4rem;
}
.splash-bar {
    height:100%; border-radius:4px;
    background:linear-gradient(90deg,#6366f1,#8b5cf6,#06b6d4);
    transition: width .12s linear;
}
.splash-tip { color:#94a3b8; font-size:.77rem; margin-top:.2rem; }

/* ── PAGE HEADER ── */
.page-header {
    text-align:center; padding:2rem 0 1.4rem; animation:slideUp .5s ease;
}
.page-header h1 {
    font-size:1.7rem; font-weight:800; letter-spacing:-.025em; color:#1e1b4b; margin:0 0 .3rem;
}
.page-header p { color:#64748b; font-size:.88rem; margin:0; }

/* ── FORM CARD ── */
.form-wrap {
    padding:1.6rem 1.8rem 1.2rem; margin-bottom:1rem; animation:slideUp .45s ease;
}
.form-section-title {
    font-size:.68rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase;
    color:#7c3aed; margin:0 0 .9rem; display:flex; align-items:center; gap:.4rem;
}

/* ── STREAMLIT INPUT OVERRIDES ── */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background: rgba(255,255,255,0.8) !important;
    border: 1.5px solid rgba(167,139,250,0.4) !important;
    border-radius: 10px !important;
    color: #1e1b4b !important;
    font-size: .88rem !important;
    font-weight: 500 !important;
    padding: .5rem .75rem !important;
    box-shadow: 0 1px 4px rgba(99,102,241,.06) !important;
    transition: border-color .2s, box-shadow .2s !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus {
    border-color: #8b5cf6 !important;
    box-shadow: 0 0 0 3px rgba(139,92,246,.15) !important;
    outline: none !important;
}
[data-testid="stTextInput"] label,
[data-testid="stNumberInput"] label {
    color: #374151 !important; font-size:.82rem !important; font-weight:600 !important;
}
[data-testid="stNumberInput"] button { border-radius:8px !important; }

/* ── BUTTONS ── */
.stButton > button {
    width:100%; border:none; border-radius:14px; font-weight:700;
    font-size:.93rem; padding:.78rem 1rem; cursor:pointer;
    transition: all .22s ease; letter-spacing:.01em;
}
.stButton > button:hover { transform:translateY(-3px); filter:brightness(1.06); }
.stButton > button:active { transform:translateY(0); }

[data-testid="column"]:nth-child(1) .stButton > button {
    background: linear-gradient(135deg,#7c3aed,#6366f1);
    color:#fff; box-shadow:0 6px 22px rgba(124,58,237,.28);
}
[data-testid="column"]:nth-child(2) .stButton > button {
    background: linear-gradient(135deg,#0ea5e9,#06b6d4);
    color:#fff; box-shadow:0 6px 22px rgba(14,165,233,.25);
}

/* ── RESULT PAGE ── */
.result-wrap { padding:1.4rem 1.8rem; animation:zoomIn .4s ease; }

/* ── PREDICTION HERO ── */
.pred-hero {
    text-align:center; padding:1.6rem 1rem 1.2rem;
    margin-bottom:.8rem;
    background: linear-gradient(135deg,rgba(255,255,255,.7),rgba(255,255,255,.4));
    border-radius:18px; border:1px solid rgba(255,255,255,.8);
    box-shadow:0 4px 20px rgba(99,102,241,.08);
}
.pred-hero .model-tag {
    display:inline-block; padding:.22rem .85rem; border-radius:999px;
    font-size:.68rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase;
    margin-bottom:.6rem;
}
.tag-nb  { background:#ede9fe; color:#7c3aed; border:1.5px solid #c4b5fd; }
.tag-cl  { background:#e0f2fe; color:#0369a1; border:1.5px solid #7dd3fc; }
.pred-hero h2 {
    font-size:2.1rem; font-weight:800; letter-spacing:-.02em; margin:.1rem 0 .25rem;
}
.pred-hero .why-box {
    background:rgba(241,245,249,.7); border-radius:12px;
    padding:.7rem 1rem; margin:.6rem 0 0;
    font-size:.83rem; color:#334155; line-height:1.55; text-align:left;
}
.why-box .why-title { font-weight:700; color:#6366f1; margin-bottom:.25rem; font-size:.8rem; }

/* performance color classes */
.perf-high   { color:#16a34a; }
.perf-medium { color:#d97706; }
.perf-low    { color:#dc2626; }
.perf-hp     { color:#2563eb; }
.perf-avg    { color:#7c3aed; }
.perf-str    { color:#dc2626; }

/* ── METRIC STRIP ── */
.metric-strip { display:grid; grid-template-columns:repeat(4,1fr); gap:.6rem; margin:.8rem 0; }
.m-tile {
    background:rgba(255,255,255,.7); border:1px solid rgba(255,255,255,.9);
    border-radius:13px; padding:.7rem .5rem; text-align:center;
    box-shadow:0 2px 8px rgba(99,102,241,.07);
}
.m-tile .mv { font-size:1.2rem; font-weight:800; color:#1e1b4b; }
.m-tile .ml { font-size:.62rem; color:#64748b; text-transform:uppercase;
    letter-spacing:.07em; margin-top:.1rem; font-weight:600; }

/* ── PROBABILITY BARS ── */
.prob-card {
    background:rgba(255,255,255,.6); border:1px solid rgba(255,255,255,.85);
    border-radius:14px; padding:1rem 1.2rem; margin:.5rem 0;
    box-shadow:0 2px 8px rgba(99,102,241,.06);
}
.prob-title { font-size:.68rem; font-weight:700; color:#7c3aed;
    text-transform:uppercase; letter-spacing:.1em; margin-bottom:.75rem; }
.prob-row { display:flex; align-items:center; gap:.7rem; margin:.35rem 0; }
.prob-lbl { width:76px; font-size:.82rem; color:#374151; font-weight:600; }
.prob-track { flex:1; height:10px; background:#e9d5ff; border-radius:6px; overflow:hidden; }
.prob-val { width:44px; font-size:.8rem; color:#374155; font-weight:600; text-align:right; }

/* ── FEATURE IMPORTANCE ── */
.fi-card {
    background:rgba(255,255,255,.6); border:1px solid rgba(255,255,255,.85);
    border-radius:14px; padding:1rem 1.2rem; margin:.5rem 0;
}
.fi-title { font-size:.68rem; font-weight:700; color:#0369a1;
    text-transform:uppercase; letter-spacing:.1em; margin-bottom:.75rem; }
.fi-row { display:flex; align-items:center; gap:.7rem; margin:.32rem 0; }
.fi-lbl { width:130px; font-size:.79rem; color:#374151; font-weight:500; }
.fi-track { flex:1; height:9px; background:#e0f2fe; border-radius:5px; overflow:hidden; }
.fi-bar { height:100%; border-radius:5px;
    background:linear-gradient(90deg,#38bdf8,#0ea5e9); }
.fi-val { width:36px; font-size:.76rem; color:#374155; text-align:right; font-weight:600; }

/* ── SECTION LABEL ── */
.sec-lbl {
    font-size:.66rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase;
    color:#94a3b8; margin:1rem 0 .4rem;
    border-left:3px solid #c4b5fd; padding-left:.5rem;
}

/* ── BACK BUTTON ── */
.back-wrap .stButton > button {
    background:rgba(255,255,255,.6) !important;
    color:#6366f1 !important; border:1.5px solid #c4b5fd !important;
    box-shadow:0 2px 8px rgba(99,102,241,.08) !important;
    font-weight:700 !important;
}
.back-wrap .stButton > button:hover {
    background:rgba(255,255,255,.9) !important;
    transform:translateY(-1px) !important;
}

/* ── TABS override ── */
.stTabs [data-baseweb="tab-list"] {
    background:rgba(255,255,255,.5); border-radius:12px 12px 0 0;
    padding:.3rem .5rem .0rem; gap:.2rem;
    border:1px solid rgba(255,255,255,.8); border-bottom:none;
}
.stTabs [data-baseweb="tab"] {
    border-radius:9px 9px 0 0 !important; font-weight:600 !important;
    font-size:.84rem !important; color:#64748b !important;
    padding:.5rem 1.1rem !important;
}
.stTabs [aria-selected="true"] {
    background:rgba(255,255,255,.9) !important;
    color:#7c3aed !important; border-bottom:2.5px solid #7c3aed !important;
}
[data-testid="stTabsContent"] {
    background:rgba(255,255,255,.5);
    border:1px solid rgba(255,255,255,.8);
    border-top:none; border-radius:0 0 14px 14px;
    padding:.8rem !important;
}

/* ── animations ── */
@keyframes fadeIn  { from{opacity:0} to{opacity:1} }
@keyframes slideUp { from{opacity:0;transform:translateY(18px)} to{opacity:1;transform:none} }
@keyframes zoomIn  { from{opacity:0;transform:scale(.96)} to{opacity:1;transform:scale(1)} }
@keyframes pulse   { 0%,100%{transform:scale(1)} 50%{transform:scale(1.08)} }

/* plotly transparent bg */
.js-plotly-plot .plotly .main-svg { background:transparent !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════
FEATURES = [
    "study_hours_per_day", "ai_usage_time_minutes",
    "attendance_percentage", "last_exam_score",
    "sleep_hours", "assignment_scores_avg", "concept_understanding_score"
]
FEATURE_LABELS = {
    "study_hours_per_day":        "Study Hours / Day",
    "ai_usage_time_minutes":      "AI Tool Usage (min)",
    "attendance_percentage":      "Attendance %",
    "last_exam_score":            "Last Exam Score",
    "sleep_hours":                "Sleep Hours",
    "assignment_scores_avg":      "Assignment Score",
    "concept_understanding_score":"Understanding Level",
}
TARGET = "performance_category"

PERF_COLOR = {"High": "#16a34a", "Medium": "#d97706", "Low": "#dc2626"}
PERF_BG    = {"High": "#f0fdf4", "Medium": "#fffbeb", "Low": "#fef2f2"}
PERF_BORDER= {"High": "#86efac", "Medium": "#fcd34d", "Low": "#fca5a5"}
PERF_EMOJI = {"High": "🌟", "Medium": "📚", "Low": "⚠️"}

CLUSTER_NAME  = {"High Performer": "High Performer", "Average": "Average", "Struggling": "Struggling"}
CLUSTER_COLOR = {"High Performer": "#2563eb", "Average": "#7c3aed", "Struggling": "#dc2626"}
CLUSTER_BG    = {"High Performer": "#eff6ff", "Average": "#faf5ff", "Struggling": "#fef2f2"}
CLUSTER_EMOJI = {"High Performer": "🏆", "Average": "📊", "Struggling": "📉"}

CHART_BG   = "rgba(0,0,0,0)"
GRID_C     = "rgba(200,210,230,0.5)"
FONT_C     = "#374151"
PBASE      = dict(plot_bgcolor=CHART_BG, paper_bgcolor=CHART_BG,
                  font=dict(color=FONT_C, family="Inter, sans-serif", size=11),
                  margin=dict(t=30, b=30, l=10, r=10))

# ══════════════════════════════════════════════════════════
# DATA + MODEL CACHE
# ══════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_and_train():
    df = pd.read_csv("ai_impact_student_performance_dataset.csv")
    df = df[FEATURES + [TARGET]].dropna().reset_index(drop=True)

    X  = df[FEATURES].values
    le = LabelEncoder();   y  = le.fit_transform(df[TARGET].values)
    sc = StandardScaler(); Xs = sc.fit_transform(X)

    # ── Naïve Bayes ──
    nb  = GaussianNB().fit(Xs, y)
    yp  = nb.predict(Xs)
    nb_met = dict(
        accuracy  = accuracy_score(y, yp),
        precision = precision_score(y, yp, average="weighted", zero_division=0),
        recall    = recall_score(y, yp, average="weighted", zero_division=0),
        f1        = f1_score(y, yp, average="weighted", zero_division=0),
    )

    # ── Agglomerative Clustering ──
    agg   = AgglomerativeClustering(n_clusters=3, linkage="ward")
    clabs = agg.fit_predict(Xs)
    tmp   = df.copy(); tmp["_c"] = clabs
    order = tmp.groupby("_c")["last_exam_score"].mean().sort_values().index.tolist()
    cmap  = {order[0]: "Struggling", order[1]: "Average", order[2]: "High Performer"}
    cents = {cid: Xs[clabs == cid].mean(0) for cid in np.unique(clabs)}

    return df, le, sc, nb, nb_met, cmap, cents, X

df_all, le, scaler, nb_model, nb_metrics, cmap, centroids, X_raw = load_and_train()

# ══════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════
for k, v in [("page","splash"), ("result",None), ("model",None), ("inputs",{})]:
    if k not in st.session_state:
        st.session_state[k] = v

def nav(page):
    st.session_state.page = page

# ══════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════
def make_vec(vals: dict) -> np.ndarray:
    return np.array([[vals[f] for f in FEATURES]])

def run_nb(vals):
    uv    = scaler.transform(make_vec(vals))
    pred  = nb_model.predict(uv)[0]
    proba = nb_model.predict_proba(uv)[0]
    label = le.inverse_transform([pred])[0]
    proba_dict = {le.inverse_transform([i])[0]: float(p) for i, p in enumerate(proba)}

    # feature importance via log-probability differences
    log_probs = nb_model.theta_[pred]     # mean of each feature for predicted class
    fi_raw    = np.abs(uv[0] - nb_model.theta_[pred]) / (np.sqrt(nb_model.var_[pred]) + 1e-9)
    fi_norm   = fi_raw / (fi_raw.sum() + 1e-9)

    return dict(label=label, proba=proba_dict, fi=fi_norm, metrics=nb_metrics)

def run_cluster(vals):
    uv    = scaler.transform(make_vec(vals))
    dists = {cid: float(np.linalg.norm(uv[0] - c)) for cid, c in centroids.items()}
    best  = min(dists, key=dists.get)
    return dict(name=cmap[best], dists=dists)

def explain_nb(label, vals, fi):
    top2_idx = np.argsort(fi)[::-1][:2]
    feat1    = FEATURE_LABELS[FEATURES[top2_idx[0]]]
    feat2    = FEATURE_LABELS[FEATURES[top2_idx[1]]]
    lines = {
        "High":   f"Great work! 🎉 Your {feat1} and {feat2} are strong. "
                  f"You study well, attend regularly, and sleep enough — that's why you're doing great!",
        "Medium": f"You're doing okay! Your {feat1} is helping, but improving your {feat2} "
                  f"could take you to the next level. A little more effort daily goes a long way.",
        "Low":    f"Don't worry — there's always room to grow! Your {feat1} and {feat2} "
                  f"need some attention. Try studying a bit more each day and attending more classes.",
    }
    return lines.get(label, "")

def explain_cluster(name):
    lines = {
        "High Performer": "You are grouped with students who score very high. "
                          "Keep up your great habits — you are among the best! 🏆",
        "Average":        "You are grouped with students in the middle range. "
                          "You are doing fine — push a little harder and you will reach the top! 💪",
        "Struggling":     "You are grouped with students who need more support. "
                          "Talk to your teacher, study a little every day, and don't give up! ❤️",
    }
    return lines.get(name, "")

# ══════════════════════════════════════════════════════════
# CHART BUILDERS
# ══════════════════════════════════════════════════════════
def chart_input_vs_perf_bar(input_vals: dict, model_label: str):
    """Bar chart: each input vs dataset average per performance category — simple & readable."""
    cats = ["High", "Medium", "Low"]
    cat_colors = [PERF_COLOR[c] for c in cats]

    # For the two most important features, show dataset mean vs user value
    feat1, feat2 = FEATURES[0], FEATURES[2]   # study hours, attendance
    lbl1, lbl2   = FEATURE_LABELS[feat1], FEATURE_LABELS[feat2]

    fig = go.Figure()

    # Dataset group means
    for cat, clr in zip(cats, cat_colors):
        subset = df_all[df_all[TARGET] == cat]
        f1_mean = subset[feat1].mean()
        f2_mean = subset[feat2].mean()
        fig.add_trace(go.Bar(
            name=cat,
            x=[lbl1, lbl2],
            y=[round(f1_mean, 2), round(f2_mean, 2)],
            marker_color=clr,
            opacity=0.55,
            width=0.22,
        ))

    # User's values
    fig.add_trace(go.Bar(
        name="⭐ Your Values",
        x=[lbl1, lbl2],
        y=[round(input_vals[feat1], 2), round(input_vals[feat2], 2)],
        marker_color="#6366f1",
        opacity=1.0,
        width=0.22,
        marker_line=dict(width=2, color="#fff"),
    ))

    fig.update_layout(
        **PBASE,
        barmode="group",
        title=dict(text="Your Inputs vs Class Averages", font=dict(size=13, color="#374151"), x=0.5, xanchor="center"),
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center",
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False, tickfont=dict(size=11)),
        yaxis=dict(gridcolor=GRID_C, zeroline=False),
        height=270,
    )
    return fig


def chart_performance_donut(proba_dict: dict):
    """Donut chart showing probability breakdown."""
    labels = list(proba_dict.keys())
    values = [v * 100 for v in proba_dict.values()]
    colors = [PERF_COLOR[k] for k in labels]

    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.58,
        marker=dict(colors=colors, line=dict(color="#fff", width=3)),
        textinfo="label+percent",
        textfont=dict(size=11, color="#374151"),
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        **PBASE,
        title=dict(text="Prediction Confidence", font=dict(size=13, color="#374151"), x=0.5, xanchor="center"),
        showlegend=False,
        height=270,
        annotations=[dict(text=f"{max(values):.0f}%", x=0.5, y=0.5, font_size=20,
                          showarrow=False, font_color="#374151", font_family="Inter")]
    )
    return fig


def chart_cluster_bar(input_vals: dict):
    """Bar chart comparing user values vs cluster averages for 3 clusters."""
    feat = "last_exam_score"
    feat2 = "study_hours_per_day"
    lbl  = FEATURE_LABELS[feat]
    lbl2 = FEATURE_LABELS[feat2]

    cluster_names = ["High Performer", "Average", "Struggling"]
    colors        = [CLUSTER_COLOR[c] for c in cluster_names]

    fig = go.Figure()

    # Approximate cluster means from full dataset split by exam quartile
    perf_map   = {"High Performer": "High", "Average": "Medium", "Struggling": "Low"}
    for cn, clr in zip(cluster_names, colors):
        pm  = perf_map[cn]
        sub = df_all[df_all[TARGET] == pm]
        fig.add_trace(go.Bar(
            name=cn,
            x=[lbl, lbl2],
            y=[round(sub[feat].mean(), 1), round(sub[feat2].mean(), 2)],
            marker_color=clr, opacity=0.55, width=0.2,
        ))

    # User
    fig.add_trace(go.Bar(
        name="⭐ Your Values",
        x=[lbl, lbl2],
        y=[round(input_vals[feat], 1), round(input_vals[feat2], 2)],
        marker_color="#6366f1", opacity=1.0, width=0.2,
        marker_line=dict(width=2, color="#fff"),
    ))

    fig.update_layout(
        **PBASE,
        barmode="group",
        title=dict(text="Your Inputs vs Group Averages", font=dict(size=13, color="#374151"), x=0.5, xanchor="center"),
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center",
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False, tickfont=dict(size=11)),
        yaxis=dict(gridcolor=GRID_C, zeroline=False),
        height=270,
    )
    return fig


def chart_cluster_donut(dists: dict):
    """Donut showing how close user is to each cluster (inverted distance = closeness)."""
    names   = [cmap[k] for k in dists]
    inv     = [1 / (v + 0.01) for v in dists.values()]
    total   = sum(inv)
    pcts    = [round(i / total * 100, 1) for i in inv]
    colors  = [CLUSTER_COLOR[n] for n in names]
    best    = names[pcts.index(max(pcts))]

    fig = go.Figure(go.Pie(
        labels=names, values=pcts,
        hole=0.58,
        marker=dict(colors=colors, line=dict(color="#fff", width=3)),
        textinfo="label+percent",
        textfont=dict(size=11, color="#374151"),
        hovertemplate="%{label}: %{value:.1f}% match<extra></extra>",
    ))
    fig.update_layout(
        **PBASE,
        title=dict(text="Group Similarity", font=dict(size=13, color="#374151"), x=0.5, xanchor="center"),
        showlegend=False,
        height=270,
        annotations=[dict(text=f"{max(pcts):.0f}%<br>match", x=0.5, y=0.5,
                          font_size=14, showarrow=False,
                          font_color="#374151", font_family="Inter")]
    )
    return fig


def chart_feature_importance(fi: np.ndarray):
    """Horizontal bar — how much each input influenced the prediction."""
    labels = [FEATURE_LABELS[f] for f in FEATURES]
    values = [round(float(v) * 100, 1) for v in fi]
    paired = sorted(zip(values, labels), reverse=False)
    values_s = [p[0] for p in paired]
    labels_s = [p[1] for p in paired]

    fig = go.Figure(go.Bar(
        x=values_s, y=labels_s,
        orientation="h",
        marker=dict(
            color=values_s,
            colorscale=[[0,"#c4b5fd"],[0.5,"#818cf8"],[1,"#6366f1"]],
            line=dict(width=0),
        ),
        text=[f"{v:.1f}%" for v in values_s],
        textposition="outside",
        textfont=dict(size=10, color="#374151"),
    ))
    fig.update_layout(
        **PBASE,
        title=dict(text="What Influenced This Prediction Most", font=dict(size=13, color="#374151"),
                   x=0.5, xanchor="center"),
        xaxis=dict(showgrid=False, visible=False),
        yaxis=dict(showgrid=False, tickfont=dict(size=10, color="#374151")),
        height=270,
        margin=dict(t=38, b=10, l=10, r=50),
    )
    return fig


# ══════════════════════════════════════════════════════════
# ░░░  SPLASH PAGE
# ══════════════════════════════════════════════════════════
if st.session_state.page == "splash":

    splash_ph = st.empty()
    with splash_ph.container():
        st.markdown("""
        <div class="splash-outer">
          <div class="splash-logo">🎓</div>
          <h1 class="splash-title">EduPredict AI</h1>
          <p class="splash-sub">
            Enter your details and instantly find out how you are expected to perform — no guesswork!
          </p>
          <div class="splash-badge-row">
            <span class="sbadge sbadge-nb">Classification</span>
            <span class="sbadge sbadge-cl">Clustering</span>
          </div>
          <div class="splash-progress">
            <div class="splash-bar" id="sbar" style="width:0%"></div>
          </div>
          <div class="splash-tip">Loading your smart predictor...</div>
        </div>
        """, unsafe_allow_html=True)

    bar_ph = st.empty()
    SECS   = 5
    for i in range(SECS * 10 + 1):
        pct = i / (SECS * 10) * 100
        bar_ph.markdown(
            f"<style>.splash-bar{{width:{pct:.0f}% !important}}</style>",
            unsafe_allow_html=True
        )
        time.sleep(0.1)

    splash_ph.empty(); bar_ph.empty()
    nav("input"); st.rerun()


# ══════════════════════════════════════════════════════════
# ░░░  INPUT PAGE
# ══════════════════════════════════════════════════════════
elif st.session_state.page == "input":

    st.markdown("""
    <div class="page-header">
      <h1>🎓 EduPredict AI</h1>
      <p>Fill in your details below and click a button to see your prediction instantly</p>
    </div>
    """, unsafe_allow_html=True)

    prev = st.session_state.inputs

    # ── FORM CARD ────────────────────────────────────────
    with st.container():
        st.markdown('<div class="glass form-wrap">', unsafe_allow_html=True)

        st.markdown('<div class="form-section-title">📋 Academic Details</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            study_h = st.number_input("📚 Study Hours per Day",
                min_value=0.5, max_value=6.0,
                value=float(prev.get("study_hours_per_day", 3.0)),
                step=0.5, format="%.1f")
            attend  = st.number_input("🏫 Attendance Percentage",
                min_value=40.0, max_value=100.0,
                value=float(prev.get("attendance_percentage", 75.0)),
                step=1.0, format="%.0f")
            sleep_h = st.number_input("😴 Sleep Hours per Night",
                min_value=4.0, max_value=9.0,
                value=float(prev.get("sleep_hours", 7.0)),
                step=0.5, format="%.1f")
            concept = st.number_input("💡 Understanding Level (1–10)",
                min_value=1, max_value=10,
                value=int(prev.get("concept_understanding_score", 6)),
                step=1)
        with c2:
            ai_min  = st.number_input("🤖 AI Tool Usage (minutes/day)",
                min_value=0, max_value=179,
                value=int(prev.get("ai_usage_time_minutes", 60)),
                step=5)
            exam_sc = st.number_input("📝 Last Exam Score (20–99)",
                min_value=20, max_value=99,
                value=int(prev.get("last_exam_score", 65)),
                step=1)
            assign  = st.number_input("📋 Assignment Score Average",
                min_value=30.0, max_value=100.0,
                value=float(prev.get("assignment_scores_avg", 65.0)),
                step=1.0, format="%.0f")

        st.markdown('</div>', unsafe_allow_html=True)

    input_vals = {
        "study_hours_per_day":        study_h,
        "ai_usage_time_minutes":      float(ai_min),
        "attendance_percentage":      attend,
        "last_exam_score":            float(exam_sc),
        "sleep_hours":                sleep_h,
        "assignment_scores_avg":      assign,
        "concept_understanding_score": float(concept),
    }

    # ── BUTTONS ──────────────────────────────────────────
    b1, b2 = st.columns(2)
    with b1:
        if st.button("🔮  Classification Prediction", use_container_width=True):
            st.session_state.inputs = input_vals
            st.session_state.model  = "nb"
            st.session_state.result = run_nb(input_vals)
            nav("result"); st.rerun()
    with b2:
        if st.button("🔵  Clustering Prediction", use_container_width=True):
            st.session_state.inputs = input_vals
            st.session_state.model  = "cluster"
            st.session_state.result = run_cluster(input_vals)
            nav("result"); st.rerun()


# ══════════════════════════════════════════════════════════
# ░░░  RESULT PAGE
# ══════════════════════════════════════════════════════════
elif st.session_state.page == "result":

    model  = st.session_state.model
    result = st.session_state.result
    vals   = st.session_state.inputs

    # ══ NAIVE BAYES RESULT ══════════════════════════════
    if model == "nb":
        lbl  = result["label"]
        fi   = result["fi"]
        proba= result["proba"]
        m    = result["metrics"]
        col  = PERF_COLOR[lbl]
        bg   = PERF_BG[lbl]
        bdr  = PERF_BORDER[lbl]
        emj  = PERF_EMOJI[lbl]
        why  = explain_nb(lbl, vals, fi)

        # ── Hero card ──
        st.markdown(f"""
        <div class="pred-hero" style="border:2px solid {bdr}; background: linear-gradient(135deg,{bg},rgba(255,255,255,.6));">
          <div class="model-tag tag-nb">Classification Result</div>
          <h2 class="perf-{lbl.lower()}">{emj} {lbl} Performance</h2>
          <div class="why-box">
            <div class="why-title">💬 Why this result?</div>
            {why}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Metrics ──
        st.markdown(f"""
        <div class="metric-strip">
          <div class="m-tile"><div class="mv">{m['accuracy']*100:.1f}%</div><div class="ml">Accuracy</div></div>
          <div class="m-tile"><div class="mv">{m['precision']*100:.1f}%</div><div class="ml">Precision</div></div>
          <div class="m-tile"><div class="mv">{m['recall']*100:.1f}%</div><div class="ml">Recall</div></div>
          <div class="m-tile"><div class="mv">{m['f1']*100:.1f}%</div><div class="ml">F1 Score</div></div>
        </div>
        """, unsafe_allow_html=True)

        # ── Probability bars ──
        clr_map = {"High": "#16a34a", "Medium": "#d97706", "Low": "#dc2626"}
        bar_bg  = {"High": "#dcfce7", "Medium": "#fef9c3", "Low": "#fee2e2"}
        rows_html = ""
        for cls, prob in sorted(proba.items(), key=lambda x: -x[1]):
            pct = prob * 100
            rows_html += f"""
            <div class="prob-row">
              <div class="prob-lbl">{PERF_EMOJI[cls]} {cls}</div>
              <div class="prob-track" style="background:{bar_bg[cls]}">
                <div style="width:{pct:.1f}%;height:100%;
                  background:{clr_map[cls]};border-radius:6px;
                  transition:width 1s ease"></div>
              </div>
              <div class="prob-val">{pct:.1f}%</div>
            </div>"""
        st.markdown(f'<div class="prob-card"><div class="prob-title">📊 How Sure Is The Prediction?</div>{rows_html}</div>',
                    unsafe_allow_html=True)

        # ── Feature importance bars ──
        fi_pct   = [round(float(v) * 100, 1) for v in fi]
        fi_max   = max(fi_pct) if max(fi_pct) > 0 else 1
        fi_rows  = ""
        paired   = sorted(zip(fi_pct, FEATURES), reverse=True)
        for val, feat in paired:
            bar_w = val / fi_max * 100
            fi_rows += f"""
            <div class="fi-row">
              <div class="fi-lbl">{FEATURE_LABELS[feat]}</div>
              <div class="fi-track"><div class="fi-bar" style="width:{bar_w:.0f}%;transition:width 1.2s ease"></div></div>
              <div class="fi-val">{val:.1f}%</div>
            </div>"""
        st.markdown(f'<div class="fi-card"><div class="fi-title">🔍 What Mattered Most in Your Prediction</div>{fi_rows}</div>',
                    unsafe_allow_html=True)

        # ── Two charts in tabs ──
        t1, t2 = st.tabs(["📊 Your Inputs vs Class Averages", "🍩 Prediction Confidence"])
        with t1:
            st.plotly_chart(chart_input_vs_perf_bar(vals, lbl),
                            use_container_width=True, config={"displayModeBar": False})
        with t2:
            st.plotly_chart(chart_performance_donut(proba),
                            use_container_width=True, config={"displayModeBar": False})

    # ══ CLUSTERING RESULT ═══════════════════════════════
    elif model == "cluster":
        cname = result["name"]
        dists = result["dists"]
        col   = CLUSTER_COLOR[cname]
        bg    = CLUSTER_BG[cname]
        emj   = CLUSTER_EMOJI[cname]
        why   = explain_cluster(cname)

        # ── Hero card ──
        st.markdown(f"""
        <div class="pred-hero" style="border:2px solid {col}40; background:linear-gradient(135deg,{bg},rgba(255,255,255,.6));">
          <div class="model-tag tag-cl">Clustering Result</div>
          <h2 style="color:{col};">{emj} {cname}</h2>
          <div class="why-box">
            <div class="why-title">💬 What does this mean?</div>
            {why}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Cluster distance indicators ──
        inv   = {cid: 1 / (v + 0.01) for cid, v in dists.items()}
        total = sum(inv.values())
        pcts  = {cid: round(v / total * 100, 1) for cid, v in inv.items()}

        rows = ""
        for cid in dists:
            cn     = cmap[cid]
            pct    = pcts[cid]
            clr    = CLUSTER_COLOR[cn]
            bg_tr  = CLUSTER_BG[cn]
            emji   = CLUSTER_EMOJI[cn]
            isMine = cn == cname
            bold   = "font-weight:700;" if isMine else ""
            rows  += f"""
            <div class="prob-row">
              <div class="prob-lbl" style="{bold}color:#374151">{emji} {cn}</div>
              <div class="prob-track" style="background:{bg_tr}">
                <div style="width:{pct:.0f}%;height:100%;background:{clr};
                  border-radius:6px;transition:width 1s ease"></div>
              </div>
              <div class="prob-val">{pct:.0f}%</div>
            </div>"""

        st.markdown(f'<div class="prob-card"><div class="prob-title">📊 How Well You Fit Each Group</div>{rows}</div>',
                    unsafe_allow_html=True)

        # ── Two charts in tabs ──
        t1, t2 = st.tabs(["📊 Your Inputs vs Group Averages", "🍩 Group Similarity"])
        with t1:
            st.plotly_chart(chart_cluster_bar(vals),
                            use_container_width=True, config={"displayModeBar": False})
        with t2:
            st.plotly_chart(chart_cluster_donut(dists),
                            use_container_width=True, config={"displayModeBar": False})

    # ── Back button ──────────────────────────────────────
    st.markdown('<div class="back-wrap" style="margin-top:1rem">', unsafe_allow_html=True)
    if st.button("← Back — Try Again", use_container_width=True):
        nav("input"); st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        "<div style='text-align:center;color:#cbd5e1;font-size:.7rem;margin-top:1rem'>"
        "EduPredict AI · Classification & Clustering</div>",
        unsafe_allow_html=True
    )