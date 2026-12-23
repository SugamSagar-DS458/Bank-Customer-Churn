import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Churn Tide", page_icon="🌊", layout="wide")

MINT, AMBER, CORAL, INK, MUTED = "#3DDBB0", "#FFC857", "#FF6B6B", "#EAF6F4", "#93B8C6"
FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
GEO = {"France": 0, "Germany": 1, "Spain": 2}
SEX = {"Female": 0, "Male": 1}



@st.cache_data
def font_css():
    """Embed the bundled fonts so the app looks right offline."""
    faces = [("Display", "bricolage-grotesque-latin-800", 800), ("Body", "figtree-latin-400", 400),
             ("Body", "figtree-latin-600", 600)]
    css = ""
    for family, file, weight in faces:
        path = Path(__file__).parent / "fonts" / f"{file}-normal.woff2"
        if path.exists():
            data = base64.b64encode(path.read_bytes()).decode()
            css += (f"@font-face{{font-family:'{family}';font-weight:{weight};"
                    f"src:url(data:font/woff2;base64,{data}) format('woff2');}}")
    return css


st.markdown("<style>" + font_css() + """
.stApp{background:
 radial-gradient(700px 500px at 100% 0%,rgba(61,219,176,.20),transparent 70%),
 radial-gradient(700px 600px at 0% 45%,rgba(92,120,255,.20),transparent 70%),
 radial-gradient(800px 500px at 80% 100%,rgba(255,107,107,.13),transparent 70%),#05202F;
 background-attachment:fixed;}
html,body,.stApp p,.stApp label,.stApp input,.stApp button{font-family:'Body',sans-serif;}
.stApp h1,.stApp h2,.stApp h3{font-family:'Display',sans-serif;letter-spacing:-.01em;}
.block-container{max-width:1240px;padding-top:2.5rem;}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0C3D57,#071F31);}

.hero{position:relative;overflow:hidden;border-radius:32px;padding:3rem 3rem 7.5rem;
 background:linear-gradient(120deg,#2B3A9E 0%,#0E7C8C 55%,#17B890 100%);
 box-shadow:0 30px 70px -30px rgba(61,219,176,.55);}
.hero h1{color:#fff;font-size:clamp(2.3rem,5.4vw,4.4rem);line-height:1.02;max-width:14ch;margin:0;padding:0;}
.hero p{color:#E4FBF6;font-size:1.15rem;max-width:52ch;margin:1rem 0 0;}
.hero svg{position:absolute;left:0;bottom:-2px;width:100%;height:110px;}
.hero .wave{animation:swell 14s linear infinite;}
.hero .wave.back{animation-duration:23s;animation-direction:reverse;}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1rem;margin:1.2rem 0 .6rem;}
.stat{border-radius:22px;padding:1.1rem 1.4rem;background:rgba(255,255,255,.06);
 border:1px solid rgba(255,255,255,.12);border-bottom:4px solid var(--c);}
.stat b{display:block;font:800 2.4rem 'Display',sans-serif;color:var(--c);}
.stat span{color:#B9D6DF;}

.stTabs [role="tablist"]{gap:.5rem;flex-wrap:wrap;border:0;margin:.8rem 0;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"],.stTabs .react-aria-SelectionIndicator{display:none!important;}
.stTabs [role="tablist"]::after,.stTabs [role="tablist"]::before{display:none!important;}
.stTabs [role="tablist"]+div:empty{display:none;}
.st-key-gauge{padding-bottom:1.6rem;}
.stTabs [role="tab"]{height:auto;padding:.6rem 1.4rem;border-radius:99px;
 background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);}
.stTabs [role="tab"][aria-selected="true"]{background:linear-gradient(90deg,#3DDBB0,#62C6FF);}
.stTabs [role="tab"][aria-selected="true"] p{color:#04202B;}
.stTabs [role="tab"] p{font-weight:600;font-size:1rem;}

[data-testid="stVerticalBlockBorderWrapper"]:has(> div .panel-mark),.st-key-form,.st-key-gauge{
 background:rgba(255,255,255,.05);border-radius:26px;}
[data-testid="stMetric"]{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);
 border-radius:20px;padding:1rem 1.2rem;}
[data-testid="stMetricValue"]{font-family:'Display',sans-serif;}
.stButton button,.stDownloadButton button{border-radius:99px;border:1px solid #3DDBB0;}

.vessel{display:flex;flex-direction:column;align-items:center;text-align:center;}
.vessel svg{width:min(350px,100%);height:auto;overflow:visible;}
.verdict{font:800 1.5rem 'Display',sans-serif;margin-top:.4rem;padding:.4rem 1.4rem;border-radius:99px;color:#04202B;}
.lede{color:#A9CBD6;font-size:1.05rem;max-width:62ch;}
.wave{animation:drift 6s linear infinite;}
.wave.back{animation-duration:11s;animation-direction:reverse;}
.bubble{animation:rise 4s ease-in infinite;}
@keyframes swell{from{transform:translateX(0)}to{transform:translateX(-600px)}}
@keyframes drift{from{transform:translateX(0)}to{transform:translateX(-200px)}}
@keyframes rise{from{transform:translateY(0);opacity:.7}to{transform:translateY(-90px);opacity:0}}
@media (prefers-reduced-motion:reduce){.wave,.hero .wave,.bubble{animation:none}}
@media (max-width:640px){.hero{padding:2rem 1.4rem 6rem;}}
</style>""", unsafe_allow_html=True)


# ---------- data and models ----------
@st.cache_data
def load_data():
    here = Path(__file__).parent
    for name in ("Churn_Modeling.csv", "Churn Modeling.csv"):
        if (here / name).exists():
            return pd.read_csv(here / name)
    st.error("Put Churn_Modeling.csv in the same folder as app.py, then reload.")
    st.stop()


def encode(frame):
    x = frame[FEATURES].copy()
    x["Geography"] = x["Geography"].map(GEO)
    x["Gender"] = x["Gender"].map(SEX)
    return x


def forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1)


@st.cache_resource(show_spinner="Training the model…")
def train_main():
    df = load_data()
    x, y = encode(df), df["Exited"]
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=.2, random_state=42, stratify=y)
    model = forest().fit(x_tr, y_tr)
    # Out-of-fold scores: every customer is scored by a model that never saw them.
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(forest(), x, y, cv=folds, method="predict_proba")[:, 1]
    return model, x_te, y_te, model.predict_proba(x_te)[:, 1], oof


@st.cache_data(show_spinner="Comparing seven models (about a minute, first time only)…")
def compare_models():
    df = load_data()
    x, y = encode(df), df["Exited"]
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(x_tr)
    a, b = scaler.transform(x_tr), scaler.transform(x_te)
    a_bal, y_bal = SMOTE(random_state=42).fit_resample(a, y_tr)  # training rows only
    models = {
        "Random Forest": RandomForestClassifier(random_state=42),
        "Neural network (128-64)": MLPClassifier((128, 64), early_stopping=True, random_state=42),
        "SVC": SVC(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(),
    }
    rows = []
    for name, m in models.items():
        p = m.fit(a_bal, y_bal).predict(b)
        score = m.predict_proba(b)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(b)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_te, p),
                     "Precision": precision_score(y_te, p), "Recall": recall_score(y_te, p),
                     "ROC AUC": roc_auc_score(y_te, score)})
    return pd.DataFrame(rows).sort_values("ROC AUC", ascending=False)


# ---------- visuals ----------
def band(p, cut):
    if p >= max(.6, cut):
        return CORAL, "High risk of leaving"
    if p >= cut:
        return AMBER, "Worth a retention call"
    return MINT, "Likely to stay"


def vessel(p, cut):
    """The signature element: a porthole whose water level is the churn probability."""
    colour, verdict = band(p, cut)
    level = 290 - 280 * p
    cut_y = 290 - 280 * cut
    wave = "M0 0 q50 -16 100 0 t100 0 t100 0 t100 0 t100 0 t100 0 V330 H0 Z"
    bubbles = "".join(
        f'<circle class="bubble" cx="{x}" cy="{y}" r="{r}" fill="#fff" style="animation-delay:-{d}s"/>'
        for x, y, r, d in [(80, 280, 5, 0), (120, 290, 3, 1.3), (190, 285, 6, 2.1), (225, 270, 3, 3)])
    bolts = "".join(
        f'<circle cx="{150 + 148 * np.cos(t):.1f}" cy="{150 + 148 * np.sin(t):.1f}" r="3.2" fill="#D9FFF5"/>'
        for t in np.linspace(0, 2 * np.pi, 12, endpoint=False))
    st.markdown(f"""<div class="vessel" role="img" aria-label="Churn probability {p:.0%}. {verdict}">
<svg viewBox="-20 -20 340 340" style="filter:drop-shadow(0 0 34px {colour}88)">
<defs><clipPath id="c"><circle cx="150" cy="150" r="136"/></clipPath>
<linearGradient id="w" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{colour}"/>
<stop offset="1" stop-color="{colour}" stop-opacity=".55"/></linearGradient>
<linearGradient id="r" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#62C6FF"/>
<stop offset="1" stop-color="{colour}"/></linearGradient></defs>
<circle cx="150" cy="150" r="136" fill="#03141F"/>
<g clip-path="url(#c)"><g transform="translate(0 {level:.1f})">
<path class="wave back" d="{wave}" fill="{colour}" opacity=".4"/>
<path class="wave" d="{wave}" fill="url(#w)" transform="translate(0 8)"/></g>
{bubbles if p > .15 else ""}
<line x1="0" x2="300" y1="{cut_y:.0f}" y2="{cut_y:.0f}" stroke="#fff" stroke-dasharray="4 6" opacity=".7"/>
<ellipse cx="100" cy="75" rx="62" ry="30" fill="#fff" opacity=".09" transform="rotate(-35 100 75)"/></g>
<circle cx="150" cy="150" r="148" fill="none" stroke="url(#r)" stroke-width="18"/>{bolts}
<text x="150" y="174" text-anchor="middle" font-family="Display,sans-serif" font-size="76"
 font-weight="800" fill="#fff" stroke="#03141F" stroke-width="6" paint-order="stroke">{p:.0%}</text></svg>
<div class="verdict" style="background:{colour}">{verdict}</div>
<div class="lede">Dashed line: your call cut-off ({cut:.0%})</div></div>""", unsafe_allow_html=True)


def style(fig, height=340):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Body, sans-serif", color=INK, size=14),
                      margin=dict(l=55, r=15, t=50, b=40), title_font_size=17)
    fig.update_xaxes(gridcolor="#17475F", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#17475F", zeroline=False, automargin=True)
    return fig


def show(fig, **kw):
    st.plotly_chart(style(fig, **kw), width="stretch", theme=None, config={"displayModeBar": False})


def rate_bar(df, key, title):
    g = df.groupby(key, observed=True)["Exited"].agg(["mean", "size"])
    colours = [CORAL if v > df["Exited"].mean() else MINT for v in g["mean"]]
    fig = go.Figure(go.Bar(x=g.index.astype(str), y=g["mean"], marker=dict(color=colours, cornerradius=12),
                           text=[f"{v:.0%}" for v in g["mean"]], textposition="outside", cliponaxis=False,
                           customdata=g["size"],
                           hovertemplate="%{x}: %{y:.1%} left, %{customdata:,} customers<extra></extra>"))
    fig.update_layout(title=title, yaxis=dict(tickformat=".0%", range=[0, g["mean"].max() * 1.2]))
    fig.update_xaxes(type="category", showgrid=False)
    show(fig)


# ---------- page ----------
df = load_data()
model, x_te, y_te, p_te, oof = train_main()

lost = df[df.Exited == 1]
wave = "M0 60 q150 -45 300 0 t300 0 t300 0 t300 0 t300 0 t300 0 t300 0 t300 0 V120 H0 Z"
st.markdown(f"""<div class="hero"><h1>Who is about to leave the bank?</h1>
<p>Spot the customers drifting away, understand why, and decide who to call first.</p>
<svg viewBox="0 0 1200 110" preserveAspectRatio="none" aria-hidden="true">
<g style="opacity:.35"><path class="wave back" d="{wave}" fill="#fff" transform="translate(0 -12)"/></g>
<path class="wave" d="{wave}" fill="#05202F"/></svg></div>
<div class="stats">
<div class="stat" style="--c:#62C6FF"><b>{len(df):,}</b><span>customers studied</span></div>
<div class="stat" style="--c:{CORAL}"><b>{len(lost):,}</b><span>have left the bank</span></div>
<div class="stat" style="--c:{AMBER}"><b>{df.Exited.mean():.1%}</b><span>churn rate</span></div>
<div class="stat" style="--c:{MINT}"><b>{lost.Balance.sum() / 1e6:,.0f} M</b><span>balance held by leavers</span></div>
</div>""", unsafe_allow_html=True)

cut = st.sidebar.slider("Call cut-off", .10, .80, .30, .05, format="%.2f",
                        help="Customers at or above this churn probability are flagged.")
flag = p_te >= cut
st.sidebar.markdown(f"On 2,000 customers held back from training, this cut-off finds "
                    f"**{recall_score(y_te, flag):.0%}** of those who left. "
                    f"**{precision_score(y_te, flag, zero_division=0):.0%}** of flagged customers really left.")

one, why, many, report = st.tabs(["Score a customer", "Why they leave", "Call list", "Model report"])

PROFILES = {
    "At-risk saver": dict(geo="Germany", sex="Female", age=52, tenure=2, credit=580, products=1,
                          balance=125000.0, salary=90000.0, card=True, active=False),
    "Loyal regular": dict(geo="France", sex="Male", age=32, tenure=7, credit=720, products=2,
                          balance=60000.0, salary=85000.0, card=True, active=True),
    "On the fence": dict(geo="Spain", sex="Female", age=44, tenure=4, credit=640, products=1,
                         balance=98000.0, salary=110000.0, card=True, active=True),
}
for key, value in PROFILES["At-risk saver"].items():
    st.session_state.setdefault(key, value)

with one:
    st.write("Try a sample customer, or set your own.")
    for col, (name, values) in zip(st.columns(3), PROFILES.items()):
        col.button(name, on_click=st.session_state.update, args=(values,), width="stretch")
    left, right = st.columns([1.3, 1], gap="large")
    with left, st.container(border=True, key="form"):
        a, b = st.columns(2)
        geo = a.selectbox("Country", list(GEO), key="geo")
        sex = b.selectbox("Gender", list(SEX), key="sex")
        age = a.slider("Age", 18, 92, key="age")
        tenure = b.slider("Years with the bank", 0, 10, key="tenure")
        credit = a.slider("Credit score", 350, 850, key="credit")
        products = b.select_slider("Products held", [1, 2, 3, 4], key="products")
        balance = a.number_input("Account balance", 0.0, 300000.0, step=1000.0, key="balance")
        salary = b.number_input("Estimated salary", 0.0, 250000.0, step=1000.0, key="salary")
        card = a.toggle("Has a credit card", key="card")
        active = b.toggle("Active member", key="active")
    row = pd.DataFrame([[credit, geo, sex, age, tenure, balance, products,
                         int(card), int(active), salary]], columns=FEATURES)
    prob = float(model.predict_proba(encode(row))[0, 1])
    with right, st.container(border=True, key="gauge"):
        vessel(prob, cut)

    st.subheader("What would move the needle")
    options = {"Becomes an active member": {"IsActiveMember": 1},
               "Holds 2 products": {"NumOfProducts": 2},
               "Gets a credit card": {"HasCrCard": 1}}
    changes = []
    for label, change in options.items():
        if all(row.iloc[0][k] == v for k, v in change.items()):
            continue
        new = model.predict_proba(encode(row.assign(**change)))[0, 1]
        changes.append((label, new - prob))
    if changes:
        for col, (label, delta) in zip(st.columns(3), changes):
            col.metric(label, f"{prob + delta:.0%}", f"{delta * 100:+.0f} points", delta_color="inverse")
        st.caption("These show how the model's score reacts to one change. They do not prove the change would keep the customer.")
    else:
        st.write("This customer already has all three: active, two products and a card.")

with why:
    d = df.assign(**{"Age group": pd.cut(df.Age, [17, 30, 40, 50, 60, 100],
                                          labels=["18–30", "31–40", "41–50", "51–60", "61+"]),
                     "Activity": df.IsActiveMember.map({0: "Inactive", 1: "Active"})})
    st.markdown(f"<p class='lede'>Share of each group that left. Coral bars are worse than the bank average of {df.Exited.mean():.0%}.</p>",
                unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        rate_bar(d, "Age group", "By age")
        rate_bar(d, "Geography", "By country")
    with b:
        rate_bar(d, "NumOfProducts", "By number of products")
        rate_bar(d, "Activity", "By activity")
    g = d.groupby(["Geography", "Age group", "Activity"], observed=True)["Exited"].agg(["sum", "size"]).reset_index()
    ids, labels, parents, values, rates = [], [], [], [], []
    for depth in (1, 2, 3):
        keys = ["Geography", "Age group", "Activity"][:depth]
        for key, part in g.groupby(keys, observed=True):
            path = [str(k) for k in key]
            ids.append("/".join(path)); labels.append(path[-1]); parents.append("/".join(path[:-1]))
            values.append(int(part["size"].sum())); rates.append(part["sum"].sum() / part["size"].sum())
    fig = go.Figure(go.Sunburst(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
        marker=dict(colors=rates, colorscale=[[0, MINT], [.45, AMBER], [1, CORAL]], cmin=0, cmax=.6,
                    line=dict(color="#05202F", width=2),
                    colorbar=dict(title="Left", tickformat=".0%")),
        customdata=rates, insidetextorientation="radial",
        hovertemplate="%{id}<br>%{value:,} customers, %{customdata:.0%} left<extra></extra>"))
    fig.update_layout(title="Churn wheel: country, then age, then activity. Click a slice to zoom.")
    show(fig, height=620)
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker=dict(color=imp.values, cornerradius=10,
                           colorscale=[[0, "#62C6FF"], [1, MINT]]),
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(title="What the model relies on most", xaxis_tickformat=".0%")
    show(fig, height=420)

with many:
    st.subheader("Rank customers for retention calls")
    upload = st.file_uploader("Upload a CSV with the same columns (optional)", type="csv")
    data, scores = None, None
    if upload:
        data = pd.read_csv(upload)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"The file is missing these columns: {', '.join(missing)}.")
            data = None
        else:
            x = encode(data).apply(pd.to_numeric, errors="coerce")
            bad = x.isna().any(axis=1)
            if bad.any():
                st.warning(f"Skipped {bad.sum():,} rows with blank or unrecognised values.")
            data, x = data[~bad], x[~bad]
            if len(data):
                scores = model.predict_proba(x)[:, 1]
    else:
        data, scores = df[df.Exited == 0], oof[df.Exited == 0]
        st.write("Showing customers in your data who are still with the bank.")
    if scores is not None:
        ranked = data.assign(ChurnRisk=scores).sort_values("ChurnRisk", ascending=False)
        ranked = ranked[ranked.ChurnRisk >= cut]
        a, b = st.columns(2)
        a.metric("Customers to call", f"{len(ranked):,}")
        b.metric("Balance they hold", f"{ranked.Balance.sum() / 1e6:,.1f} M")
        cols = [c for c in ["CustomerId", "Surname", "ChurnRisk", "Geography", "Age",
                            "Balance", "NumOfProducts", "IsActiveMember"] if c in ranked]
        st.dataframe(ranked[cols], hide_index=True, width="stretch", column_config={
            "ChurnRisk": st.column_config.ProgressColumn("Churn risk", format="percent", color="red",
                                                         min_value=0, max_value=1),
            "CustomerId": st.column_config.NumberColumn(format="%d")})
        st.download_button("Download call list", ranked.to_csv(index=False), "call_list.csv", "text/csv")

with report:
    st.subheader("The model behind the scores")
    st.write("A Random Forest trained on 8,000 customers and tested on 2,000 it never saw.")
    pred = p_te >= cut
    a, b, c, d_ = st.columns(4)
    a.metric("Accuracy", f"{accuracy_score(y_te, pred):.1%}")
    b.metric("Leavers found", f"{recall_score(y_te, pred):.1%}")
    c.metric("Flags that were right", f"{precision_score(y_te, pred, zero_division=0):.1%}")
    d_.metric("ROC AUC", f"{roc_auc_score(y_te, p_te):.3f}")
    st.caption(f"Predicting that nobody leaves would already score {1 - y_te.mean():.1%} accuracy, "
               "so watch how many leavers are found.")
    cm = confusion_matrix(y_te, pred)
    fig = go.Figure(go.Heatmap(z=cm, x=["Predicted stay", "Predicted leave"], y=["Stayed", "Left"],
                               text=cm, texttemplate="%{text:,}", textfont_size=22, showscale=False,
                               colorscale=[[0, "#0C3650"], [1, "#1F8F86"]], hoverinfo="skip"))
    fig.update_layout(title="Held-back customers at your cut-off", yaxis_autorange="reversed")
    show(fig)
    fpr, tpr, _ = roc_curve(y_te, p_te)
    fig = go.Figure([go.Scatter(x=fpr, y=tpr, name="Random Forest", fill="tozeroy", line=dict(color=MINT, width=4),
                                fillcolor="rgba(61,219,176,.18)"),
                     go.Scatter(x=[0, 1], y=[0, 1], name="Random guess", line=dict(color=MUTED, dash="dash"))])
    fig.update_layout(title="Leavers caught against false alarms (ROC)", xaxis_title="Stayers wrongly flagged",
                      yaxis_title="Leavers caught", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    show(fig, height=380)
    if st.toggle("Compare all models"):
        table = compare_models()
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            k: st.column_config.NumberColumn(format="percent") for k in ["Accuracy", "Precision", "Recall"]})
        st.caption("Each model here uses its default 0.5 cut-off and SMOTE, so figures differ from those above. Split first, then scaling and SMOTE on training rows only. The notebook balanced the data "
                   "before splitting, which put synthetic customers in its test set and raised its scores. "
                   "The neural network here is scikit-learn's version of your 128-64 Keras network.")
