import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent
TARGET = "SeriousDlqin2yrs"
GROUPS = ["Missing", "Q1", "Q2", "Q3", "Q4"]
LABELS = {"Overall": "Overall", "Missing": "Missing income", "Q1": "Q1 (lowest)",
          "Q2": "Q2", "Q3": "Q3", "Q4": "Q4 (highest)"}
NAVY, ORANGE, MUTED, GRID = "#1F3A5F", "#E07A1F", "#6B7280", "#E5E7EB"
MODEL_COLORS = ["#1F3A5F", "#E07A1F", "#2A9D8F", "#8E6BBF", "#B5563A", "#6B7280"]

# ------------------------------------------------------------------ data
clean = pd.read_csv(ROOT / "data/cleaned/cs-training-cleaned.csv")
# Income cut points learned from the TRAINING data (same as the models; saved by 04_Income_Analysis.ipynb)
edges_file = ROOT / "results/04_income_quartile_boundaries.csv"
if edges_file.exists():
    edges = pd.read_csv(edges_file)["MonthlyIncome"].to_numpy()
else:
    edges = clean["MonthlyIncome"].quantile([0.25, 0.5, 0.75]).to_numpy()
raw_file = ROOT / "data/raw/cs-training.csv"
RAW_N = len(pd.read_csv(raw_file, usecols=[0])) if raw_file.exists() else len(clean) + 1  # 1 row removed in cleaning
if "IncomeGroup" not in clean.columns:
    grp = pd.cut(clean["MonthlyIncome"], [-np.inf, *edges, np.inf], labels=GROUPS[1:])
    clean["IncomeGroup"] = grp.astype(object).fillna("Missing")

pred_file = ROOT / "results/predictions.csv"
PLACEHOLDER = not pred_file.exists()
preds = pd.read_csv(ROOT / "results/PLACEHOLDER_predictions.csv" if PLACEHOLDER else pred_file)
preds["IncomeGroup"] = preds["IncomeGroup"].astype(str)
preds = preds.rename(columns={"Actual": "ActualDefault"})

# Probability columns: "LR_Probability" style (Modeling.ipynb) or "PredLogistic" style (placeholder)
NICE = {"LR": "Logistic Regression", "Logistic": "Logistic Regression", "RF": "Random Forest",
        "RandomForest": "Random Forest", "XGB": "XGBoost", "XGBoost": "XGBoost",
        "Ridge": "Ridge Logistic", "Lasso": "Lasso Logistic"}
prob_cols = [c for c in preds.columns if c.endswith("_Probability")] or \
            [c for c in preds.columns if c.startswith("Pred")]
MODELS = {}
for c in prob_cols:
    key = c.removesuffix("_Probability").removeprefix("Pred")
    MODELS[NICE.get(key, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", key))] = c


def read_result(name):
    path = ROOT / "results" / name
    return None if PLACEHOLDER or not path.exists() else pd.read_csv(path)


THRESH = read_result("optimal_thresholds.csv")
THRESH = dict(zip(THRESH["Model"], THRESH["Threshold"])) if THRESH is not None else {}
CV = read_result("cv_model_metrics.csv")
TEST = read_result("model_metrics.csv")
COLOR = {m: MODEL_COLORS[i % len(MODEL_COLORS)] for i, m in enumerate(MODELS)}


def rows_for(group):
    return preds if group == "Overall" else preds[preds["IncomeGroup"] == group]


def model_metrics(n_boot=200):
    """AUC (with 95% bootstrap CI) and calibration for every model x income group."""
    rng = np.random.default_rng(42)
    out = []
    for model, col in MODELS.items():
        for g in ["Overall", *GROUPS]:
            d = rows_for(g)
            y, p = d["ActualDefault"].to_numpy(), d[col].to_numpy()
            boots = [roc_auc_score(y[i], p[i]) for i in
                     (rng.integers(0, len(y), len(y)) for _ in range(n_boot)) if 0 < y[i].sum() < len(i)]
            out.append({"Model": model, "Group": g, "AUC": roc_auc_score(y, p),
                        "Lo": np.quantile(boots, 0.025), "Hi": np.quantile(boots, 0.975),
                        "Actual": y.mean(), "Predicted": p.mean(), "Gap": p.mean() - y.mean()})
    return pd.DataFrame(out)


METRICS = model_metrics()

# EDA numbers, calculated from the cleaned data
eda = clean.groupby("IncomeGroup")[TARGET].agg(N="size", Defaults="sum").reindex(GROUPS)
eda["Rate"] = eda["Defaults"] / eda["N"]
odds = eda["Rate"] / (1 - eda["Rate"])
eda["OR"] = odds / odds["Q4"]  # odds ratio vs Q4 (same as a logistic regression on income group only)
se = np.sqrt(1 / eda["Defaults"] + 1 / (eda["N"] - eda["Defaults"])
             + 1 / eda.loc["Q4", "Defaults"] + 1 / (eda.loc["Q4", "N"] - eda.loc["Q4", "Defaults"]))
eda["ORlo"], eda["ORhi"] = eda["OR"] * np.exp(-1.96 * se), eda["OR"] * np.exp(1.96 * se)
OVERALL_RATE = clean[TARGET].mean()


# ------------------------------------------------------------------ chart helpers
def style(fig, title, ytitle=None, yfmt=None, height=380):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=16)), height=height,
                      margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1E1E1E"),
                      legend=dict(orientation="h", y=-0.12, x=0, yanchor="top"), bargap=0.25)
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=ytitle, tickformat=yfmt)
    return fig


def graph(fig_or_id):
    kw = {"id": fig_or_id} if isinstance(fig_or_id, str) else {"figure": fig_or_id}
    return html.Div(dcc.Graph(config={"displayModeBar": False}, **kw), className="panel")


def fig_default_rate():
    fig = go.Figure(go.Bar(x=[LABELS[g] for g in GROUPS], y=eda["Rate"], marker_color=NAVY,
                           text=[f"{r:.1%}" for r in eda["Rate"]], textposition="outside",
                           hovertemplate="%{x}<br>Default rate: %{y:.2%}<extra></extra>"))
    fig.add_hline(y=OVERALL_RATE, line_dash="dot", line_color=MUTED,
                  annotation_text=f"Overall {OVERALL_RATE:.1%}", annotation_position="top left")
    style(fig, "Default rate by income group", "Default rate", ".0%")
    fig.update_yaxes(range=[0, eda["Rate"].max() * 1.25])
    return fig


def fig_odds():
    o = eda.loc[["Missing", "Q1", "Q2", "Q3"]]
    fig = go.Figure(go.Scatter(
        x=o["OR"], y=[LABELS[g] for g in o.index], mode="markers", marker=dict(size=11, color=ORANGE),
        error_x=dict(type="data", symmetric=False, array=o["ORhi"] - o["OR"], arrayminus=o["OR"] - o["ORlo"],
                     color=ORANGE, thickness=2, width=6),
        hovertemplate="%{y}<br>Odds ratio vs Q4: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=1, line_dash="dot", line_color=MUTED)
    style(fig, "Odds of default compared with the highest-income group (95% CI)", height=320)
    fig.update_xaxes(title="Odds ratio (1 = same as Q4)", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def fig_auc():
    fig = go.Figure()
    for model in MODELS:
        m = METRICS[METRICS["Model"] == model].set_index("Group").reindex(["Overall", *GROUPS])
        fig.add_bar(name=model, x=[LABELS[g] for g in m.index], y=m["AUC"], marker_color=COLOR[model],
                    error_y=dict(type="data", symmetric=False, array=m["Hi"] - m["AUC"],
                                 arrayminus=m["AUC"] - m["Lo"], color=MUTED, thickness=1.2, width=3),
                    hovertemplate=model + "<br>%{x}<br>AUC: %{y:.3f}<extra></extra>")
    style(fig, "How well each model ranks risky borrowers, by income group (AUC, 95% CI)", "ROC AUC", height=420)
    fig.update_yaxes(range=[max(0.5, METRICS["Lo"].min() - 0.03), min(1, METRICS["Hi"].max() + 0.03)])
    return fig


def fig_cv():
    d = CV.sort_values("ROC_AUC")
    fig = go.Figure(go.Bar(
        x=d["ROC_AUC"], y=d["Model"], orientation="h", marker_color=NAVY,
        error_x=dict(type="data", array=d["ROC_AUC_SD"], color=MUTED, thickness=1.2, width=4),
        text=[f"{v:.3f}" for v in d["ROC_AUC"]], textposition="inside", insidetextanchor="end",
        textfont=dict(color="white"),
        hovertemplate="%{y}<br>CV ROC AUC: %{x:.4f}<extra></extra>"))
    style(fig, "Every model we tried: 5-fold cross-validated ROC AUC (± 1 SD, training set)", height=340)
    fig.update_xaxes(range=[0.78, 0.9], title="ROC AUC", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return fig


def test_table():
    t = TEST.copy()
    cols = {"Model": "Model", "Threshold Type": "Cutoff", "Threshold": "Cutoff value", "ROC_AUC": "ROC AUC",
            "PR_AUC": "PR AUC", "Recall": "Recall", "Precision": "Precision", "F1": "F1",
            "False Positive Rate": "False positive rate", "Flagged Rate": "Share flagged"}
    t = t[list(cols)].rename(columns=cols)
    for c in ["Cutoff value", "ROC AUC", "PR AUC", "Recall", "Precision", "F1"]:
        t[c] = t[c].map("{:.3f}".format)
    for c in ["False positive rate", "Share flagged"]:
        t[c] = t[c].map("{:.1%}".format)
    return html.Div([
        html.H3("Test-set results at the default (0.5) and optimized cutoffs"),
        html.P("Optimized cutoffs maximize F1 on out-of-fold training predictions, then are applied once to "
               "the test set.", className="note"),
        dash_table.DataTable(data=t.to_dict("records"), columns=[{"name": c, "id": c} for c in t.columns],
                             style_cell={"fontFamily": "Inter, Segoe UI, sans-serif", "padding": "8px",
                                         "textAlign": "left", "border": f"1px solid {GRID}"},
                             style_header={"fontWeight": "600", "backgroundColor": "#F3F4F6"},
                             style_data_conditional=[{"if": {"filter_query": '{Cutoff} = "Optimized"'},
                                                      "backgroundColor": "#FFF8F0"}])], className="panel")


# ------------------------------------------------------------------ layout
banner = (html.Div("Model results below use PLACEHOLDER data with made-up numbers until the team's "
                   "real test-set results are added.", className="banner") if PLACEHOLDER else None)


def model_picker(id_):
    return html.Div([html.Label("Model"), dcc.Dropdown(id=id_, options=list(MODELS), value=list(MODELS)[0],
                                                       clearable=False, style={"minWidth": 240})],
                    className="control")


def kpi(value, label, accent=False):
    return html.Div([html.Div(value, className="kpi-value" + (" accent" if accent else "")),
                     html.Div(label, className="kpi-label")], className="kpi")


def best_model_section():
    """Conclusion for the Overview tab: the best model's test-set stats, then fairness by income group.
    The best model is the one with the highest test ROC AUC in results/model_metrics.csv."""
    if TEST is not None:
        opt = TEST[TEST["Threshold Type"] == "Optimized"].set_index("Model")
        model = opt["ROC_AUC"].idxmax()
        row = opt.loc[model]
    else:
        model, row = list(MODELS)[0], None
    m = METRICS[(METRICS["Model"] == model) & (METRICS["Group"].isin(GROUPS))].set_index("Group")
    col = MODELS[model]
    cutoff = THRESH.get(model, np.quantile(preds[col], 0.9))

    def fpr(group):
        d = rows_for(group)
        y, flagged = d["ActualDefault"].to_numpy(), d[col].to_numpy() >= cutoff
        return flagged[y == 0].mean()

    fpr_q1, fpr_q4 = fpr("Q1"), fpr("Q4")
    test_rate = preds.groupby("IncomeGroup")["ActualDefault"].mean()

    why = ""
    if CV is not None and model in set(CV["Model"]):
        cv = CV.set_index("Model").loc[model]
        why = (f" It had the highest cross-validated ROC AUC of every model we tried "
               f"({cv['ROC_AUC']:.3f} ± {cv['ROC_AUC_SD']:.3f}).")

    stats = []
    if row is not None:
        stats = html.Div([
            kpi(f"{row['ROC_AUC']:.3f}", "ROC AUC on the 30,000-borrower test set", True),
            kpi(f"{row['PR_AUC']:.3f}", "PR AUC (default rate is only 6.7%, so 0.067 = random)"),
            kpi(f"{row['Recall']:.0%}", f"of actual defaulters caught (recall) at cutoff {row['Threshold']:.3f}"),
            kpi(f"{row['Precision']:.0%}", "of flagged borrowers actually defaulted (precision)"),
            kpi(f"{row['F1']:.3f}", f"F1 score; flags {row['Flagged Rate']:.1%} of borrowers"),
        ], className="kpi-row")

    return html.Div([
        html.H3(f"Best model: {model}"),
        html.P(f"{model} was selected as the final model.{why} The cutoff was tuned to maximize F1 on "
               f"training data, because the default 0.5 cutoff caught under 20% of defaulters."),
        stats,
        html.H3("Is it fair across income groups?", style={"marginTop": 18}),
        html.Ul([
            html.Li([html.B("Ranking is similar. "),
                     f"AUC ranges from {m['AUC'].min():.3f} to {m['AUC'].max():.3f} across the five income groups."]),
            html.Li([html.B("Predicted risk is well calibrated for every group. "),
                     f"Average predicted risk is within {m['Gap'].abs().max() * 100:.1f} percentage points of "
                     f"the actual default rate in every group."]),
            html.Li([html.B("Error rates are not equal. "),
                     f"{fpr_q1:.1%} of good borrowers in the lowest-income group are wrongly flagged vs "
                     f"{fpr_q4:.1%} in the highest ({fpr_q1 / fpr_q4:.1f}x as often)."]),
            html.Li([html.B("Why: "),
                     f"lower-income borrowers really do default more often ({test_rate['Q1']:.1%} vs "
                     f"{test_rate['Q4']:.1%} in the test set), so a well-calibrated model with one cutoff flags more of them. "
                     "When default rates differ, a model can't be calibrated and have equal error rates for every "
                     "group at the same time."]),
        ]),
    ], className="panel")


q1, q4 = eda.loc["Q1"], eda.loc["Q4"]
overview = html.Div([
    html.Div([html.H2("Do credit risk models treat every borrower fairly?"),
              html.P("Lenders use models to predict who will fall seriously behind on payments. A model can "
                     "look accurate on average while misjudging risk for some groups. We ask whether models "
                     "trained on 149,999 borrowers predict serious delinquency equally well across income "
                     "groups, and whether they over- or underestimate risk for lower-income borrowers.")],
             className="panel hero"),
    html.Div([kpi(f"{len(clean):,}", "borrowers after cleaning (one record with age 0 removed)"),
              kpi(f"{OVERALL_RATE:.1%}", "had a serious delinquency within two years"),
              kpi(f"{q1['Rate']:.1%} vs {q4['Rate']:.1%}", "default rate, lowest vs highest income (all borrowers)", True),
              kpi(f"{q1['OR']:.1f}×", "odds of default, lowest vs highest income (all borrowers)", True)], className="kpi-row"),
    html.Div([html.H3("Approach"), html.Ol([
        html.Li("Cleaned the data: kept missing-income borrowers as their own group, treated 96/98 "
                "late-payment codes as missing, removed an impossible age."),
        html.Li("80/20 train/test split stratified by default status; compared logistic regression "
                "(baseline, log-transformed, expanded), Random Forest and XGBoost with 5-fold CV."),
        html.Li("Tried PCA; kept the original features because PCA did not improve performance."),
        html.Li("Tuned each model's cutoff to maximize F1, since the default 0.5 cutoff caught under 20% "
                "of defaulters."),
        html.Li("Evaluated the final models once on the test set, separately for each income group."),
    ])], className="panel"),
    best_model_section(),
])

eda_tab = html.Div([graph(fig_default_rate()), graph(fig_odds())])

models_tab = html.Div([banner, *([graph(fig_cv())] if CV is not None else []), graph(fig_auc()),
                       *([test_table()] if TEST is not None else [])])

calibration_tab = html.Div([banner, html.Div(model_picker("cal-model"), className="controls"),
                            graph("cal-bars"), graph("cal-gap")])

errors_tab = html.Div([
    banner,
    html.Div([model_picker("err-model"),
              html.Div([html.Label("Cutoff"),
                        dcc.RadioItems(id="err-mode", value="opt" if THRESH else "rate", inline=True,
                                       options=([{"label": " Team's optimized cutoff  ", "value": "opt"}]
                                                if THRESH else []) +
                                               [{"label": " Flag the riskiest X% (slider)", "value": "rate"}])],
                       className="control"),
              html.Div([html.Label("Share of borrowers the lender flags as high risk"),
                        dcc.Slider(id="err-rate", min=0.05, max=0.40, step=0.01, value=0.10,
                                   marks={v: f"{int(v * 100)}%" for v in [0.05, 0.1, 0.2, 0.3, 0.4]})],
                       className="control wide")], className="controls"),
    graph("err-graph"),
    html.P(id="err-text", className="insight"),
])

CSS = """
body{margin:0;background:#F7F8FA;font-family:Inter,'Segoe UI',system-ui,sans-serif;color:#1E1E1E}
.page{max-width:1180px;margin:0 auto;padding:0 16px 32px}
.topbar{background:#1F3A5F;color:#fff;margin:0 -16px;padding:18px 24px;font-size:22px;font-weight:700}
.panel{background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:18px 20px;margin:16px 0}
.hero h2{margin:0 0 8px;color:#1F3A5F} .hero p{line-height:1.6;color:#374151;margin:0}
h3{margin:0 0 8px;color:#1F3A5F} li{margin-bottom:6px;line-height:1.5}
.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
.kpi{background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:18px}
.kpi-value{font-size:28px;font-weight:700;color:#1F3A5F} .kpi-value.accent{color:#E07A1F}
.kpi-label{font-size:14px;color:#6B7280;margin-top:4px}
.controls{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-end;background:#fff;border:1px solid #E5E7EB;
  border-radius:12px;padding:14px 20px;margin-top:16px}
.control.wide{flex:1;min-width:300px} label{display:block;font-size:13px;font-weight:600;color:#6B7280;margin-bottom:6px}
.banner{background:#FFF4E5;border:1px solid #F5C08A;color:#7A3E00;border-radius:10px;padding:10px 14px;
  margin-top:16px;font-size:14px;font-weight:600}
.insight{background:#fff;border-left:4px solid #E07A1F;border-radius:8px;padding:12px 16px;line-height:1.5}
.tab--selected{border-top:3px solid #E07A1F !important;color:#1F3A5F !important;font-weight:600}
"""

app = Dash(__name__, title="Credit Risk Fairness")
server = app.server  # used by gunicorn on Render
app.index_string = app.index_string.replace("{%css%}", "{%css%}<style>" + CSS + "</style>")

app.layout = html.Div([
    html.Div("Credit Risk Fairness · DS 6021 Final Project", className="topbar"),
    dcc.Tabs(style={"marginTop": 16}, children=[
        dcc.Tab(label="Overview", children=overview),
        dcc.Tab(label="Data & EDA", children=eda_tab),
        dcc.Tab(label="Model Comparison", children=models_tab),
        dcc.Tab(label="Calibration", children=calibration_tab),
        dcc.Tab(label="Error Rates", children=errors_tab),
    ]),
], className="page")


# ------------------------------------------------------------------ interactivity
@app.callback(Output("cal-bars", "figure"), Output("cal-gap", "figure"), Input("cal-model", "value"))
def calibration(model):
    m = METRICS[METRICS["Model"] == model].set_index("Group").reindex(["Overall", *GROUPS])
    x = [LABELS[g] for g in m.index]
    bars = go.Figure()
    bars.add_bar(name="Actual default rate", x=x, y=m["Actual"], marker_color=NAVY)
    bars.add_bar(name="Average predicted risk", x=x, y=m["Predicted"], marker_color=ORANGE)
    style(bars, f"{model}: predicted vs actual default rate", "Rate", ".1%")
    g = m.loc[GROUPS]
    gap = go.Figure(go.Bar(x=[LABELS[i] for i in g.index], y=g["Gap"], text=[f"{v:+.1%}" for v in g["Gap"]],
                           textposition="outside", marker_color=[ORANGE if v > 0 else NAVY for v in g["Gap"]]))
    gap.add_hline(y=0, line_color="#1E1E1E", line_width=1)
    style(gap, "Calibration gap: above 0 = overestimates risk, below 0 = underestimates",
          "Predicted minus actual", "+.1%", 340)
    span = max(g["Gap"].abs().max() * 1.35, 0.005)
    gap.update_yaxes(range=[-span, span])
    return bars, gap


@app.callback(Output("err-graph", "figure"), Output("err-text", "children"), Output("err-rate", "disabled"),
              Input("err-model", "value"), Input("err-mode", "value"), Input("err-rate", "value"))
def error_rates(model, mode, rate):
    col = MODELS[model]
    if mode == "opt" and model in THRESH:
        cutoff = THRESH[model]
        how = f"team's optimized cutoff = {cutoff:.3f}, flags {(preds[col] >= cutoff).mean():.1%} of borrowers"
    else:
        cutoff = np.quantile(preds[col], 1 - rate)
        how = f"flagging the riskiest {rate:.0%}, cutoff = {cutoff:.3f}"
    rows = []
    for g in ["Overall", *GROUPS]:
        d = rows_for(g)
        y, flagged = d["ActualDefault"].to_numpy(), d[col].to_numpy() >= cutoff
        rows.append({"Group": g, "FPR": flagged[y == 0].mean(), "FNR": (~flagged[y == 1]).mean()})
    er = pd.DataFrame(rows).set_index("Group")
    x = [LABELS[g] for g in er.index]
    fig = go.Figure()
    fig.add_bar(name="Good borrowers wrongly flagged (false positive rate)", x=x, y=er["FPR"], marker_color=ORANGE)
    fig.add_bar(name="Defaulters missed (false negative rate)", x=x, y=er["FNR"], marker_color=NAVY)
    style(fig, f"{model}: {how}", "Rate", ".0%", 420)
    fig.update_yaxes(range=[0, 1])
    text = (f"At this cutoff, {er.loc['Q1', 'FPR']:.1%} of good borrowers in the lowest-income group are "
            f"wrongly flagged vs {er.loc['Q4', 'FPR']:.1%} in the highest. The model misses "
            f"{er.loc['Q1', 'FNR']:.1%} of defaulters in Q1 and {er.loc['Q4', 'FNR']:.1%} in Q4.")
    return fig, text, mode == "opt"


if __name__ == "__main__":
    app.run(debug=True)