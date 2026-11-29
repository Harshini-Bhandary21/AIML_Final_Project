"""Step 7: compact results report (PDF). Every number is read from the output tables produced by steps 1-6."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data/processed", ROOT / "outputs"
GREEN, AMBER, RED = "#2f6b3a", "#c98a1b", "#b23a2e"

F, FB = "Helvetica", "Helvetica-Bold"
sup = "/System/Library/Fonts/Supplemental/"
if os.path.exists(sup + "Arial.ttf"):
    pdfmetrics.registerFont(TTFont("Arial", sup + "Arial.ttf")); pdfmetrics.registerFont(TTFont("Arial-Bold", sup + "Arial Bold.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Italic", sup + "Arial Italic.ttf"))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic", boldItalic="Arial-Bold")
    F, FB = "Arial", "Arial-Bold"
INK, ACC, ACC_L, GRID, MUTED = (colors.HexColor(c) for c in ("#1f2933", GREEN, "#e8f1ea", "#c9d3cc", "#52606d"))
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName=F, fontSize=9.4, leading=13, textColor=INK, spaceAfter=3)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.4, textColor=MUTED)
cell = ParagraphStyle("c", parent=body, fontSize=7.9, leading=9.8, spaceAfter=0)
head = ParagraphStyle("h", parent=cell, fontName=FB, textColor=colors.white)
h1 = ParagraphStyle("h1", parent=body, fontName=FB, fontSize=12.5, leading=16, textColor=ACC, spaceBefore=8, spaceAfter=4)
title = ParagraphStyle("t", parent=body, fontName=FB, fontSize=16.5, leading=21)
P = lambda t, s=body: Paragraph(t, s)


def tbl(df, widths, bold_rows=()):
    data = [[Paragraph(str(c), head) for c in df.columns]] + \
           [[Paragraph(f"<b>{v}</b>" if i in bold_rows else str(v), cell) for v in r] for i, r in enumerate(df.values)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), .5, GRID), ("BACKGROUND", (0, 0), (-1, 0), ACC), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    st += [("BACKGROUND", (0, i + 1), (-1, i + 1), colors.HexColor("#eef5ef")) for i in bold_rows]
    t.setStyle(TableStyle(st)); return t


def callout(text):
    t = Table([[Paragraph(text, body)]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), ACC_L), ("LINEBEFORE", (0, 0), (0, -1), 3, ACC),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def img(path, w_mm):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(str(path), width=w_mm * mm, height=w_mm * mm * h / w)


def figures(pred, byyear):
    t = pred[pred.year.between(2005, 2015)]
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=170)
    x = byyear.index.values
    ax.bar(x - .2, byyear.actual_failure_rate * 100, .4, color="#9aa5b1", label="Actual share of districts that failed")
    ax.bar(x + .2, byyear.flagged_red_or_amber * 100, .4, color=AMBER, label="Share flagged Red/Amber in mid-September")
    ax.set_ylabel("% of rice districts"); ax.set_xticks(x); ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7, frameon=False, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Year-by-year test: forecasts issued mid-season, each year predicted by a model trained only on earlier years", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_by_year.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 3.2), dpi=170)
    for col, lab, c, ls in (("p_fail_full", "XGBoost, full season", GREEN, "-"), ("p_fail_mid", "XGBoost, mid-season", AMBER, "-"),
                            ("p_fail_lr_mid", "Logistic reg., mid-season", "#52606d", "--")):
        pr, rc, _ = precision_recall_curve(t.failure, t[col])
        ax.plot(rc, pr, color=c, ls=ls, lw=1.3, label=f"{lab} (AP {average_precision_score(t.failure, t[col]):.2f})")
    ax.axhline(t.failure.mean(), color="#999", lw=.8, ls=":", label=f"No skill ({t.failure.mean():.2f})")
    ax.set_xlabel("Recall (share of failures caught)"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1)
    ax.legend(fontsize=6.5, frameon=False); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7)
    ax.set_title("Precision–recall, test years 2005–2015", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_pr_curve.png"); plt.close(fig)


def main():
    reg = pd.read_csv(OUT / "table_regression.csv"); clf = pd.read_csv(OUT / "table_classification.csv")
    abl = pd.read_csv(OUT / "table_ablation.csv"); lv = pd.read_csv(OUT / "table_advisory_levels.csv")
    byyear = pd.read_csv(OUT / "table_by_year.csv", index_col=0); pred = pd.read_csv(PROC / "predictions.csv")
    ar = pd.read_csv(OUT / "apriori_rules.csv"); adv = pd.read_csv(OUT / "advisory_2015.csv")
    zsum = pd.read_csv(OUT / "zones_summary.csv"); zsel = pd.read_csv(OUT / "zones_model_selection.csv")
    val = json.load(open(OUT / "data_validation.json"))
    rules_txt = (OUT / "decision_tree_rules.txt").read_text()
    figures(pred, byyear)

    t = pred[pred.year.between(2005, 2015)]
    full = clf[clf.Features == "Full season"].sort_values("PR-AUC", ascending=False)
    mid = clf[clf.Features == "Mid-season"].sort_values("PR-AUC", ascending=False)
    bm, bf = mid.iloc[0], full.iloc[0]
    base = clf.iloc[0]["PR-AUC"]
    regb = reg.sort_values("RMSE").iloc[0]; trend = reg[reg.Model.str.startswith("Reference")].iloc[0]
    red = lv[lv.risk == "Red"].iloc[0]; amb = lv[lv.risk == "Amber"].iloc[0]; grn = lv[lv.risk == "Green"].iloc[0]
    caught = red.share_of_all_failures + amb.share_of_all_failures

    s = []
    s += [P("Stage-Stress Crop-Failure Early Warning: Results", title),
          P(f"Kharif rice · {val['districts']} Indian districts · test years 2005–2015 ({len(t):,} district-seasons) · "
            "base paper: Thulasi et al., IEEE ETAACT 2026", small), Spacer(1, 5),
          callout(f"<b>Main result.</b> In mid-September, weeks before harvest, the system ranks crop failures far above chance: "
                  f"<b>{bm.Model}</b> reaches ROC-AUC <b>{bm['ROC-AUC']:.2f}</b> and PR-AUC <b>{bm['PR-AUC']:.2f}</b> "
                  f"(no-skill PR-AUC = {base:.2f}, i.e. {bm['PR-AUC']/base:.1f}× better). "
                  f"Districts flagged <b>Red</b> failed <b>{red.failure_rate_in_level*100:.0f}%</b> of the time vs "
                  f"<b>{grn.failure_rate_in_level*100:.0f}%</b> for Green, and Red + Amber together caught "
                  f"<b>{caught*100:.0f}%</b> of all failures. Every test year was predicted by a model trained only on earlier years.")]

    s += [P("1. Data and protocol", h1),
          P(f"Yields: ICRISAT district data ({val['districts']} rice districts with ≥5,000 ha, 1990–2015). Failure = yield ≥20% below "
            f"the district reference yield = average of the best 5 of the previous 7 years, as used by PMFBY crop insurance (base rate {t.failure.mean()*100:.1f}% in test years). "
            f"Weather: IMD daily gridded rainfall (0.25°) and temperature (1°), averaged over 2021 district polygons. "
            f"<b>Check of the weather extraction:</b> our IMD-derived monthly Jun–Oct rainfall correlates r = {val['rain_r']:.2f} "
            f"with ICRISAT's own district rainfall columns (n = {val['n']:,})."),
          P("Features per stage (June, July, Aug–mid Sep, mid Sep–Oct): rainfall, rainy days, heavy-rain days (≥64.5 mm), longest dry spell "
            "(<2.5 mm), mean Tmax/Tmin, heat days (Tmax ≥35 °C), warm nights (Tmin ≥25 °C), growing degree days and SPEI (log-logistic, "
            "reference 1990–2004), plus last year's anomaly, irrigated share and agro-climatic zone. The mid-season model uses only data up "
            "to 15 September. Hyper-parameters and thresholds were tuned on 1997–2004; test = 2005–2015, rolling forward one year at a time.", small)]

    c = clf.copy()
    c["Model"] = c.Model; cols = ["Model", "Features", "ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"]
    c = c[cols].copy()
    for k in cols[2:]: c[k] = c[k].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    order = [0] + list(full.index) + list(mid.index)
    c = c.loc[order].reset_index(drop=True)
    bold = [i for i, r in c.iterrows() if r.Model == bm.Model and r.Features == "Mid-season" or r.Model == bf.Model and r.Features == "Full season"]
    s += [P("2. Crop-failure early warning (classification, Unit 4–5)", h1),
          tbl(c, [42 * mm, 24 * mm, 20 * mm, 20 * mm, 20 * mm, 22 * mm, 18 * mm], bold),
          P("Recall/precision/F1 use a threshold fixed on the tuning years (max F2, recall-weighted). PR-AUC is the key ranking metric because "
            "failures are a minority class.", small)]
    s += [KeepTogether([Spacer(1, 4), Table([[img(OUT / "fig_pr_curve.png", 86), img(OUT / "fig_shap_importance.png", 88)]],
                                         colWidths=[88 * mm, 88 * mm])])]

    r = reg.copy()
    for k in ("MAE", "RMSE", "R2"): r[k] = r[k].map(lambda v: f"{v:.2f}")
    s += [P("3. Yield-anomaly forecasting (regression ladder, Unit 3–5)", h1),
          tbl(r.rename(columns={"MAE": "MAE (% pts)", "RMSE": "RMSE (% pts)", "R2": "R²"}),
              [80 * mm, 30 * mm, 30 * mm, 30 * mm], [r.index[r.Model == regb.Model][0]]),
          P(f"Best: {regb.Model}, RMSE {regb.RMSE:.2f} vs {trend.RMSE:.2f} for the reference-yield baseline "
            f"({(1-regb.RMSE/trend.RMSE)*100:.0f}% lower). R² here is honest out-of-time skill on <i>anomalies</i>; it is not comparable to the "
            "base paper's R² = 0.95 on raw yield, which mostly reflects differences between districts.", small)]

    a = abl.copy()
    lab = {"AVG": "Monthly averages only", "FULL_noctx": "Stage-stress only", "FULL": "Stage-stress + context",
           "AVG+FULL": "Averages + stage-stress + context"}
    a["Feature set"] = a["Feature set"].map(lab)
    for k in ("ROC-AUC", "PR-AUC", "Anomaly RMSE", "Anomaly R2"): a[k] = a[k].map(lambda v: f"{v:.3f}")
    s += [P("4. Ablation: do stage-stress features beat monthly averages? (base paper's claim)", h1),
          tbl(a.rename(columns={"Anomaly R2": "Anomaly R²", "Model": "Model (clf / reg)"}),
              [52 * mm, 34 * mm, 20 * mm, 20 * mm, 24 * mm, 24 * mm]),
          P("Logistic regression rows use Ridge for the regression columns; XGBoost rows use XGBoost regression. Context = last year's anomaly, "
            "irrigated share, zone.", small)]

    s += [P("5. Year-by-year behaviour and advisory levels (Unit 1 rule layer)", h1), img(OUT / "fig_by_year.png", 172)]
    l = lv.copy()
    l["failure_rate_in_level"] = (l.failure_rate_in_level * 100).map("{:.0f}%".format)
    l["share_of_all_failures"] = (l.share_of_all_failures * 100).map("{:.0f}%".format)
    s += [tbl(l.rename(columns={"risk": "Advisory level", "district_years": "District-seasons", "actual_failures": "Actual failures",
                                "failure_rate_in_level": "Failure rate in level", "share_of_all_failures": "Share of all failures"}),
              [34 * mm, 34 * mm, 34 * mm, 36 * mm, 36 * mm])]
    top = adv.head(6)[["state", "district", "risk", "p_failure", "actual_anomaly_pct", "top_reasons"]]
    top = top.rename(columns={"p_failure": "P(fail)", "actual_anomaly_pct": "Actual anomaly %", "top_reasons": "Top reasons (SHAP)"})
    s += [P("Highest-risk 2015 advisories (issued mid-September 2015 by a model trained on 1997–2014) and what actually happened:", small),
          tbl(top, [22 * mm, 24 * mm, 13 * mm, 13 * mm, 18 * mm, 84 * mm])]

    s += [P("6. Explanations: decision-tree and Apriori rules (Units 5–6)", h1),
          img(OUT / "fig_shap_dependence.png", 150),
          P("Pruned decision tree (depth 3, trained 1997–2014):", small),
          Paragraph(rules_txt.replace("\n", "<br/>").replace(" ", "&nbsp;"), ParagraphStyle("m", parent=cell, fontName="Courier", fontSize=6.6, leading=8))]
    a2 = ar.head(8).copy()
    for k in ("support", "confidence", "lift", "confidence_2015"): a2[k] = a2[k].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    s += [P("Apriori rules with consequent FAILURE (mined on 1997–2014; last two columns check them on unseen 2015):", small),
          tbl(a2.rename(columns={"antecedents": "IF (climate conditions)", "n_2015": "n 2015", "confidence_2015": "conf. 2015"}),
              [80 * mm, 17 * mm, 20 * mm, 15 * mm, 18 * mm, 20 * mm])]

    z = pd.DataFrame({"Zone": zsum.zone.astype(int), "Districts": zsum.districts.astype(int),
                      "Season rain (mm)": zsum.season_rain_mm.round(0).astype(int), "Rain CV": zsum.rain_cv.round(2),
                      "Aug–Sep Tmax (°C)": zsum.mid_tmax.round(1), "Heat days": zsum.mid_heat_days.round(1),
                      "Irrigated share": zsum.irrig_share.round(2)})
    s += [P("7. Agro-climatic zones (Unit 6)", h1),
          Table([[img(OUT / "fig_zones_pca.png", 84), tbl(z, [10 * mm, 13 * mm, 14 * mm, 11 * mm, 15 * mm, 12 * mm, 14 * mm])]],
                colWidths=[86 * mm, 92 * mm]),
          P(f"K-means k chosen by silhouette (k = {len(z)}, silhouette {zsel.kmeans_silhouette.max():.2f}); Ward hierarchical clustering "
            f"best silhouette {zsel.ward_silhouette.max():.2f}. Zones use 1990–2004 climate normals and irrigation only — never yield.", small)]

    if (OUT / "forecast_2016_2026.csv").exists():
        lvv = pd.read_csv(OUT / "table_live_validation.csv", index_col=0)["value"]
        fy = pd.read_csv(OUT / "table_forecast_by_year.csv")
        fc = pd.read_csv(OUT / "forecast_2016_2026.csv")
        f26 = fc[fc.year == 2026].head(8)[["state", "district", "risk", "p_failure", "top_reasons"]]
        fyt = pd.DataFrame({"Kharif season": fy.year, "Red districts": (fy.red * 100).map("{:.0f}%".format),
                            "Amber districts": (fy.amber * 100).map("{:.0f}%".format),
                            "Mean P(failure)": fy.mean_p_failure.map("{:.2f}".format),
                            "Median seasonal rain vs 1990–2015 normal": fy.median_rain_departure_pct.map("{:+.0f}%".format)})
        s += [P("8. Live forecast for 2016–2026 (current conditions)", h1),
              P(f"Recent district yields after 2015 are not available, so the live model uses weather, SPEI, irrigated share and zone "
                f"(no last-year anomaly). Tested the same way on 2005–2015 it reaches ROC-AUC {lvv['ROC-AUC']:.2f} and PR-AUC "
                f"{lvv['PR-AUC']:.2f} (no-skill {lvv['base_rate']:.2f}); Red districts failed {lvv['red_failure_rate']*100:.0f}% of the time vs "
                f"{lvv['green_failure_rate']*100:.0f}% for Green. Weather: IMD yearly archive 2016–2025 and IMD real-time data for 2026.", small),
              Table([[img(OUT / "fig_risk_map_2026.png", 80), tbl(fyt, [17 * mm, 15 * mm, 16 * mm, 16 * mm, 30 * mm])]],
                    colWidths=[82 * mm, 96 * mm]),
              P("Highest-risk districts, kharif 2026 (official 2026 yields are not yet published — these are genuine forecasts):", small),
              tbl(f26.rename(columns={"p_failure": "P(fail)", "top_reasons": "Top reasons (SHAP)"}),
                  [26 * mm, 28 * mm, 13 * mm, 14 * mm, 93 * mm])]

    v2p = OUT / "final_model_v2.json"
    if v2p.exists():
        import json as _json
        v2 = _json.load(open(v2p)); ci = v2["bootstrap_95ci"]; t, tb = v2["test"], v2["test_baseline"]
        sd, bsd = v2.get("test_seed_mean_sd", {}), v2.get("baseline_seed_mean_sd", {})
        rt, rb, rec = v2["regressor_test"], v2["regressor_baseline_test"], v2.get("recent_2016_2022", {})
        sig = lambda k: "yes" if ci[k]["significant"] else "no"
        d = lambda k: f"{ci[k]['difference'][0]:+.3f} to {ci[k]['difference'][1]:+.3f}"
        mt = pd.DataFrame([
            ["PR-AUC", f"{tb['PR-AUC']:.3f}", f"{t['PR-AUC']:.3f}" + (f" ± {sd['PR-AUC'][1]:.3f}" if "PR-AUC" in sd else ""), d("PR-AUC"), sig("PR-AUC")],
            ["ROC-AUC", f"{tb['ROC-AUC']:.3f}", f"{t['ROC-AUC']:.3f}", d("ROC-AUC"), sig("ROC-AUC")],
            ["Brier (lower is better)", f"{tb['Brier']:.4f}", f"{t['Brier']:.4f}", d("Brier"), sig("Brier")],
            ["Recall at Red+Amber (P ≥ 0.20)", f"{tb['Recall@RA']:.3f}", f"{t['Recall@RA']:.3f}", "–", "–"],
            ["Regression RMSE (pp)", f"{rb['test_RMSE']:.2f}", f"{rt['test_RMSE']:.2f}", d("RMSE"), sig("RMSE")],
            ["Regression R² (anomaly)", f"{rb['test_R2']:.3f}", f"{rt['test_R2']:.3f}", d("R2"), sig("R2")],
            ["Yield-level R² (reference × (1 + anomaly))", f"{rb['test_R2_yield_level']:.3f}", f"{rt['test_R2_yield_level']:.3f}", "–", "–"]],
            columns=["Metric (test 2005–2015)", "Round 1", "Round 2", "95% CI of change", "Significant"])
        ab = pd.read_csv(OUT / "table_ablation_v2.csv")
        abc = ab[(ab.task == "classification") & ab["val_PR-AUC"].notna()][["step", "variant", "val_PR-AUC", "test_PR-AUC", "test_ROC-AUC"]].copy()
        abc["variant"] = abc.variant.str.slice(0, 46)
        abc = abc.rename(columns={"val_PR-AUC": "Val PR-AUC (2000–04)", "test_PR-AUC": "Test PR-AUC", "test_ROC-AUC": "Test ROC-AUC"}).round(3)
        s += [P("8b. Improvement round 2 (both models)", h1),
              P(f"New features: neighbouring districts' same-season weather, drought × unirrigated-share interactions, standardised water "
                f"balance at 1.5 and 2 months, last 3 years' anomalies and failure counts, and expanding-mean target encodings of district and "
                f"state (earlier years only). Models tried: random forest (re-weighted and not), balanced random forest, LightGBM (plain, monotone "
                f"constraints, focal loss), soft voting and stacking, Optuna tuning; Huber, quantile and hurdle regression. CatBoost has no build for "
                f"this Python version. Every keep/drop decision used the 2000–2004 validation years; the 2005–2015 test was only reported. "
                f"Final classifier: {v2['classifier']} on {len(v2['features'])} features ({v2['calibration']} calibration); final regressor: {v2['regressor']}.", small),
              tbl(mt, [58 * mm, 22 * mm, 30 * mm, 38 * mm, 22 * mm]),
              P("Ablation (classification). 'Val' = inner forward-chaining on 2000–2004 used for choices; 'Test' = 2005–2015, reported only:", small),
              tbl(abc, [22 * mm, 74 * mm, 26 * mm, 24 * mm, 24 * mm])]
        if rec:
            s += [P(f"Untouched 2016–2022 holdout (DES yields): ROC-AUC {rec['final']['ROC-AUC']:.3f} vs {rec['baseline']['ROC-AUC']:.3f}, PR-AUC "
                    f"{rec['final']['PR-AUC']:.3f} vs {rec['baseline']['PR-AUC']:.3f} (round 2 vs round 1); regression R² "
                    f"{rec.get('reg_final', {}).get('R2', float('nan')):.3f} vs {rec.get('reg_baseline', {}).get('R2', float('nan')):.3f}. "
                    f"Why anomaly R² is the honest one: yield-level R² mostly measures how well we know that Punjab yields more than Odisha "
                    f"(the reference yield), not what this season's weather does.", small)]

    s += [P("9. Limitations", h1),
          P("ICRISAT yield is the annual district total for rice (all seasons), so non-kharif rice adds noise. One national stage calendar is "
            "used for all districts. District weather uses 2021 boundaries for districts that were split later (same climate, slightly "
            "different area). Results show association, not causation; irrigation and management are only partly captured.", small)]

    doc = SimpleDocTemplate(str(OUT / "Results_Report.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm, title="Crop-Failure Early Warning: Results")
    def foot(cv, dd):
        cv.saveState(); cv.setFont(F, 7); cv.setFillColor(MUTED)
        cv.drawString(18 * mm, 8 * mm, "AIML 2304322T · Stage-stress crop-failure early warning · results generated by src/07_report.py")
        cv.drawRightString(192 * mm, 8 * mm, f"Page {dd.page}"); cv.restoreState()
    doc.build(s, onFirstPage=foot, onLaterPages=foot)
    print("saved", OUT / "Results_Report.pdf")


if __name__ == "__main__":
    main()
