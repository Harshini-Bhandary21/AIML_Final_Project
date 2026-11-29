"""Turning a probability into advice: R/A/G band, expected loss in rupees, plain-language reasons and actions.

Reasons come from SHAP contributions of the champion; actions are FIXED RULES written by a human (not ML) and translated
into English / Hindi / Marathi.  The tool advises, it does not decide.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data as D

DEFAULT_MSP_PER_QUINTAL = 2369   # 2025-26 MSP for common paddy (Rs/quintal); editable in the UI. Check the current notified MSP.


@lru_cache(maxsize=1)
def champion():
    return joblib.load(C.DATA_DIR / "champion.joblib")


def band(p: float, amber: float = C.AMBER, red: float = C.RED) -> str:
    return "Red" if p >= red else "Amber" if p >= amber else "Green"


def normal_yield(code: int, year: int) -> float:
    """Reference ('normal') yield in kg/ha: the PMFBY-style reference of that year, else the district's latest available one."""
    P = D.panel()
    d = P[P.dist_code == code].sort_values("year")
    r = d[d.year == year].ref_t
    if len(r) and np.isfinite(r.iloc[0]):
        return float(r.iloc[0])
    last = d.ref_t.dropna()
    return float(last.iloc[-1]) if len(last) else float("nan")


def score(feats: pd.Series, code: int, year: int, area_ha: float | None = None, price_quintal: float = DEFAULT_MSP_PER_QUINTAL) -> dict:
    """Probability, band, expected severity and expected loss for one prepared feature vector."""
    ch = champion()
    cols = D.default_features()
    X1 = pd.DataFrame([feats[cols].astype(float).values], columns=cols)
    p = float(ch["clf"].predict_proba(X1)[0, 1])
    sev = float(ch["sev"].predict(X1)[0])                    # expected anomaly % if the season fails (negative)
    ny = normal_yield(code, year)
    out = {"p_failure": p, "risk": band(p), "expected_drop_if_fail_pct": -sev, "normal_yield_kgha": ny,
           "expected_yield_loss_kgha": p * (-sev / 100) * ny}
    if area_ha:
        kg = out["expected_yield_loss_kgha"] * area_ha
        out["expected_loss_rupees"] = kg * price_quintal / 100
        out["loss_if_fail_rupees"] = (-sev / 100) * ny * area_ha * price_quintal / 100
        out["area_ha"], out["price_quintal"] = area_ha, price_quintal
    return out


# ------------------------------------------------------------------ reasons (plain language, rule templates)
def _fmt(v, nd=0):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


TEMPLATES = {  # feature -> key of a sentence template (see TXT); {v} is the value
    "mid_dry_spell": "dry_spell", "early_dry_spell": "dry_spell_early", "mid_heat_days": "heat", "early_heat_days": "heat_early",
    "cum_mid_spei": "drought", "mid_spei": "drought_mid", "mid_rain": "rain_mid", "early_rain": "rain_early", "pre_rain": "rain_pre",
    "irrig_lag": "irrig", "hist_fail": "hist", "fail_last5": "hist5", "lag_anom": "last_year", "te_state_fail": "state_hist",
    "mid_warm_nights": "nights", "hist_sd": "volatile", "mid_tmax": "hot_mid", "mid_rainy_days": "rainy_days", "st_dry_cum_mid_spei": "state_drought", "mid_wbal": "wbal", "cum_mid_wbal": "wbal",
}


def reasons(contrib: list[dict], lang: str = "en", k: int = 3) -> list[dict]:
    """Top-k factors that RAISE the risk (positive contribution) as sentences in `lang`."""
    out = []
    for c in contrib:
        if c["contribution"] <= 0:
            continue
        f, v = c["feature"], c["value"]
        key = TEMPLATES.get(f)
        if key is None and f.startswith("z_"):
            key = TEMPLATES.get(f[2:])
        if key is None:
            continue                       # only phrases we can translate faithfully are shown to farmers
        else:
            val = v
            if f == "irrig_lag" and v is not None:
                val = v * 100
            elif f in ("hist_fail", "fail_last5", "te_state_fail", "st_dry_cum_mid_spei") and v is not None:
                val = v * 100
            txt = TXT[lang][key].format(v=_fmt(val, 1 if f in ("cum_mid_spei", "mid_spei") else 0))
        out.append({"text": txt, "feature": f, "impact": c["contribution"]})
        if len(out) == k:
            break
    return out


def actions(feats: pd.Series, p: float, lang: str = "en") -> list[str]:
    """Fixed, human-written advice rules triggered by the season's stress signals (always ends with insurance reminder)."""
    a = []
    g = lambda k: feats.get(k) if np.isfinite(feats.get(k, np.nan)) else None
    if (g("mid_dry_spell") or 0) >= 14 or (g("cum_mid_spei") or 0) <= -1:
        a.append("irrigation")
    if (g("mid_heat_days") or 0) >= 6 or (g("z_mid_heat_days") or 0) >= 1:
        a.append("heat")
    if (g("mid_heavy_rain_days") or 0) >= 3:
        a.append("drainage")
    if p >= C.AMBER:
        a.append("scout")
    a.append("insurance")
    return [TXT[lang]["act_" + k] for k in a]


UI = {
    "en": {"Red": "High risk", "Amber": "Watch", "Green": "Low risk"},
    "hi": {"Red": "उच्च जोखिम", "Amber": "सावधान", "Green": "कम जोखिम"},
    "mr": {"Red": "उच्च धोका", "Amber": "सावध रहा", "Green": "कमी धोका"},
}

TXT = {
    "en": {
        "dry_spell": "A {v}-day dry spell at flowering", "dry_spell_early": "A {v}-day dry spell during tillering",
        "heat": "{v} very hot days (35°C+) at flowering", "heat_early": "{v} very hot days during tillering",
        "drought": "Season water balance is in drought (SPEI {v})", "drought_mid": "Drought at flowering (SPEI {v})",
        "rain_mid": "Rain at flowering was only {v} mm", "rain_early": "Rain during tillering was only {v} mm", "rain_pre": "Pre-season rain was only {v} mm",
        "irrig": "Only {v}% of the area is irrigated", "hist": "This district failed in {v}% of earlier years", "hist5": "Failed in {v}% of the last 5 years",
        "last_year": "Last year's yield was {v}% vs normal", "state_hist": "The state has failed in {v}% of earlier seasons",
        "nights": "{v} warm nights at flowering", "volatile": "Yields here swing a lot from year to year (typical swing {v}%)",
        "hot_mid": "Hotter than usual at flowering ({v}°C average daytime high)", "rainy_days": "Only {v} rainy days at flowering", "state_drought": "{v}% of districts in the state are in drought", "wbal": "Water balance is {v} mm",
        "act_irrigation": "Give protective irrigation at flowering if you can; prioritise the driest plots.",
        "act_heat": "Irrigate in the evening to cool the crop during heat; consider a heat-tolerant variety next season.",
        "act_drainage": "Keep drainage channels open after heavy rain to avoid waterlogging.",
        "act_scout": "Visit the field this week and report to the agriculture office if the crop is wilting.",
        "act_insurance": "Check that your PMFBY crop insurance is active and note the claim-intimation window (72 hours of a loss).",
    },
    "hi": {
        "dry_spell": "फूल आने के समय {v} दिन का सूखा दौर", "dry_spell_early": "कल्ले निकलने के समय {v} दिन का सूखा दौर",
        "heat": "फूल आने के समय {v} बहुत गर्म दिन (35°C+)", "heat_early": "कल्ले निकलने के समय {v} बहुत गर्म दिन",
        "drought": "मौसम का जल संतुलन सूखे में है (SPEI {v})", "drought_mid": "फूल आने के समय सूखा (SPEI {v})",
        "rain_mid": "फूल आने के समय केवल {v} मिमी बारिश", "rain_early": "कल्ले निकलने के समय केवल {v} मिमी बारिश", "rain_pre": "मानसून-पूर्व बारिश केवल {v} मिमी",
        "irrig": "केवल {v}% क्षेत्र में सिंचाई है", "hist": "यह जिला पहले {v}% वर्षों में असफल रहा", "hist5": "पिछले 5 वर्षों में {v}% बार असफल",
        "last_year": "पिछले साल उपज सामान्य से {v}% थी", "state_hist": "राज्य पहले {v}% मौसमों में असफल रहा",
        "nights": "फूल आने के समय {v} गर्म रातें", "volatile": "यहाँ उपज साल-दर-साल बहुत घटती-बढ़ती है (सामान्य उतार-चढ़ाव {v}%)",
        "hot_mid": "फूल आने के समय सामान्य से अधिक गर्मी (औसत अधिकतम {v}°C)", "rainy_days": "फूल आने के समय केवल {v} बारिश वाले दिन", "state_drought": "राज्य के {v}% जिले सूखे में हैं", "wbal": "जल संतुलन {v} मिमी",
        "act_irrigation": "संभव हो तो फूल आने पर सुरक्षात्मक सिंचाई करें; सबसे सूखे खेतों को पहले दें।",
        "act_heat": "गर्मी में शाम को सिंचाई करें; अगले मौसम में गर्मी सहने वाली किस्म पर विचार करें।",
        "act_drainage": "भारी बारिश के बाद जल निकासी की नालियाँ खुली रखें ताकि पानी न भरे।",
        "act_scout": "इस सप्ताह खेत देखें और फसल मुरझा रही हो तो कृषि कार्यालय को बताएँ।",
        "act_insurance": "जाँचें कि आपका PMFBY फसल बीमा चालू है; नुकसान की सूचना 72 घंटे के भीतर दें।",
    },
    "mr": {
        "dry_spell": "फुलोऱ्याच्या वेळी {v} दिवसांचा कोरडा काळ", "dry_spell_early": "फुटवे येताना {v} दिवसांचा कोरडा काळ",
        "heat": "फुलोऱ्याच्या वेळी {v} अतिउष्ण दिवस (35°C+)", "heat_early": "फुटवे येताना {v} अतिउष्ण दिवस",
        "drought": "हंगामाचा पाणी समतोल दुष्काळात आहे (SPEI {v})", "drought_mid": "फुलोऱ्याच्या वेळी दुष्काळ (SPEI {v})",
        "rain_mid": "फुलोऱ्याच्या वेळी फक्त {v} मिमी पाऊस", "rain_early": "फुटवे येताना फक्त {v} मिमी पाऊस", "rain_pre": "मान्सूनपूर्व पाऊस फक्त {v} मिमी",
        "irrig": "फक्त {v}% क्षेत्र सिंचनाखाली आहे", "hist": "हा जिल्हा पूर्वी {v}% वर्षांत अपयशी ठरला", "hist5": "गेल्या 5 वर्षांपैकी {v}% वेळा अपयशी",
        "last_year": "गेल्या वर्षीचे उत्पादन सामान्यापेक्षा {v}% होते", "state_hist": "राज्य पूर्वी {v}% हंगामांत अपयशी ठरले",
        "nights": "फुलोऱ्याच्या वेळी {v} उष्ण रात्री", "volatile": "येथे उत्पादन दरवर्षी खूप कमी-जास्त होते (सामान्य चढउतार {v}%)",
        "hot_mid": "फुलोऱ्याच्या वेळी नेहमीपेक्षा जास्त उष्णता (सरासरी कमाल {v}°C)", "rainy_days": "फुलोऱ्याच्या वेळी फक्त {v} पावसाचे दिवस", "state_drought": "राज्यातील {v}% जिल्हे दुष्काळात आहेत", "wbal": "पाणी समतोल {v} मिमी",
        "act_irrigation": "शक्य असल्यास फुलोऱ्याच्या वेळी संरक्षित सिंचन द्या; सर्वात कोरड्या प्लॉटला प्राधान्य द्या.",
        "act_heat": "उष्णतेत संध्याकाळी पाणी द्या; पुढील हंगामात उष्णता सहन करणारा वाण विचारात घ्या.",
        "act_drainage": "जोरदार पावसानंतर पाणी साचू नये म्हणून निचऱ्याचे चर मोकळे ठेवा.",
        "act_scout": "या आठवड्यात शेताची पाहणी करा आणि पीक कोमेजत असल्यास कृषी कार्यालयाला कळवा.",
        "act_insurance": "तुमचा PMFBY पीक विमा चालू आहे का ते तपासा; नुकसानीची सूचना 72 तासांत द्या.",
    },
}
