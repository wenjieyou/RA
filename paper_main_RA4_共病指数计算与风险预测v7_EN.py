# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 11:48:15 2026

@author: wenjie
"""

# =============================================================================
# main_RA4_RA_Comorbidity_Index_Calculation_and_Risk_Prediction [Revised v5.0]
#
# Revision basis: Queries 1-3 (revised in v2-v4) + Query 4 response document (added in v5)
#
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ v5 New Revisions (relative to v4, synchronized with RA1-v7/RA2-v6/RA3-v6) │
# │                                                                         │
# │ [Bug Fixes]                                                             │
# │   Bug1 ✅ Fixed missing StandardScaler import -> NameError resolved     │
# │   Bug2 ✅ Fixed SHAP LinearExplainer mismatch with training data         │
# │   Bug3 ✅ Fixed "visit_count" column referenced before creation         │
# │                                                                         │
# │ [E] TUMOR_SUBMAP: Fine-grained tumor subclassification dictionary      │
# │   - Excluded from BACI score; used for Module 11 tumor specific stats   │
# │                                                                         │
# │ [F] Module 11: Comorbid tumor specific analysis (Query 4-1)             │
# │   - Subclassification prevalence x risk stratification cross-stats      │
# │   - Logit regression: Age/Gender/Visit count -> Comorbid tumor OR       │
# │                                                                         │
# │ [G] Module 12: Anemia etiology classification mining (Query 4-2)        │
# │   - Four comorbidity clusters: GI/Nutritional/Hematologic/ACD           │
# │   - Conditional prob P(Etiology|Anemia) + Lift + Chi-squared test      │
# │                                                                         │
# │ [H] Figure 8: RA-BACI score boxplot for tumor patients                  │
# └─────────────────────────────────────────────────────────────────────────┘
# =============================================================================

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import shap
import os

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         250,
})


# =============================================================================
# 1. Data Loading
# =============================================================================

df = pd.read_excel("data/cleaned_data_去除箭头标记_97523.xlsx")

# Standardize column names from original dataset
df = df.rename(columns={
    "入院时间": "admission_date",
    "出院时间": "discharge_date",
    "住院号": "inpatient_id",
    "出院诊断": "discharge_diagnosis",
    "年龄": "age",
    "性别": "gender",
    "住址": "address",
    "科室": "department",
    "住院次数": "visit_count"
})

df["admission_date"] = pd.to_datetime(df["admission_date"], errors="coerce")
df["discharge_date"] = pd.to_datetime(df["discharge_date"], errors="coerce")

print(f"Original records: {len(df):,}  Unique Inpatient IDs: {df['inpatient_id'].nunique():,}")


# =============================================================================
# 2. ICD-10 Comorbidity Extraction Dictionary (RMD Open Compliant)
# =============================================================================

ICD10_MAP = {
    # -- RA Core --
    "Rheumatoid arthritis": [
        r"类风湿[性]?关节炎",
        r"血清反应[阳阴]性[的]?类风湿",
    ],

    # -- BACI Original Items --
    "Hematologic malignancy": [
        r"淋巴瘤", r"弥漫大B细胞淋巴瘤",
        r"白血病", r"骨髓瘤", r"骨髓增生",
    ],
    "COPD": [
        r"慢性阻塞性肺[病疾]+",
        r"慢阻肺", r"肺气肿", r"慢性支气管炎",
        r"慢性肺源性心脏病", r"肺大[疱泡]",
    ],
    "Diabetes mellitus": [
        r"(?:2型|类固醇性|继发性)?糖尿病(?:性|伴有)?",
    ],
    "Iron deficiency anemia": [
        r"缺铁性贫血",
    ],
    "Congestive heart failure": [
        r"(?:慢性|急性)?心力衰竭",
        r"心功能(?:Ⅰ|Ⅱ|Ⅲ|Ⅳ|I|II|III|IV)(?:级|级\(NYHA分级\))?",
        r"心功能不全",
    ],
    "Cerebrovascular disease": [
        r"(?:腔隙性|陈旧性)?脑梗(?:死|塞)",
        r"脑梗死(?:个人史|后遗症)?",
        r"后循环缺血",
        r"脑出血(?:个人史)?",
        r"(?:大脑|脑)动脉粥样硬化",
    ],
    "Coronary heart disease": [
        r"冠状动脉粥样硬化性心脏病",
        r"冠心病", r"陈旧性心肌梗死",
        r"急性(?:非ST段抬高型)?心肌梗死",
        r"急性冠脉综合征",
    ],
    "Connective tissue disease": [
        r"系统性红斑狼疮", r"结缔组织病",
        r"干燥综合征", r"重叠综合征",
        r"血管炎", r"多肌炎",
    ],
    "Renal disease": [
        r"肾功能不全",
        r"慢性肾脏病[1-5期]*",
        r"急性肾[功能不全损伤衰竭]+",
        r"肾性贫血",
    ],
    "Liver disease": [
        r"肝硬化(?:失代偿期)?",
        r"肝功能不全",
        r"(?:血吸虫性|乙型肝炎后)?肝硬化",
    ],

    # -- RA-BACI Extended Items --
    "Interstitial lung disease": [
        r"间质性肺[炎病]",
        r"肺间质纤维化",
        r"类风湿性关节炎伴肺间质",
        r"抗合成酶综合征",
    ],
    "Osteoporotic fracture": [
        r"骨质疏松伴有病理性骨折",
        r"(?:陈旧性)?(?:胸椎|腰椎|椎体)(?:压缩性)?骨折",
        r"(?:陈旧性)?股骨(?:颈|粗隆间)骨折",
        r"(?:陈旧性)?肋骨骨折",
    ],
    "Bronchiectasis": [
        r"支气管扩张",
    ],
    "Pulmonary infection": [
        r"肺部感染", r"社区获得性肺炎",
        r"细菌性肺炎", r"重症肺炎",
        r"肺真菌感染", r"^肺炎$",
    ],
    "Respiratory failure": [
        r"(?:I|Ⅰ|Ⅱ|II|型)*呼吸衰竭",
    ],
    "Pulmonary hypertension": [
        r"肺动脉高压[中度重度轻度]*",
    ],
    "Other anemia": [
        r"(?:轻度|中度|重度|慢性失血性|肾性)?贫血",
        r"全血细胞减少",
    ],

    # -- Other Comorbidities (Descriptive Stats, Excluded from BACI) --
    "Hypertension": [r"(?:原发性)?高血压[病]?"],
    "Arrhythmia": [r"(?:阵发性)?心房颤动", r"(?:房性|室性)?期前收缩",
                   r"窦性心动(?:过缓|过速)", r"束支传导阻滞"],
    "Valvular heart disease": [r"心脏瓣膜病", r"二尖瓣反流", r"三尖瓣关闭不全"],
    "Arteriosclerosis": [r"动脉硬化", r"动脉粥样硬化", r"颈动脉斑块"],
    "Hyperlipidemia": [r"高脂血症", r"高胆固醇血症", r"高甘油三酯血症"],
    "Venous thrombosis": [r"静脉血栓", r"深静脉血栓", r"肺栓塞"],
    "Hyperuricemia": [r"高尿酸血症", r"痛风"],
    "Thyroid disease": [r"甲状腺", r"甲亢", r"甲减", r"桥本"],
    "Hypoalbuminemia/Malnutrition": [
        r"低蛋白血症", r"低白蛋白血症",
        r"营养不良", r"蛋白质营养不良",
    ],
    "Electrolyte disturbance": [
        r"电解质紊乱", r"低钾血症", r"高钾血症",
        r"低钠血症", r"高钠血症", r"低钙血症",
    ],
    "Gastritis/Peptic ulcer": [r"胃炎", r"胃溃疡", r"十二指肠溃疡"],
    "Gallbladder disease": [r"胆囊炎", r"胆石症", r"胆囊结石"],
    "Neurological disease": [r"帕金森[病综合征]+", r"痴呆", r"脑萎缩", r"周围神经病"],
    "Solid malignant tumor": [r"(?:甲状腺|肝|胰|肺|鼻咽)恶性肿瘤", r"癌", r"肿瘤转移"],
    "Pulmonary nodule/lesion": [
        r"肺结节", r"肺占位", r"肺占位性病变",
        r"肺部阴影", r"肺部肿物",
    ],
    "Renal cyst/lesion": [
        r"肾囊肿", r"单纯性肾囊肿", r"多囊肾",
        r"肾囊性病变", r"肾占位",
    ],
    "Pulmonary tuberculosis": [r"(?:陈旧性|活动性)?肺结核", r"结核个人史"],
    "Pleural lesion": [r"胸腔积液", r"胸膜[肥厚炎]+", r"心包[积液炎]+"],
}

# Fine-grained Tumor Subclassification Dictionary
TUMOR_SUBMAP = {
    "Respiratory system tumor": [
        r"肺癌", r"肺恶性肿瘤", r"支气管癌",
        r"肺[腺鳞小大]细胞癌", r"非小细胞肺癌", r"小细胞肺癌",
    ],
    "Digestive system tumor": [
        r"胃癌", r"胃恶性肿瘤",
        r"结直肠癌", r"结肠癌", r"直肠癌",
        r"食管癌", r"食管恶性肿瘤",
        r"肝癌", r"肝细胞癌", r"原发性肝癌",
        r"胰腺癌", r"胰腺恶性肿瘤",
        r"胆管癌", r"胆囊癌",
    ],
    "Gynecological tumor": [
        r"乳腺癌", r"乳腺恶性肿瘤",
        r"宫颈癌", r"子宫颈癌",
        r"卵巢癌", r"卵巢恶性肿瘤",
        r"子宫内膜癌", r"子宫体癌", r"子宫恶性肿瘤",
    ],
    "Hematologic malignancy_sub": [
        r"淋巴瘤", r"非霍奇金淋巴瘤", r"霍奇金淋巴瘤",
        r"白血病", r"急性白血病", r"慢性白血病",
        r"多发性骨髓瘤", r"骨髓增生异常综合征", r"MDS",
    ],
    "Urological tumor": [
        r"肾癌", r"肾细胞癌", r"肾盂癌",
        r"膀胱癌", r"膀胱恶性肿瘤",
        r"前列腺癌", r"前列腺恶性肿瘤",
    ],
}


# =============================================================================
# 3. Comorbidity Extraction Function
# =============================================================================

def extract_diseases(text: str) -> set:
    if not isinstance(text, str):
        return set()
    terms = [t.strip() for t in re.split(r"[,，；;\n]", text) if t.strip()]
    found = set()
    for disease, patterns in ICD10_MAP.items():
        for term in terms:
            for pat in patterns:
                if re.search(pat, term, re.IGNORECASE):
                    found.add(disease)
                    break
            if disease in found:
                break
    return found


# =============================================================================
# 4. Cumulative Comorbidity Aggregation (Full Course)
# =============================================================================

print("\n" + "="*60)
print("[Query 1 Revision] Cumulative Comorbidities Aggregation")

df_sorted = df.sort_values(["inpatient_id", "admission_date"]).copy()

print("  Extracting comorbidities row-by-row...")
comorbidity_records = df_sorted["discharge_diagnosis"].apply(extract_diseases)

for d in ICD10_MAP:
    df_sorted[d] = comorbidity_records.apply(lambda s, _d=d: int(_d in s))

# OR Aggregation by Inpatient ID
agg_dict = {col: "max" for col in ICD10_MAP.keys()}
df_cumulative = (
    df_sorted
    .groupby("inpatient_id")
    .agg(agg_dict)
    .reset_index()
)

print(f"  Cumulative aggregation completed: Total {len(df_cumulative):,} patients")
print(f"  Patients with RA diagnosis: {df_cumulative['Rheumatoid arthritis'].sum():,}")


# =============================================================================
# 5. Baseline Age at First RA Diagnosis
# =============================================================================

print("\n[Query 2 Revision] Baseline Age -> Age at First RA Diagnosis")

df_ra_first = (
    df_sorted[df_sorted["Rheumatoid arthritis"] == 1]
    .sort_values("admission_date")
    .drop_duplicates(subset="inpatient_id", keep="first")
    [["inpatient_id", "age", "gender", "address",
      "admission_date", "discharge_date", "department"]]
    .rename(columns={"age": "baseline_age", "admission_date": "ra_first_diag_date"})
)

print(f"  Successfully extracted RA baseline diagnosis: {len(df_ra_first):,} patients")

df_person = df_cumulative.merge(df_ra_first, on="inpatient_id", how="inner")
df_ra = df_person[df_person["Rheumatoid arthritis"] == 1].copy().reset_index(drop=True)
print(f"  RA patients: {len(df_ra):,} records")

# Bug 3 fix: Compute visit count if missing
if "visit_count" not in df_ra.columns:
    _visit_cnt = df.groupby("inpatient_id").size().rename("visit_count")
    df_ra = df_ra.join(_visit_cnt, on="inpatient_id", how="left")
    df_ra["visit_count"] = df_ra["visit_count"].fillna(1).astype(int)


# =============================================================================
# 6. BACI / RA-BACI Weights Definition
# =============================================================================

BACI_WEIGHTS = {
    # Original BACI Items (Chalmers JD et al. ERJ 2016)
    "Hematologic malignancy":    8,
    "Liver disease":             4,
    "COPD":                      3,
    "Diabetes mellitus":         3,
    "Iron deficiency anemia":   3,
    "Congestive heart failure":  3,
    "Cerebrovascular disease":   2,
    "Coronary heart disease":    2,
    "Connective tissue disease": 2,
    "Renal disease":             2,
    # RA-BACI Extended Items
    "Interstitial lung disease": 4,
    "Respiratory failure":       3,
    "Pulmonary hypertension":    3,
    "Osteoporotic fracture":     3,
    "Pulmonary infection":       2,
    "Bronchiectasis":            2,
    "Other anemia":              1,
}

ORIG_ITEMS = {k: v for k, v in BACI_WEIGHTS.items()
              if k in ["Hematologic malignancy", "Liver disease", "COPD", "Diabetes mellitus",
                       "Iron deficiency anemia", "Congestive heart failure", "Cerebrovascular disease", 
                       "Coronary heart disease", "Connective tissue disease", "Renal disease"]}
EXT_ITEMS  = {k: v for k, v in BACI_WEIGHTS.items() if k not in ORIG_ITEMS}
COMORBIDITY_COLS = list(BACI_WEIGHTS.keys())


def _age_weight_vec(age_series: pd.Series) -> pd.Series:
    """Age weights: 50-59 (+1), 60-69 (+2), 70-79 (+3), >=80 (+4)"""
    w = pd.Series(0.0, index=age_series.index)
    w[age_series.between(50, 59)] = 1
    w[age_series.between(60, 69)] = 2
    w[age_series.between(70, 79)] = 3
    w[age_series >= 80]           = 4
    return w


def _weighted_sum(df_src: pd.DataFrame, items: dict) -> pd.Series:
    total = pd.Series(0.0, index=df_src.index)
    for disease, weight in items.items():
        if disease in df_src.columns:
            total += df_src[disease].fillna(0) * weight
    return total


baci_comorbidity = _weighted_sum(df_ra, ORIG_ITEMS)
ext_comorbidity  = _weighted_sum(df_ra, EXT_ITEMS)
all_comorbidity  = _weighted_sum(df_ra, BACI_WEIGHTS)

age_w_vec = _age_weight_vec(df_ra["baseline_age"])

df_ra = df_ra.copy()
df_ra["age_weight"]            = age_w_vec.values
df_ra["total_comorb_weight"]   = all_comorbidity.values
df_ra["BACI_original"]         = (baci_comorbidity + age_w_vec).values.astype(float)
df_ra["RA_BACI"]               = (baci_comorbidity + ext_comorbidity + age_w_vec).values.astype(float)


def risk_level(score: float) -> str:
    score = float(score)
    if score <= 0:    return "Low risk"
    elif score <= 5:  return "Moderate risk"
    elif score <= 10: return "High risk"
    else:             return "Very high risk"


_risk_vec = np.vectorize(risk_level)
df_ra["BACI_risk_strata"]    = _risk_vec(df_ra["BACI_original"].values)
df_ra["RA_BACI_risk_strata"] = _risk_vec(df_ra["RA_BACI"].values)

df_ra.info()

print(f"\nRA-BACI Summary:")
print(df_ra["RA_BACI"].describe().round(2))
print(f"\nRisk Stratification Distribution:")
print(df_ra["RA_BACI_risk_strata"].value_counts().sort_index())


# =============================================================================
# 7. Unplanned 30-Day Readmission Endpoint
# =============================================================================

print("\n" + "="*60)
print("[Query 3 Revision] 30-Day Readmission -> Unplanned Outcome Filter")

# Step A: Interval Calculation
df_interval = df.sort_values(["inpatient_id", "admission_date"]).copy()
df_interval["next_admission_date"] = df_interval.groupby("inpatient_id")["admission_date"].shift(-1)
df_interval["readmission_interval_days"] = (
    (df_interval["next_admission_date"] - df_interval["discharge_date"]).dt.days
)
df_interval["candidate_30d_readmit"] = df_interval["readmission_interval_days"].between(0, 30)

# Step B: Regularity Check for Biologics/Maintenance Therapy
def is_regular_interval(intervals: pd.Series,
                         reference_days=(28, 56, 84, 21, 42),
                         tolerance=3,
                         min_occurrences=2) -> bool:
    clean = intervals.dropna()
    if len(clean) < min_occurrences:
        return False
    for ref in reference_days:
        if ((clean - ref).abs() <= tolerance).sum() >= min_occurrences:
            return True
    return False

patient_intervals = (
    df_interval[df_interval["readmission_interval_days"].notna()]
    .groupby("inpatient_id")["readmission_interval_days"]
)
regular_patients = {
    pid for pid, grp in patient_intervals
    if is_regular_interval(grp)
}
print(f"  Identified regular therapy group (biologics maintenance): {len(regular_patients)} patients")

# Step C: Final Outcome Filtering
df_interval["is_regular_group"] = df_interval["inpatient_id"].isin(regular_patients)
df_interval["next_discharge_diagnosis"] = (
    df_interval.groupby("inpatient_id")["discharge_diagnosis"].shift(-1)
)

ra_pattern = r"类风湿[性]?关节炎|血清反应[阳阴]性[的]?类风湿"
df_interval["next_is_ra_related"] = (
    df_interval["next_discharge_diagnosis"].fillna("").str.contains(ra_pattern, regex=True)
)
df_interval["unplanned_30d_readmission"] = (
    df_interval["candidate_30d_readmit"] &
    df_interval["next_is_ra_related"] &
    ~df_interval["is_regular_group"]
)

n_candidate = df_interval["candidate_30d_readmit"].sum()
n_planned   = (df_interval["candidate_30d_readmit"] & df_interval["is_regular_group"]).sum()
n_final     = df_interval["unplanned_30d_readmission"].sum()

print(f"\n  [30-Day Readmission Filtering Summary]")
print(f"    Candidate events (all 30-day readmissions): {n_candidate:>5}")
print(f"    Excluded - Planned/regular admissions    : {n_planned:>5}")
print(f"    Excluded - Non-RA primary diagnosis       : {n_candidate - n_planned - n_final:>5}")
print(f"    Final endpoint events (unplanned)          : {n_final:>5}")

readmit_flag = (
    df_interval.groupby("inpatient_id")["unplanned_30d_readmission"]
    .any()
    .reset_index()
    .rename(columns={"unplanned_30d_readmission": "readmission_event"})
)
readmit_flag["readmission_event"] = readmit_flag["readmission_event"].astype(int)

df_ra = df_ra.merge(readmit_flag, on="inpatient_id", how="left")
df_ra["readmission_event"]  = df_ra["readmission_event"].fillna(0).astype(int)
df_ra["is_regular_group"]   = df_ra["inpatient_id"].isin(regular_patients).astype(int)

n_events = df_ra["readmission_event"].sum()
print(f"  Unplanned 30-day readmission outcome: {n_events} patients ({n_events/len(df_ra)*100:.1f}%)")

# Length of Stay (LOS)
df_ra["length_of_stay"] = (df_ra["discharge_date"] - df_ra["ra_first_diag_date"]).dt.days.clip(lower=0)


# =============================================================================
# 8. Machine Learning Risk Models
# =============================================================================

print("\n--- Training Risk Prediction Models ---")
FEATURE_COLS = [c for c in COMORBIDITY_COLS + ["baseline_age", "visit_count"]
                if c in df_ra.columns]

X = df_ra[FEATURE_COLS].fillna(0).values
y = df_ra["readmission_event"].values

# Standardize features
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=0.5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                     learning_rate=0.05, random_state=42),
}

auc_results    = {}
trained_models = {}

for name, model in models.items():
    scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="roc_auc")
    auc_results[name] = scores
    model.fit(X_scaled, y)
    trained_models[name] = model
    print(f"  {name}: AUC = {scores.mean():.3f} +/- {scores.std():.3f}")

best_model = trained_models["Gradient Boosting"]

# SHAP Feature Importance
print("\nSHAP Feature Importance Top 10:")
explainer = shap.TreeExplainer(best_model)
shap_vals = explainer.shap_values(X_scaled)
shap_mean = np.abs(shap_vals).mean(axis=0)
shap_df   = (
    pd.DataFrame({"feature": FEATURE_COLS,
                  "shap_mean": shap_mean,
                  "baci_weight": [BACI_WEIGHTS.get(f, 0) for f in FEATURE_COLS]})
    .sort_values("shap_mean", ascending=False)
    .reset_index(drop=True)
)
for _, r in shap_df.head(10).iterrows():
    print(f"  {r['feature']:<30} {r['shap_mean']:.4f}  BACI weight={int(r['baci_weight'])}")

if y.sum() > 5:
    df_ra["readmission_risk"] = best_model.predict_proba(X_scaled)[:, 1]
else:
    df_ra["readmission_risk"] = 0.0


# =============================================================================
# 9. Visualization Output
# =============================================================================

RISK_COLORS = {
    "Low risk":       "#27AE60",
    "Moderate risk":  "#F39C12",
    "High risk":      "#E74C3C",
    "Very high risk": "#8E44AD",
}
RISK_ORDER = ["Low risk", "Moderate risk", "High risk", "Very high risk"]

os.makedirs("output_figure", exist_ok=True)


def save_show(fig, fname, dpi=500):
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"✅ Saved: {fname}")
    plt.show()
    plt.close(fig)


# -- Figure 1: BACI Weights Bar Chart --
print("\n--- Figure 1: BACI Weights Bar Chart ---")
sorted_items = sorted(BACI_WEIGHTS.items(), key=lambda x: x[1], reverse=True)
names_w  = [x[0] for x in sorted_items]
vals_w   = [x[1] for x in sorted_items]
colors_w = ["#2980B9" if n in ORIG_ITEMS else "#E67E22" for n in names_w]
y_w      = np.arange(len(names_w))

fig1, ax1 = plt.subplots(figsize=(8, 5), dpi=300)
fig1.patch.set_facecolor("white")
ax1.barh(y_w, vals_w, 0.96, color=colors_w, alpha=0.86)
for i, (name, val, col) in enumerate(zip(names_w, vals_w, colors_w)):
    ax1.text(val + 0.08, i, str(val), va="center", fontsize=11, fontweight="bold", color=col)
    prev = df_ra[name].mean() * 100 if name in df_ra.columns else 0
    ax1.text(-0.18, i, f"{prev:.0f}%", va="center", ha="right", fontsize=9, color="#7F8C8D")
ax1.set_yticks(y_w)
ax1.set_yticklabels(names_w, fontsize=10)
ax1.set_xlabel("BACI Weight Score", fontsize=11)
ax1.set_xlim(-1.8, 10.5)
ax1.invert_yaxis()
ax1.axvline(0, color="#CCCCCC", lw=0.8)
ax1.text(6.5, len(names_w) - 4.4,
         "Age Weight:\n50-59 yrs  +1\n60-69 yrs  +2\n70-79 yrs  +3\n>=80 yrs   +4",
         fontsize=8.5, va="bottom",
         bbox=dict(boxstyle="round,pad=0.45", fc="#F0F3F4", ec="#D5D8DC", alpha=0.92))
ax1.set_title("RA-BACI Comorbidity Weight Table\nBlue = Original BACI    Orange = RA Extended    Left = Prevalence",
              fontsize=12, fontweight="bold", loc="left", pad=10)
ax1.grid(axis="x", color="#EBEBEB", linewidth=0.6, zorder=0)

fig1.tight_layout()
save_show(fig1, "output_figure/RA4_baci_fig1_weights.png")


# -- Figure 2: RA-BACI Score Distribution --
print("--- Figure 2: Score Distribution Histogram ---")
score_vals = df_ra["RA_BACI"].values
bins = np.arange(score_vals.min() - 0.5, score_vals.max() + 1.5, 1)
risk_bounds = {"Low risk": (-999, 0), "Moderate risk": (0, 5), "High risk": (5, 10), "Very high risk": (10, 999)}

fig2, ax2 = plt.subplots(figsize=(9, 5), dpi=300)
fig2.patch.set_facecolor("white")
for lv, (lo, hi) in risk_bounds.items():
    ax2.axvspan(lo, hi, alpha=0.15, color=RISK_COLORS[lv], zorder=0)
ax2.hist(score_vals, bins=bins, color="#888888", alpha=0.7, edgecolor="white", linewidth=0.4)
ax2.axvline(np.mean(score_vals), color="#1A1A1A", lw=2.0, ls="--", label=f"Mean = {np.mean(score_vals):.1f}")
ax2.axvline(np.median(score_vals), color="#555555", lw=1.5, ls=":", label=f"Median = {np.median(score_vals):.1f}")
y_max = ax2.get_ylim()[1] if ax2.get_ylim()[1] > 0 else 10
for lv in RISK_ORDER:
    mask = df_ra["RA_BACI_risk_strata"] == lv
    pct  = mask.sum() / len(df_ra) * 100
    mid  = {"Low risk": -1, "Moderate risk": 2.5, "High risk": 7.5, "Very high risk": 15}.get(lv, 0)
    ax2.text(mid, y_max * 0.90, f"{lv}\n{pct:.0f}%", ha="center", fontsize=11, color=RISK_COLORS[lv], fontweight="bold")
ax2.legend(fontsize=10, frameon=True)
ax2.set_xlabel("RA-BACI Score", fontsize=11)
ax2.set_ylabel("Number of Patients", fontsize=11)
ax2.set_title("RA-BACI Score Distribution\nRisk Strata: Low / Moderate / High / Very High",
              fontsize=13, fontweight="bold", loc="left", pad=10)

fig2.tight_layout()
save_show(fig2, "output_figure/RA4_baci_fig2_distribution.png")


# -- Figure 3: Length of Stay by Risk Strata --
print("--- Figure 3: Length of Stay Boxplot ---")
valid_labels = [lv for lv in RISK_ORDER if (df_ra["RA_BACI_risk_strata"] == lv).sum() > 0]


def _to_days_float(arr):
    arr = np.asarray(arr)
    if np.issubdtype(arr.dtype, np.timedelta64):
        arr = arr.astype("timedelta64[D]").astype(float)
    else:
        arr = arr.astype(float)
    return arr[~np.isnan(arr)]


groups_los = [
    _to_days_float(df_ra[df_ra["RA_BACI_risk_strata"] == lv]["length_of_stay"])
    for lv in valid_labels
]

valid_pairs = [(lv, g) for lv, g in zip(valid_labels, groups_los) if len(g) > 0]
valid_labels_clean = [p[0] for p in valid_pairs]
groups_los_clean   = [p[1] for p in valid_pairs]

fig3, ax = plt.subplots(figsize=(8, 5), dpi=300)
fig3.patch.set_facecolor("white")
bp = ax.boxplot(groups_los_clean, patch_artist=True, widths=0.55, showfliers=False, medianprops=dict(color="white", linewidth=2.5))
for patch, lv in zip(bp["boxes"], valid_labels_clean):
    patch.set_facecolor(RISK_COLORS[lv]); patch.set_alpha(0.78)

means_los = [g.mean() for g in groups_los_clean]
ax.plot(range(1, len(means_los) + 1), means_los, "o-", color="#2C2C2A", lw=2, ms=7, zorder=5, label="Mean")
for pos, m in enumerate(means_los, 1):
    ax.text(pos, m + 0.6, f"{m:.1f}d", ha="center", fontsize=10, fontweight="bold")

if len(groups_los_clean) >= 2:
    f_stat, p_val = stats.f_oneway(*groups_los_clean)
    ax.text(0.98, 0.97, f"One-way ANOVA\nF = {f_stat:.1f}, p = {p_val:.4f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color="#555",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#DDDDDD", alpha=0.9))

ax.set_xticks(range(1, len(valid_labels_clean) + 1))
ax.set_xticklabels([f"{lv}\n(n={len(g)})" for lv, g in zip(valid_labels_clean, groups_los_clean)], fontsize=10)
ax.set_ylabel("Length of Stay (days)", fontsize=11)
ax.legend(fontsize=10, frameon=False)
ax.grid(axis="y", color="#EBEBEB", linewidth=0.6)
ax.set_title("Length of Stay by Risk Stratification\nHigher RA-BACI scores correlate with longer LOS",
             fontsize=13, fontweight="bold", loc="left", pad=10)
fig3.tight_layout()
save_show(fig3, "output_figure/RA4_baci_fig3_los_boxplot.png")


# -- Figure 4: ROC Curves --
print("--- Figure 4: ROC Curves ---")
model_colors = {"Logistic Regression": "#2980B9", "Random Forest": "#27AE60", "Gradient Boosting": "#E74C3C"}
fig4, ax4 = plt.subplots(figsize=(7, 4), dpi=400)
fig4.patch.set_facecolor("white")
ax4.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random  AUC = 0.500")
for name, model in trained_models.items():
    tprs, aucs = [], []
    mean_fpr = np.linspace(0, 1, 200)
    for train_idx, test_idx in cv.split(X, y):
        model.fit(X[train_idx], y[train_idx])
        prob = model.predict_proba(X[test_idx])[:, 1]
        fpr, tpr, _ = roc_curve(y[test_idx], prob)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        aucs.append(roc_auc_score(y[test_idx], prob))
    mean_tpr = np.mean(tprs, axis=0)
    std_tpr  = np.std(tprs, axis=0)
    ax4.plot(mean_fpr, mean_tpr, color=model_colors[name], lw=2,
             label=f"{name}  AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    ax4.fill_between(mean_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr, alpha=0.12, color=model_colors[name])
ax4.set_xlabel("1 - Specificity (False Positive Rate)", fontsize=11)
ax4.set_ylabel("Sensitivity (True Positive Rate)", fontsize=11)
ax4.legend(fontsize=10, frameon=True, loc="lower right")
ax4.set_title("30-Day Readmission Prediction ROC Curves\n5-Fold Cross Validation", fontsize=12, fontweight="bold", loc="center", pad=10)
ax4.grid()

for sp in ["top", "bottom", "left", "right"]:
    ax4.spines[sp].set_visible(True)
    ax4.spines[sp].set_edgecolor("#888888")

fig4.tight_layout()
save_show(fig4, "output_figure/RA4_baci_fig4_roc.png")


# -- Figure 5: SHAP Feature Importance --
print("--- Figure 5: SHAP Feature Importance ---")
category_map = {
    "Respiratory":    ["COPD", "Interstitial lung disease", "Bronchiectasis", "Pulmonary infection",
                       "Respiratory failure", "Pulmonary hypertension", "Pulmonary nodule/lesion"],
    "Cardiovascular": ["Coronary heart disease", "Congestive heart failure", "Cerebrovascular disease", "Hypertension",
                       "Arteriosclerosis", "Hyperlipidemia", "Venous thrombosis", "Arrhythmia", "Valvular heart disease"],
    "Metabolic":      ["Diabetes mellitus", "Hyperuricemia", "Thyroid disease",
                       "Hypoalbuminemia/Malnutrition", "Electrolyte disturbance"],
    "Skeletal":       ["Osteoporotic fracture"],
    "Hematologic":    ["Hematologic malignancy", "Iron deficiency anemia", "Other anemia"],
    "Rheumatic":      ["Connective tissue disease"],
    "Others":         ["Renal disease", "Liver disease", "Renal cyst/lesion",
                       "Gastritis/Peptic ulcer", "Gallbladder disease", "Neurological disease", "Solid malignant tumor"],
    "Demographic":    ["baseline_age", "visit_count"],
}
cat_colors = {
    "Respiratory": "#2980B9", "Cardiovascular": "#E74C3C", "Metabolic": "#F39C12",
    "Skeletal": "#8E44AD", "Hematologic": "#C0392B", "Rheumatic": "#D35400", 
    "Others": "#7F8C8D", "Demographic": "#2C3E50",
}

top_shap = shap_df.head(15).copy()
top_shap["category"] = top_shap["feature"].apply(
    lambda n: next((c for c, lst in category_map.items() if n in lst), "Others")
)
top_colors = [cat_colors.get(c, "#7F8C8D") for c in top_shap["category"]]

fig5, ax5 = plt.subplots(figsize=(8, 4), dpi=300)
fig5.patch.set_facecolor("white")
y5 = np.arange(len(top_shap))
ax5.barh(y5, top_shap["shap_mean"], 0.95, color=top_colors, alpha=0.84)
for i, (_, r) in enumerate(top_shap.iterrows()):
    ax5.text(r["shap_mean"] + 0.003, i, f"{r['shap_mean']:.4f}  BACI weight={int(r['baci_weight'])}", va="center", fontsize=9)
ax5.set_yticks(y5)
ax5.set_yticklabels(top_shap["feature"], fontsize=10)
ax5.set_xlabel("Mean |SHAP Value|", fontsize=11)
ax5.invert_yaxis()
ax5.grid(axis="x", color="#EBEBEB", linewidth=0.6)

fig5.tight_layout()
save_show(fig5, "output_figure/RA4_baci_fig5_shap.png")


# -- Figure 6: Readmission Rate by Risk Strata --
print("--- Figure 6: Readmission Rate Bar Chart ---")
readmit_stats = []
for lv in RISK_ORDER:
    sub = df_ra[df_ra["RA_BACI_risk_strata"] == lv]["readmission_event"]
    if len(sub) == 0:
        continue
    n    = len(sub)
    cnt  = sub.sum()
    rate = cnt / n
    ci   = 1.96 * np.sqrt(rate * (1 - rate) / max(n, 1))
    readmit_stats.append({"risk_strata": lv, "patient_count": n, "readmission_rate": rate, "CI": ci})
readmit_df = pd.DataFrame(readmit_stats)

fig6, ax6 = plt.subplots(figsize=(8, 3), dpi=400)
fig6.patch.set_facecolor("white")
x6 = np.arange(len(readmit_df))
ax6.bar(x6, readmit_df["readmission_rate"], 0.55,
        color=[RISK_COLORS[lv] for lv in readmit_df["risk_strata"]], alpha=0.85)
ax6.errorbar(x6, readmit_df["readmission_rate"], yerr=readmit_df["CI"],
             fmt="o", color="#1A1A1A", ms=7, lw=2, capsize=5, zorder=5)
ax6.plot(x6, readmit_df["readmission_rate"], "k--", lw=1.5, alpha=0.5)
for i, row in readmit_df.iterrows():
    ax6.text(i, row["readmission_rate"] + row["CI"] + 0.005,
             f"{row['readmission_rate']*100:.1f}%\n(n={int(row['patient_count'])})",
             ha="center", fontsize=10, fontweight="bold",
             color=RISK_COLORS[row["risk_strata"]])
ax6.set_xticks(x6)
ax6.set_xticklabels(readmit_df["risk_strata"], fontsize=11)
ax6.set_ylabel("Unplanned 30-day readmission rate (%)", fontsize=11)
ax1.set_ylim(0, 18)
ax6.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
ax6.set_title("Risk Stratification vs 30-Day Readmission Rate\nError bars = 95% Confidence Interval",
              fontsize=12, fontweight="bold", loc="center", pad=10)



fig6.tight_layout()
save_show(fig6, "output_figure/RA4_baci_fig6_readmission.png")


# -- Figure 7: Individual Patient Scorecard --
print("--- Figure 7: Patient Scorecard Example ---")
for target_lv in ["Very high risk", "High risk", "Moderate risk"]:
    sub = df_ra[df_ra["RA_BACI_risk_strata"] == target_lv]
    if len(sub) > 0:
        sample = sub.sample(1, random_state=42).iloc[0]
        break

card_rows = [["Scoring Item", "Points"]]
for disease, weight in BACI_WEIGHTS.items():
    if disease in df_ra.columns and sample[disease] == 1:
        card_rows.append([disease, f"+{weight}"])
age_w = int(sample["age_weight"])
if age_w > 0:
    card_rows.append([f"Age {int(sample['baseline_age'])} years (at baseline)", f"+{age_w}"])
card_rows.append(["--------------------", "----"])
card_rows.append(["RA-BACI Total Score", int(sample["RA_BACI"])])
card_rows.append(["Risk Stratum", sample["RA_BACI_risk_strata"]])
los_mean = df_ra[df_ra["RA_BACI_risk_strata"] == sample["RA_BACI_risk_strata"]]["length_of_stay"].mean()
card_rows.append(["Predicted LOS", f"{los_mean:.0f} days"])
card_rows.append(["Predicted Readmission Risk", f"{sample['readmission_risk']*100:.1f}%"])

fig7, ax7 = plt.subplots(figsize=(8, len(card_rows) * 0.25 + 1))
fig7.patch.set_facecolor("white")
ax7.axis("off")
tbl = ax7.table(
    cellText=[[r[0], r[1]] for r in card_rows[1:]],
    colLabels=card_rows[0],
    cellLoc="center", loc="center",
    bbox=[0.05, 0.02, 0.90, 0.90],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
lv_sample = sample["RA_BACI_risk_strata"]
for (r_idx, c_idx), cell in tbl.get_celld().items():
    cell.set_edgecolor("#D5D8DC")
    if r_idx == 0:
        cell.set_facecolor("#2C3E50")
        cell.set_text_props(color="white", fontweight="bold")

ax7.set_title(f"Individual RA-BACI Scorecard Example\nRisk Stratum: {lv_sample} (Score: {int(sample['RA_BACI'])})",
              fontsize=12, fontweight="bold", loc="left", pad=14)
fig7.tight_layout()
save_show(fig7, "output_figure/RA4_baci_fig7_scorecard.png")


# =============================================================================
# Module 11: Comorbid Tumor Specific Analysis
# =============================================================================
print("\n" + "=" * 60)
print("[Module 11] Comorbid Tumor Specific Analysis")

tumor_sub_agg = {}
for sub_name, pats in TUMOR_SUBMAP.items():
    hit_col = df_sorted["discharge_diagnosis"].apply(
        lambda x: int(any(re.search(p, str(x), re.IGNORECASE) for p in pats))
    )
    per_patient = hit_col.groupby(df_sorted["inpatient_id"]).max()
    tumor_sub_agg[sub_name] = per_patient

tumor_sub_series = pd.DataFrame(tumor_sub_agg)
df_ra = df_ra.merge(
    tumor_sub_series.reset_index().rename(columns={"index": "inpatient_id"}),
    on="inpatient_id", how="left"
)
for sub in TUMOR_SUBMAP.keys():
    df_ra[sub] = df_ra[sub].fillna(0).astype(int)

print("\n【11A】 Tumor Subclass Prevalence x RA-BACI Risk Strata")
tumor_11a_rows = []
for sub in TUMOR_SUBMAP.keys():
    if sub not in df_ra.columns:
        continue
    total_r = df_ra[sub].mean() * 100
    row_d   = {"tumor_subclass": sub, "total_prevalence_pct": round(total_r, 2)}
    for lv in RISK_ORDER:
        mask_lv = df_ra["RA_BACI_risk_strata"] == lv
        r_lv = df_ra.loc[mask_lv, sub].mean() * 100 if mask_lv.sum() > 0 else 0.0
        row_d[f"{lv}_pct"] = round(r_lv, 1)
    tumor_11a_rows.append(row_d)

tumor_11a_df = pd.DataFrame(tumor_11a_rows)

any_tumor_sub_mask = df_ra[[s for s in TUMOR_SUBMAP.keys() if s in df_ra.columns]].any(axis=1)
df_ra["comorbid_any_tumor_flag"] = any_tumor_sub_mask.astype(int)
n_any_t = int(any_tumor_sub_mask.sum())

print("\n【11B】 Logit Regression: Risk Factors for Comorbid Tumor")
tumor_logit_rows = []
_lr_tumor_cols = [c for c in ["baseline_age", "visit_count"] if c in df_ra.columns]
if (n_any_t >= 10 and len(_lr_tumor_cols) >= 1):
    try:
        import statsmodels.api as sm
        _y_t = df_ra["comorbid_any_tumor_flag"]
        _X_t = df_ra[_lr_tumor_cols].copy()
        if "gender" in df_ra.columns:
            _X_t["gender_male"] = (df_ra["gender"] == "男").astype(int)
        _X_t = _X_t.fillna(0)
        _X_t_c = sm.add_constant(_X_t)
        _model_t = sm.Logit(_y_t, _X_t_c).fit(disp=0, maxiter=200)
        ci_t = _model_t.conf_int()
        
        for var in _X_t.columns:
            coef = _model_t.params.get(var, np.nan)
            pval = _model_t.pvalues.get(var, np.nan)
            or_v = np.exp(coef)
            ci_l = np.exp(ci_t.loc[var, 0]) if var in ci_t.index else np.nan
            ci_u = np.exp(ci_t.loc[var, 1]) if var in ci_t.index else np.nan
            sig  = "***" if pval<0.001 else ("**" if pval<0.01 else ("*" if pval<0.05 else "ns"))
            tumor_logit_rows.append({
                "variable": var, "OR": round(or_v, 3),
                "95%CI_lower": round(ci_l, 3), "95%CI_upper": round(ci_u, 3),
                "p_value": round(pval, 4), "significance": sig
            })
    except Exception as e:
        print(f"  Logit fitting failed: {e}")

tumor_logit_df = pd.DataFrame(tumor_logit_rows)


# =============================================================================
# Module 12: Anemia Etiology Subgroup Mining
# =============================================================================
print("\n" + "=" * 60)
print("[Module 12] Anemia Etiology Subgroup Mining")

_anemia_col = "Other anemia"

if _anemia_col in df_ra.columns and df_ra[_anemia_col].sum() > 0:
    _anemia_mask  = df_ra[_anemia_col] == 1
    _n_anemia     = int(_anemia_mask.sum())
    _visit_median = df_ra["visit_count"].median() if "visit_count" in df_ra.columns else 3.0

    # Subgroups
    _gi_col = "Gastritis/Peptic ulcer"
    df_ra["anemia_GI_related"] = (
        (df_ra[_anemia_col] == 1) &
        (df_ra[_gi_col] == 1 if _gi_col in df_ra.columns else False)
    ).astype(int)

    _nutr_col = "Hypoalbuminemia/Malnutrition"
    df_ra["anemia_nutrition_related"] = (
        (df_ra[_anemia_col] == 1) &
        (df_ra[_nutr_col] == 1 if _nutr_col in df_ra.columns else False)
    ).astype(int)

    _heme_col = "Hematologic malignancy"
    df_ra["anemia_hematologic_related"] = (
        (df_ra[_anemia_col] == 1) &
        (df_ra[_heme_col] == 1 if _heme_col in df_ra.columns else False)
    ).astype(int)

    _visit_col = "visit_count" if "visit_count" in df_ra.columns else None
    df_ra["anemia_ACD"] = (
        (df_ra[_anemia_col] == 1) &
        (df_ra["anemia_GI_related"] == 0) &
        (df_ra["anemia_nutrition_related"] == 0) &
        (df_ra["anemia_hematologic_related"] == 0) &
        (df_ra[_visit_col] >= _visit_median if _visit_col else False)
    ).astype(int)

    _df_anemia = df_ra[_anemia_mask]

    anemia_etio_map = {
        "GI bleeding/lesion related":     "anemia_GI_related",
        "Malnutrition related":           "anemia_nutrition_related",
        "Hematologic/Bone marrow related":"anemia_hematologic_related",
        "Anemia of chronic disease (ACD)":"anemia_ACD",
    }

    # Conditional Probability + Lift
    anemia_12b_rows = []
    for label_e, col_e in anemia_etio_map.items():
        n_e    = int(_df_anemia[col_e].sum())
        p_e    = n_e / _n_anemia * 100
        base_p = df_ra[col_e].mean() * 100
        lift   = (p_e / base_p) if base_p > 0 else float("nan")
        interp = "Strong association" if lift >= 1.5 else ("Weak association" if lift >= 1.2 else "Background level")
        anemia_12b_rows.append({
            "etiology_subgroup": label_e, "n": n_e,
            "P(Etiology|Anemia)%": round(p_e, 1),
            "baseline_rate%": round(base_p, 1),
            "Lift": round(lift, 3) if not np.isnan(lift) else "-",
            "interpretation": interp
        })

    anemia_12b_df = pd.DataFrame(anemia_12b_rows)

    # Chi-squared Test across BACI score split
    high_baci = df_ra["RA_BACI"] >= df_ra["RA_BACI"].median()
    anemia_12c_rows = []
    for label_e, col_e in anemia_etio_map.items():
        hi = df_ra.loc[high_baci,  col_e].mean() * 100
        lo = df_ra.loc[~high_baci, col_e].mean() * 100
        ct = pd.crosstab(high_baci, df_ra[col_e])
        if ct.shape == (2, 2):
            _, pv, _, _ = stats.chi2_contingency(ct)
            sig = "***" if pv<0.001 else ("**" if pv<0.01 else ("*" if pv<0.05 else "ns"))
        else:
            pv, sig = float("nan"), "-"
        anemia_12c_rows.append({
            "etiology_subgroup": label_e,
            "high_BACI_rate%": round(hi, 1), "low_BACI_rate%": round(lo, 1),
            "p_value": round(pv, 4) if not np.isnan(pv) else "-", "significance": sig
        })

    anemia_12c_df = pd.DataFrame(anemia_12c_rows)
else:
    anemia_12b_df = pd.DataFrame()
    anemia_12c_df = pd.DataFrame()


# =============================================================================
# Figure 8: Tumor Subclass Analysis Visualization
# =============================================================================
print("\n--- Figure 8: Tumor Patient RA-BACI Distribution ---")

fig8, axes8 = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
fig8.patch.set_facecolor("white")
fig8.suptitle("RA-BACI Score Analysis in Patients with Comorbid Tumor", fontsize=13, fontweight="bold", y=1.01)

# Left: Boxplot
ax8l = axes8[0]
tumor_scores     = df_ra.loc[any_tumor_sub_mask, "RA_BACI"].dropna()
non_tumor_scores = df_ra.loc[~any_tumor_sub_mask, "RA_BACI"].dropna()

bp_data   = [non_tumor_scores.values, tumor_scores.values]
bp_labels = [f"No Tumor\n(n={len(non_tumor_scores)})", f"Comorbid Tumor\n(n={len(tumor_scores)})"]
bp = ax8l.boxplot(bp_data, labels=bp_labels, patch_artist=True, widths=0.45, medianprops=dict(color="#1A1A1A", linewidth=2.0))
bp["boxes"][0].set_facecolor("#BDC3C7"); bp["boxes"][0].set_alpha(0.7)
bp["boxes"][1].set_facecolor("#C0392B"); bp["boxes"][1].set_alpha(0.7)

if len(tumor_scores) >= 5 and len(non_tumor_scores) >= 5:
    t_stat, t_pv = stats.ttest_ind(tumor_scores, non_tumor_scores, equal_var=False)
    sig_t = "***" if t_pv < 0.001 else ("**" if t_pv < 0.01 else ("*" if t_pv < 0.05 else "ns"))
    y_max8 = max(tumor_scores.max(), non_tumor_scores.max())
    ax8l.plot([1, 2], [y_max8 + 0.5, y_max8 + 0.5], "k-", lw=1.2)
    ax8l.text(1.5, y_max8 + 0.7, sig_t, ha="center", fontsize=12, fontweight="bold")

ax8l.set_ylabel("RA-BACI Score", fontsize=11)
ax8l.set_title("Tumor Comorbidity Status vs RA-BACI Score\n(Welch t-test)", fontsize=10, fontweight="bold")
ax8l.grid(axis="y", color="#E8E6E0", linewidth=0.5)

# Right: Mean Score by Tumor Subclass
ax8r = axes8[1]
sub_baci_means = []
sub_baci_ns    = []
for sub in TUMOR_SUBMAP.keys():
    if sub not in df_ra.columns:
        sub_baci_means.append(0.0); sub_baci_ns.append(0)
        continue
    sub_mask = df_ra[sub] == 1
    sub_baci_means.append(df_ra.loc[sub_mask, "RA_BACI"].mean() if sub_mask.sum() > 0 else 0.0)
    sub_baci_ns.append(int(sub_mask.sum()))

overall_mean = df_ra["RA_BACI"].mean()
x8r = np.arange(len(TUMOR_SUBMAP))
ax8r.bar(x8r, sub_baci_means, 0.55, color="#C0392B", alpha=0.75, edgecolor="white")
ax8r.axhline(overall_mean, color="#2C3E50", lw=1.5, ls="--", label=f"Cohort Mean = {overall_mean:.1f}")
for i, (m, n) in enumerate(zip(sub_baci_means, sub_baci_ns)):
    if n > 0:
        ax8r.text(i, m + 0.15, f"{m:.1f}\n(n={n})", ha="center", va="bottom", fontsize=8, color="#333333")
ax8r.set_xticks(x8r)
ax8r.set_xticklabels(list(TUMOR_SUBMAP.keys()), rotation=25, ha="right", fontsize=8.5)
ax8r.set_ylabel("Mean RA-BACI Score", fontsize=11)
ax8r.set_title("Mean RA-BACI Score by Tumor Subclass\nCompared with Overall Cohort", fontsize=10, fontweight="bold")
ax8r.legend(fontsize=9, frameon=False)
ax8r.grid(axis="y", color="#E8E6E0", linewidth=0.5)

plt.tight_layout()
save_show(fig8, "output_figure/RA4_baci_fig8_tumor_baci.png")


# =============================================================================
# 10. Excel Export
# =============================================================================

COMORBIDITY_DISPLAY = list(ICD10_MAP.keys())
export_base = ["baseline_age", "gender", "visit_count", "length_of_stay",
               "age_weight", "total_comorb_weight",
               "BACI_original", "RA_BACI", "BACI_risk_strata", "RA_BACI_risk_strata",
               "readmission_risk", "readmission_event", "is_regular_group",
               "comorbid_any_tumor_flag",
               "anemia_GI_related", "anemia_nutrition_related",
               "anemia_hematologic_related", "anemia_ACD"]
export_cols = [c for c in export_base + COMORBIDITY_DISPLAY if c in df_ra.columns]

stratify_df = (
    df_ra.groupby("RA_BACI_risk_strata")
    .agg(patient_count=("inpatient_id", "count"),
         RA_BACI_mean=("RA_BACI", "mean"),
         LOS_mean=("length_of_stay", "mean"),
         readmission_rate=("readmission_event", "mean"))
    .reindex(RISK_ORDER)
    .round(2)
)

auc_df = pd.DataFrame([
    {"model": name, "AUC_mean": s.mean().round(4), "AUC_std": s.std().round(4)}
    for name, s in auc_results.items()
])

with pd.ExcelWriter("YJY_RA4_baci_results_v7.xlsx", engine="openpyxl") as writer:
    df_ra[export_cols].to_excel(writer, sheet_name="RA_Patient_Scores_v5", index=False)
    stratify_df.to_excel(       writer, sheet_name="Risk_Stratification_Stats")
    auc_df.to_excel(            writer, sheet_name="Model_AUC_Comparison", index=False)
    shap_df.to_excel(           writer, sheet_name="SHAP_Feature_Importance", index=False)
    readmit_df.to_excel(        writer, sheet_name="Risk_Strata_Readmit_Rate", index=False)
    if not tumor_11a_df.empty:
        tumor_11a_df.to_excel(writer, sheet_name="11A_Tumor_Subclass_Risk", index=False)
    if not tumor_logit_df.empty:
        tumor_logit_df.to_excel(writer, sheet_name="11B_Tumor_Logit_Regression", index=False)
    if not anemia_12b_df.empty:
        anemia_12b_df.to_excel(writer, sheet_name="12B_Anemia_Conditional_Prob", index=False)
    if not anemia_12c_df.empty:
        anemia_12c_df.to_excel(writer, sheet_name="12C_Anemia_Chi2_Test", index=False)

print("✅ Results exported to YJY_RA4_baci_results_v7.xlsx (9 worksheets)")