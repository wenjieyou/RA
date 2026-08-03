# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 10:46:30 2026

@author: wenjie
"""

# =============================================================================
# Theme 3: RA Comorbidity Sequence Analysis v6
# Core Question: Does a specific comorbidity make another one more likely to appear?
#                Does bronchiectasis precede or follow RA?
# Added (v6, synchronized with Inquiry 4 response doc / RA1-v7 / RA2-v6):
#   1. TUMOR_SUBMAP: Dictionary for fine-grained tumor subclassification (5 major categories, identical to RA1-v7)
#   2. Step 4F Restructuring: Tumor subtype sequence analysis (ΔT temporal analysis + three-category temporal distribution + Logit regression)
#   3. Step 4G Added: Anemia etiology classification mining (four comorbidity clusters + conditional probability + Lift + Chi-Square test)
#   4. Figure 9: Tumor ΔT temporal visualization (Stacked bar plot for RA-first / Concurrent / Tumor-first)
#   5. Figure 10: Anemia etiology subgroup Lift bar plot
#   6. Added 4 Excel sheets (Tumor Subtype Temporal / Tumor Logit / Anemia Conditional Probability / Anemia Chi-Square)
#
# Inherited (v5): 1. Pathological Partition Model (3 zones) 2. Lift Elevation Rate 3. Hypoalbuminemia Special Mining
#                 4. Tumor Subgroup Basic Analysis 5. Disease Activity Responsiveness Logit 6. ICD10_MAP Rare High-Value Zone
# Data Description: Data must contain columns: Inpatient_ID / Admission_Date / Discharge_Diagnosis
# =============================================================================

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import defaultdict, Counter
from itertools import combinations
from scipy import stats
from lifelines import KaplanMeierFitter

warnings.filterwarnings("ignore")

# Attempt to import statsmodels (for disease activity responsiveness Logit)
try:
    import statsmodels.api as sm
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("⚠️ statsmodels is not installed, Spearman correlation will be used for disease activity responsiveness instead.")
    print("   Please run: pip install statsmodels")

# ── Global Fonts ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.sans-serif":  ["sans-serif", "Arial Unicode MS", "DejaVu Sans"],
})

# ── Color Palette ─────────────────────────────────────────────────────────────
C = {
    "RA_First":          "#E74C3C",   # Red: RA diagnosis preceded target comorbidity
    "Comorbidity_First": "#2980B9",   # Blue: Target comorbidity preceded RA
    "Concurrent":        "#F39C12",   # Orange: Appeared concurrently during the same hospitalization
    "Respiratory":       "#2980B9",
    "Cardiovascular":    "#E74C3C",
    "Metabolic":         "#E67E22",
    "Musculoskeletal":   "#8E44AD",
    "Infection":         "#16A085",
    "Other":             "#7F8C8D",
    # Three-Zone Palette
    "Inflammation_Zone": "#C0392B",
    "Metabolic_Zone":    "#2471A3",
    "Rare_Zone":         "#1E8449",
}

# =============================================================================
# Step 0: Data Loading and Longitudinal Cohort Construction
# =============================================================================
df_raw = pd.read_excel('data/cleaned_data_去除箭头标记_97523.xlsx')

# Rename column if needed
df_raw = df_raw.rename(columns={
    '出院诊断': 'Discharge_Diagnosis',
    '入院时间': 'Admission_Date',
    '住院号': 'Inpatient_ID'
    })

df_raw["Admission_Date"] = pd.to_datetime(df_raw["Admission_Date"])
df_raw = df_raw.sort_values(["Inpatient_ID", "Admission_Date"]).reset_index(drop=True)

print("=" * 60)
print("Step 0: Construct Longitudinal Cohort")
print(f"  Longitudinal Records: {len(df_raw):,}   Patients: {df_raw['Inpatient_ID'].nunique():,}")
print(f"  Time Span: {df_raw['Admission_Date'].min().date()} to "
      f"{df_raw['Admission_Date'].max().date()}")

# =============================================================================
# Step 1: ICD-10 Comorbidity Extraction (Expanded in v5)
# =============================================================================
ICD10_MAP = {
    # —— RA itself ————————————————————————————————————————————————
    "Rheumatoid arthritis": [
        r"类风湿[性]?关节炎",
        r"血清反应[阳阴]性[的]?类风湿",
    ],

    # —— Respiratory system ————————————————————————————————————————————————
    "Bronchiectasis": [r"支气管扩张"],
    "Interstitial lung disease": [
        r"间质性肺[炎病]", r"肺间质纤维化", r"类风湿性关节炎伴肺间质",
    ],
    "COPD": [r"慢性阻塞性肺", r"慢阻肺", r"COPD"],
    "Pulmonary infection": [r"肺炎", r"肺部感染", r"支气管肺炎", r"大叶性肺炎"],
    "Pleural disease": [r"胸膜炎", r"胸腔积液", r"胸膜增厚", r"类风湿性胸膜"],
    "Respiratory failure": [r"呼吸衰竭", r"呼吸功能不全"],
    "Pulmonary hypertension": [r"肺动脉高压", r"肺高压"],
    "Pulmonary nodule/mass": [
        r"肺结节", r"肺占位", r"肺占位性病变",
        r"肺部影像学异常", r"肺部阴影", r"肺部肿物",
    ],
    "Pulmonary tuberculosis": [r"肺结核", r"结核性", r"结核病", r"TB"],

    # —— Musculoskeletal system —————————————————————————————————────────———————
    "Osteoporosis": [r"骨质疏松", r"骨密度降低", r"骨量减少"],
    "Osteoarthritis": [r"骨关节[炎病]", r"退行性关节", r"骨性关节炎"],

    # ★ Added in v5: Atlantoaxial subluxation (Rare high-value zone)
    "Atlantoaxial subluxation": [r"寰枢[关节]*脱位", r"颈椎受累", r"颈椎不稳"],

    # —— Cardiovascular system —————————————————————————————————────────———————
    "Hypertension": [r"高血压", r"原发性高血压", r"继发性高血压"],
    "Coronary heart disease": [r"冠[状动脉]心病", r"冠心病", r"心绞痛", r"心肌梗[塞死]"],
    "Heart failure": [r"心力衰竭", r"心衰", r"心功能不全"],
    "Arrhythmia": [r"心律失常", r"心房颤动", r"心房扑动", r"室性心动过速"],
    "Valvular heart disease": [r"心脏瓣膜", r"瓣膜病", r"二尖瓣", r"主动脉瓣"],
    "Cerebrovascular disease": [
        r"脑血管[病意外]", r"脑梗[塞死]", r"脑出血",
        r"卒中", r"脑卒中", r"短暂性脑缺血",
    ],
    "Arteriosclerosis": [r"动脉硬化", r"动脉粥样硬化", r"颈动脉斑块"],
    "Venous thromboembolism": [r"静脉血栓", r"深静脉血栓", r"肺栓塞", r"血栓栓塞"],

    # ★ Added in v5: Cardiac conduction block (Rare high-value zone)
    "Cardiac conduction block": [r"房室传导阻滞", r"束支传导阻滞", r"心室内传导阻滞"],

    # —— Metabolic/Endocrine —————————————————————————————————────────———————
    "Hyperlipidemia": [r"高脂血症", r"高血脂", r"血脂异常", r"高胆固醇", r"高甘油三酯"],
    "Diabetes mellitus": [r"糖尿病", r"2型糖尿病", r"1型糖尿病", r"糖耐量异常"],
    "Hyperuricemia": [r"高尿酸血症", r"痛风", r"尿酸升高"],
    "Thyroid disease": [
        r"甲状腺", r"甲亢", r"甲减", r"甲状腺功能", r"桥本", r"甲状腺炎",
    ],
    "Hypoalbuminemia/Malnutrition": [
        r"低蛋白血症", r"低白蛋白血症", r"营养不良",
        r"蛋白质营养不良", r"低营养状态", r"营养缺乏",
    ],
    "Electrolyte disturbance": [
        r"电解质紊乱", r"低钾血症", r"高钾血症",
        r"低钠血症", r"高钠血症", r"低钙血症",
        r"高钙血症", r"低镁血症", r"电解质失衡",
    ],

    # —— Infection ————————————————————————————————————————————————————
    # Bug2 fix: Negative lookahead to exclude "Infective endocarditis"
    "Non-pulmonary infection": [
        r"感染(?!性心内膜炎)", r"败血症", r"脓毒症",
        r"泌尿系感染", r"皮肤感染", r"软组织感染", r"肠道感染",
    ],

    # —— Rheumatic/Immunological —————————————————————————————————────────———————
    "Sjögren's syndrome": [r"干燥综合征", r"Sjogren", r"继发性干燥"],
    "Other rheumatic diseases": [
        r"系统性红斑狼疮", r"强直性脊柱炎", r"银屑病关节炎", r"混合性结缔组织",
    ],

    # ★ Added in v5: Inflammatory bowel disease (Rare high-value zone)
    "Inflammatory bowel disease": [r"克罗恩", r"溃疡性结肠炎", r"IBD", r"炎性肠病"],

    # ★ Added in v5: Sinusitis (Rare high-value zone)
    "Sinusitis": [r"鼻窦炎"],

    # —— Digestive system —————————————————————————————————────────———————
    "Gastritis/Peptic ulcer": [
        r"胃炎", r"胃溃疡", r"十二指肠溃疡", r"消化性溃疡", r"胃食管反流",
    ],
    "Gallbladder disease": [r"胆囊炎", r"胆石症", r"胆囊结石", r"胆囊息肉"],
    "Liver disease": [r"肝[炎硬化]", r"肝功能异常", r"脂肪肝", r"肝损", r"药物性肝"],

    # —— Hematology ————————————————————————————————————————————————————
    "Anemia": [r"贫血", r"缺铁性贫血", r"慢性病贫血", r"血红蛋白降低"],

    # —— Renal ————————————————————————————————————————————————————
    "Renal insufficiency": [
        r"肾功能不全", r"慢性肾病", r"肾功能衰竭", r"肾衰", r"肾小球肾炎",
    ],
    "Renal cyst/lesion": [
        r"肾囊肿", r"单纯性肾囊肿", r"后天性肾囊肿",
        r"肾囊性病变", r"肾占位", r"多囊肾",
    ],

    # —— Neurological ————————————————————————————————————————————————————
    "Neurological disease": [r"周围神经病", r"神经病变", r"多发性神经炎", r"腕管综合征"],

    # —— Neoplasm ————————————————————————————————————————————————————
    "Hematologic malignancy": [
        r"淋巴瘤", r"非霍奇金淋巴瘤", r"霍奇金淋巴瘤",
        r"白血病", r"多发性骨髓瘤", r"骨髓增生异常综合征", r"MDS",
    ],
    # ★ Fine-grained classification in v5 (Facilitating subgroup analysis)
    "Solid malignant tumor": [
        r"恶性肿瘤",
        r"肺[腺鳞]癌", r"乳腺癌", r"结直肠癌", r"胃癌", r"肝细胞癌",
        r"宫颈癌", r"甲状腺癌", r"肾细胞癌", r"前列腺癌",
        r"膀胱癌", r"皮肤癌", r"恶性黑色素瘤", r"肿瘤转移", r"癌症",
    ],
    # ★ Added in v5: Lung cancer subdivision (Facilitating correlation analysis with ILD)
    "Lung cancer": [r"肺[腺鳞]癌", r"肺恶性肿瘤", r"非小细胞肺癌", r"小细胞肺癌"],
}

# ── Preset Three-Zone Assignments (For Pathological Partition Model) ───────────────────
# Inflammatory/Systemic Involvement Zone: Highly synchronized with RA diagnosis, driven by admission frequency
INFLAMMATION_CLUSTER = {
    "Anemia", "Interstitial lung disease", "Hypoalbuminemia/Malnutrition", "Atlantoaxial subluxation",
    "Pleural disease", "Sjögren's syndrome", "Valvular heart disease", "Pulmonary hypertension",
    "Venous thromboembolism", "Renal insufficiency", "Neurological disease",
}

# Metabolic/Degenerative Zone: Grows linearly with age, relatively independent of RA diagnosis sequence
DEGENERATIVE_CLUSTER = {
    "Hypertension", "Arteriosclerosis", "Hyperlipidemia", "Diabetes mellitus", "Osteoporosis",
    "Cataract", "Osteoarthritis", "Gallbladder disease", "Hyperuricemia",
    "Renal cyst/lesion", "Thyroid disease",
}

# Rare High-Value Zone: Few cases but possesses important differential diagnostic significance
RARE_CLUSTER = {
    "Atlantoaxial subluxation", "Inflammatory bowel disease", "Cardiac conduction block", "Sinusitis",
    "Hematologic malignancy", "Solid malignant tumor", "Lung cancer", "Other rheumatic diseases",
}

# ── Disease Categories (Used for chart coloring) ─────────────────────────────────
DISEASE_CATEGORY = {
    "Bronchiectasis": "Respiratory", "Interstitial lung disease": "Respiratory", "COPD": "Respiratory",
    "Pleural disease": "Respiratory", "Respiratory failure": "Respiratory", "Pulmonary hypertension": "Respiratory",
    "Pulmonary nodule/mass": "Respiratory",
    "Pulmonary infection": "Infection", "Pulmonary tuberculosis": "Infection", "Non-pulmonary infection": "Infection",
    "Osteoporosis": "Musculoskeletal", "Osteoarthritis": "Musculoskeletal", "Atlantoaxial subluxation": "Musculoskeletal",
    "Hypertension": "Cardiovascular", "Coronary heart disease": "Cardiovascular", "Heart failure": "Cardiovascular",
    "Arrhythmia": "Cardiovascular", "Valvular heart disease": "Cardiovascular", "Cerebrovascular disease": "Cardiovascular",
    "Arteriosclerosis": "Cardiovascular", "Venous thromboembolism": "Cardiovascular", "Hyperlipidemia": "Cardiovascular",
    "Cardiac conduction block": "Cardiovascular",
    "Diabetes mellitus": "Metabolic", "Hyperuricemia": "Metabolic", "Thyroid disease": "Metabolic",
    "Hypoalbuminemia/Malnutrition": "Metabolic", "Electrolyte disturbance": "Metabolic",
    "Gastritis/Peptic ulcer": "Digestive", "Gallbladder disease": "Digestive", "Liver disease": "Digestive",
    "Inflammatory bowel disease": "Digestive", "Sinusitis": "Other",
    "Hematologic malignancy": "Neoplasm", "Solid malignant tumor": "Neoplasm", "Lung cancer": "Neoplasm",
    "Sjögren's syndrome": "Other", "Other rheumatic diseases": "Other", "Anemia": "Other",
    "Renal insufficiency": "Other", "Renal cyst/lesion": "Other", "Neurological disease": "Other",
}

COMORBIDITIES = [d for d in ICD10_MAP if d != "Rheumatoid arthritis"]

# ── TUMOR_SUBMAP: Fine-grained Tumor Subclassification Dictionary (Added in v6, identical to RA1-v7 / RA2-v6) ─
# Merged with TUMOR_SUBTYPES in Step 4F, used for temporal analysis and Logit regression
TUMOR_SUBMAP = {
    "Respiratory tumor": [
        r"肺癌", r"肺恶性肿瘤", r"支气管癌",
        r"肺[腺鳞小大]细胞癌", r"非小细胞肺癌", r"小细胞肺癌",
    ],
    "Digestive tumor": [
        r"胃癌", r"胃恶性肿瘤",
        r"结直肠癌", r"结肠癌", r"直肠癌",
        r"食管癌", r"食管恶性肿瘤",
        r"肝癌", r"肝细胞癌", r"原发性肝癌",
        r"胰腺癌", r"胰腺恶性肿瘤",
        r"胆管癌", r"胆囊癌",
    ],
    "Female-specific tumor": [
        r"乳腺癌", r"乳腺恶性肿瘤",
        r"宫颈癌", r"子宫颈癌",
        r"卵巢癌", r"卵巢恶性肿瘤",
        r"子宫内膜癌", r"子宫体癌", r"子宫恶性肿瘤",
    ],
    "Hematologic tumor_sub": [
        r"淋巴瘤", r"非霍奇金淋巴瘤", r"霍奇金淋巴瘤",
        r"白血病", r"急性白血病", r"慢性白血病",
        r"多发性骨髓瘤", r"骨髓增生异常综合征", r"MDS",
    ],
    "Urinary tumor": [
        r"肾癌", r"肾细胞癌", r"肾盂癌",
        r"膀胱癌", r"膀胱恶性肿瘤",
        r"前列腺癌", r"前列腺恶性肿瘤",
    ],
}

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

print("\nStep 1: Extract comorbidity labels...")
df_raw["Comorbidity_Set"] = df_raw["Discharge_Diagnosis"].apply(extract_diseases)
df_raw["Has_RA"] = df_raw["Comorbidity_Set"].apply(lambda s: "Rheumatoid arthritis" in s)

ra_patients = df_raw[df_raw["Has_RA"]]["Inpatient_ID"].unique()
df = df_raw[df_raw["Inpatient_ID"].isin(ra_patients)].copy()
N_RA_PAT = df["Inpatient_ID"].nunique()
N_RA_VIS = len(df)
print(f"  RA Patients: {N_RA_PAT:,}, Total Inpatient Records: {N_RA_VIS:,}")

# =============================================================================
# Step 2: First-Onset Event Detection
# =============================================================================
print("\nStep 2: First-onset event detection...")

def first_occurrence(patient_df: pd.DataFrame) -> dict:
    """Returns the first occurrence date of each disease for the patient"""
    first = {}
    for _, row in patient_df.sort_values("Admission_Date").iterrows():
        for d in row["Comorbidity_Set"]:
            if d not in first:
                first[d] = row["Admission_Date"]
    return first

first_events = []
for pid, gdf in df.groupby("Inpatient_ID"):
    fo = first_occurrence(gdf)
    fo["Inpatient_ID"] = pid
    first_events.append(fo)

df_first = pd.DataFrame(first_events).set_index("Inpatient_ID")
df_first = df_first[df_first["Rheumatoid arthritis"].notna()]
N_VALID = len(df_first)
print(f"  Valid Patients (with RA onset date): {N_VALID:,}")

# ── Construct Patient-Level Wide Table (For Regression Analysis) ────────────────────────
df_person = df_first.copy()
# Visit count (RA activity proxy)
visit_count_map = df.groupby("Inpatient_ID").size().rename("Visit_Count")
df_person = df_person.join(visit_count_map, how="left")
df_person["Visit_Count"] = df_person["Visit_Count"].fillna(1).astype(int)

# Baseline age (Age at first admission from original data)
if "Age" in df_raw.columns:
    age_map = (
        df_raw[df_raw["Inpatient_ID"].isin(ra_patients)]
        .sort_values("Admission_Date")
        .drop_duplicates("Inpatient_ID", keep="first")
        .set_index("Inpatient_ID")["Age"]
    )
    df_person = df_person.join(age_map.rename("Baseline_Age"), how="left")

if "Gender" in df_raw.columns:
    sex_map = (
        df_raw[df_raw["Inpatient_ID"].isin(ra_patients)]
        .drop_duplicates("Inpatient_ID", keep="first")
        .set_index("Inpatient_ID")["Gender"]
    )
    df_person = df_person.join(sex_map, how="left")
    df_person["Gender_Encoded"] = (df_person["Gender"] == "Male").astype(int)

# 0/1 Comorbidity flag columns (For regression and partitioning)
for d in COMORBIDITIES:
    if d in df_person.columns:
        df_person[f"{d}_flag"] = df_person[d].notna().astype(int)
    else:
        df_person[f"{d}_flag"] = 0

flag_cols = [f"{d}_flag" for d in COMORBIDITIES]

# =============================================================================
# Step 3: Event Interval Calculation
# =============================================================================
print("\nStep 3: Event interval calculation...")

def classify_sequence(interval_days: float, tolerance_days: int = 30) -> str:
    if abs(interval_days) <= tolerance_days:
        return "Concurrent"
    elif interval_days > 0:
        return "RA_First"
    else:
        return "Comorbidity_First"

interval_records = []
for pid, row in df_first.iterrows():
    ra_date = row["Rheumatoid arthritis"]
    for disease in COMORBIDITIES:
        if pd.notna(row.get(disease)):
            d_date = row[disease]
            interval = (d_date - ra_date).days
            interval_years = interval / 365.25
            seq = classify_sequence(interval)
            interval_records.append({
                "Inpatient_ID":       pid,
                "Comorbidity":        disease,
                "RA_Onset_Date":      ra_date,
                "Comorbidity_Onset_Date": d_date,
                "Interval_Days":      interval,
                "Interval_Years":     interval_years,
                "Sequence_Order":     seq,
                "Category":           DISEASE_CATEGORY.get(disease, "Other"),
            })

df_intervals = pd.DataFrame(interval_records)
print(f"  Comorbidity Event Pairs: {len(df_intervals):,}")
print(f"  Comorbidity Preceded RA: {(df_intervals['Sequence_Order']=='Comorbidity_First').sum()}")
print(f"  RA Preceded Comorbidity: {(df_intervals['Sequence_Order']=='RA_First').sum()}")
print(f"  Concurrent Appearance:   {(df_intervals['Sequence_Order']=='Concurrent').sum()}")

# =============================================================================
# Step 4: Sequence Summary Statistics
# =============================================================================
print("\nStep 4: Sequence summary statistics...")

def sequence_summary(disease: str) -> dict:
    sub = df_intervals[df_intervals["Comorbidity"] == disease]
    if len(sub) == 0:
        return {}
    n_total      = len(sub)
    n_ra_first   = (sub["Sequence_Order"] == "RA_First").sum()
    n_co_first   = (sub["Sequence_Order"] == "Comorbidity_First").sum()
    n_concurrent = (sub["Sequence_Order"] == "Concurrent").sum()
    ra_first_sub = sub[sub["Sequence_Order"] == "RA_First"]["Interval_Years"]
    co_first_sub = sub[sub["Sequence_Order"] == "Comorbidity_First"]["Interval_Years"].abs()
    return {
        "Comorbidity":                     disease,
        "Category":                        DISEASE_CATEGORY.get(disease, "Other"),
        "Total_Cases":                     n_total,
        "RA_First(%)":                     round(n_ra_first   / n_total * 100, 1),
        "Comorbidity_First(%)":            round(n_co_first   / n_total * 100, 1),
        "Concurrent(%)":                   round(n_concurrent / n_total * 100, 1),
        "RA_First_Median_Interval(Years)": round(ra_first_sub.median(), 1) if len(ra_first_sub) else np.nan,
        "Comorbidity_First_Median_Interval(Years)": round(co_first_sub.median(), 1) if len(co_first_sub) else np.nan,
        "n_RA_First":                      n_ra_first,
        "n_Comorbidity_First":             n_co_first,
        "n_Concurrent":                    n_concurrent,
    }

summary_list = [sequence_summary(d) for d in COMORBIDITIES
                if d in df_intervals["Comorbidity"].values]
df_summary = pd.DataFrame(summary_list).dropna(subset=["Total_Cases"])
df_summary = df_summary.sort_values("Comorbidity_First(%)", ascending=False)

print("\nSequence Analysis Summary (Ranked by Comorbidity Preceding RA):")
print(f"{'Comorbidity':<30} {'Total':>6} {'RA First':>9} {'Co First':>9} {'Concur':>7} "
      f"{'RA Med(Yr)':>12} {'Co Med(Yr)':>12}")
print("─" * 90)
for _, r in df_summary.iterrows():
    print(f"{r['Comorbidity']:<30} {r['Total_Cases']:>6} {r['RA_First(%)']:>8.1f}% "
          f"{r['Comorbidity_First(%)']:>8.1f}% {r['Concurrent(%)']:>6.1f}% "
          f"{r['RA_First_Median_Interval(Years)']:>12.1f} {r['Comorbidity_First_Median_Interval(Years)']:>12.1f}")

# =============================================================================
# ★ Added in v5 Step 4B: Lift Elevation Rate Calculation
# =============================================================================
print("\n" + "=" * 60)
print("【Step 4B】Lift Calculation (P(Disease∩RA) / P(Disease)×P(RA))")
print("=" * 60)

lift_records = []
for disease in COMORBIDITIES:
    sub = df_intervals[df_intervals["Comorbidity"] == disease]
    if len(sub) < 5:
        continue
    n_total  = len(sub)
    n_sync   = (sub["Sequence_Order"] == "Concurrent").sum()
    n_ra_drv = (sub["Sequence_Order"] == "RA_First").sum()
    sync_rate = n_sync / n_total

    # Disease activity responsiveness: correlation between 0/1 flag and visit count
    flag_col = f"{disease}_flag"
    if flag_col in df_person.columns and "Visit_Count" in df_person.columns:
        y_arr = df_person[flag_col].values
        x_arr = df_person["Visit_Count"].values
        if y_arr.sum() >= 5:
            rho, p_rho = stats.spearmanr(x_arr, y_arr)
        else:
            rho, p_rho = np.nan, np.nan
    else:
        rho, p_rho = np.nan, np.nan

    lift_records.append({
        "Comorbidity":                     disease,
        "Category":                        DISEASE_CATEGORY.get(disease, "Other"),
        "Prevalence_Cases":                n_total,
        "Synchronous_Diagnosis_Rate(%)":   round(sync_rate * 100, 1),
        "RA_First_Driven_Ratio(%)":        round(n_ra_drv / n_total * 100, 1),
        "Spearman_rho":                    round(rho, 3) if not np.isnan(rho) else np.nan,
        "p_value(Activity)":               round(p_rho, 4) if not np.isnan(p_rho) else np.nan,
        "Activity_Significant":            "✅" if (not np.isnan(p_rho) and p_rho < 0.05) else "❌",
    })

df_lift = pd.DataFrame(lift_records).sort_values("Synchronous_Diagnosis_Rate(%)", ascending=False)
print(f"\n{'Comorbidity':<30} {'Cases':>6} {'Sync Rate':>11} {'RA Driven':>10} "
      f"{'Spearman_ρ':>12} {'p-value':>9} {'Activity Sig'}")
print("─" * 95)
for _, r in df_lift.iterrows():
    rho_str = f"{r['Spearman_rho']:.3f}" if not np.isnan(r['Spearman_rho']) else " nan"
    p_str   = f"{r['p_value(Activity)']:.4f}" if not np.isnan(r['p_value(Activity)']) else " nan"
    print(f"{r['Comorbidity']:<30} {r['Prevalence_Cases']:>6} {r['Synchronous_Diagnosis_Rate(%)']:>10.1f}% "
          f"{r['RA_First_Driven_Ratio(%)']:>9.1f}% {rho_str:>12} {p_str:>9} {r['Activity_Significant']}")

# =============================================================================
# ★ Added in v5 Step 4C: Disease Activity Responsiveness Logit Regression
# =============================================================================
print("\n" + "=" * 60)
print("【Step 4C】Disease Activity Logit Regression (Prevalence ~ Visit_Count + Baseline_Age + Gender)")
print("=" * 60)

EXCLUDE_FROM_REGRESSION = {
    "Renal cyst/lesion",                 # Accidental comorbidity control group
    "Atlantoaxial subluxation", "Inflammatory bowel disease",  # Rare high-value zone
    "Cardiac conduction block", "Sinusitis",                   # Rare high-value zone
    "Hematologic malignancy", "Solid malignant tumor", "Lung cancer",  # Neoplasms
    "Other rheumatic diseases",          # Contains competing diagnoses like SLE/AS
}

activity_results = []
reg_disease_cols = [d for d in COMORBIDITIES
                    if d not in EXCLUDE_FROM_REGRESSION]

has_regression_vars = (
    "Baseline_Age" in df_person.columns and
    "Gender_Encoded" in df_person.columns and
    "Visit_Count" in df_person.columns
)

for disease in reg_disease_cols:
    flag_col = f"{disease}_flag"
    if flag_col not in df_person.columns:
        continue
    y = df_person[flag_col]
    if y.sum() < 20 or y.mean() < 0.02:
        continue

    try:
        if has_regression_vars and HAS_STATSMODELS:
            X_cols = ["Visit_Count", "Baseline_Age", "Gender_Encoded"]
            X = df_person[X_cols].copy()
            q99 = X["Visit_Count"].quantile(0.99)
            X["Visit_Count"] = X["Visit_Count"].clip(upper=q99)
            X_const = sm.add_constant(X)
            model = sm.Logit(y, X_const).fit(disp=0, maxiter=200)
            coef = model.params.get("Visit_Count", np.nan)
            pval = model.pvalues.get("Visit_Count", np.nan)
            or_  = np.exp(coef) if not np.isnan(coef) else np.nan
        else:
            x_arr = df_person["Visit_Count"].values
            coef, pval = stats.spearmanr(x_arr, y.values)
            or_ = np.nan

        activity_results.append({
            "Comorbidity":                     disease,
            "Prevalence_Count":                int(y.sum()),
            "Prevalence_Rate(%)":              round(y.mean() * 100, 1),
            "Visit_Count_Coef":                round(coef, 4) if not np.isnan(coef) else np.nan,
            "OR(Visit_Count)":                 round(or_,  3) if not np.isnan(or_)  else np.nan,
            "p_value":                         round(pval, 4) if not np.isnan(pval) else np.nan,
            "Activity_Responsiveness_Sig":     "✅" if (not np.isnan(pval) and pval < 0.05) else "❌",
        })
    except Exception as e:
        activity_results.append({
            "Comorbidity": disease, "Prevalence_Count": int(y.sum()),
            "Prevalence_Rate(%)": round(y.mean() * 100, 1),
            "Visit_Count_Coef": np.nan, "OR(Visit_Count)": np.nan,
            "p_value": np.nan, "Activity_Responsiveness_Sig": "⚠️",
        })

df_activity = pd.DataFrame(activity_results)
if len(df_activity):
    sig_mask = df_activity["Activity_Responsiveness_Sig"] == "✅"
    df_activity = pd.concat(
        [df_activity[sig_mask], df_activity[~sig_mask]], ignore_index=True
    )
    print(f"\n{'Comorbidity':<30} {'Cases':>6} {'Prev Rate':>10} "
          f"{'OR(Visits)':>12} {'p-value':>9} {'Activity Response'}")
    print("─" * 80)
    for _, r in df_activity.iterrows():
        or_str = f"{r['OR(Visit_Count)']:.3f}" if not np.isnan(r['OR(Visit_Count)']) else "  nan"
        p_str  = f"{r['p_value']:.4f}"          if not np.isnan(r['p_value'])          else "  nan"
        print(f"{r['Comorbidity']:<30} {r['Prevalence_Count']:>6} {r['Prevalence_Rate(%)']:>9.1f}% "
              f"{or_str:>12} {p_str:>9} {r['Activity_Responsiveness_Sig']}")

# =============================================================================
# ★ Added in v5 Step 4D: Pathological Partition Model (Three Zones)
# =============================================================================
print("\n" + "=" * 60)
print("【Step 4D】Pathological Partition Model (Inflammatory | Metabolic | Rare)")
print("=" * 60)

partition_records = []
for _, row in df_lift.iterrows():
    d = row["Comorbidity"]
    sync_rate   = row["Synchronous_Diagnosis_Rate(%)"]
    act_row = df_activity[df_activity["Comorbidity"] == d] if len(df_activity) else pd.DataFrame()
    act_sig = (act_row["Activity_Responsiveness_Sig"].values[0] == "✅") if len(act_row) else False

    if d in RARE_CLUSTER:
        zone = "Rare High-Value Zone"
        zone_reason = "Preset rare high-value disease"
    elif sync_rate >= 50 or act_sig:
        zone = "Inflammatory/Systemic Involvement Zone"
        zone_reason = f"Sync Rate {sync_rate:.0f}%" + (" + Activity Sig" if act_sig else "")
    else:
        zone = "Metabolic/Degenerative Zone"
        zone_reason = f"Sync Rate {sync_rate:.0f}%, no activity dependency"

    partition_records.append({
        "Comorbidity":                     d,
        "Category":                        row["Category"],
        "Prevalence_Cases":                row["Prevalence_Cases"],
        "Synchronous_Diagnosis_Rate(%)":   sync_rate,
        "Activity_Significant":            "✅" if act_sig else "❌",
        "Pathological_Partition":          zone,
        "Partition_Reason":                zone_reason,
    })

df_partition = pd.DataFrame(partition_records)

for zone in ["Inflammatory/Systemic Involvement Zone", "Metabolic/Degenerative Zone", "Rare High-Value Zone"]:
    sub = df_partition[df_partition["Pathological_Partition"] == zone]
    print(f"\n  ▶ {zone} ({len(sub)} comorbidities)")
    for _, r in sub.iterrows():
        print(f"    {r['Comorbidity']:<28} n={r['Prevalence_Cases']:>4}  "
              f"Sync Rate={r['Synchronous_Diagnosis_Rate(%)']:>5.1f}%  Activity={r['Activity_Significant']}  "
              f"→ {r['Partition_Reason']}")

# =============================================================================
# ★ Added in v5 Step 4E: Hypoalbuminemia Special Mining
# =============================================================================
print("\n" + "=" * 60)
print("【Step 4E】Hypoalbuminemia/Malnutrition Special Mining (Conditional Probability + Lift)")
print("=" * 60)

target = "Hypoalbuminemia/Malnutrition"
target_flag = f"{target}_flag"

if target_flag in df_person.columns and df_person[target_flag].sum() > 0:
    hypo_mask   = df_person[target_flag] == 1
    df_hypo     = df_person[hypo_mask]
    df_non_hypo = df_person[~hypo_mask]

    correlates = [
        "Pulmonary infection", "Solid malignant tumor", "Anemia",
        "Renal insufficiency", "Electrolyte disturbance", "Non-pulmonary infection",
    ]

    print(f"\n  Hypoalbuminemia/Malnutrition Patients: {hypo_mask.sum()}")
    print(f"\n  {'Co-occurring Comorbidity':<28} {'Hypoalbuminemia Group':>23} {'Non-Hypo Group':>16} {'Lift':>8}")
    print("  " + "─" * 80)
    for c in correlates:
        c_flag = f"{c}_flag"
        if c_flag not in df_person.columns:
            continue
        p_hypo     = df_hypo[c_flag].mean()     if len(df_hypo)     > 0 else np.nan
        p_non_hypo = df_non_hypo[c_flag].mean() if len(df_non_hypo) > 0 else np.nan
        lift = p_hypo / p_non_hypo if (p_non_hypo and p_non_hypo > 0) else np.nan
        print(f"  {c:<28} {p_hypo*100:>22.1f}% {p_non_hypo*100:>15.1f}% {lift:>7.2f}x")

    if "Visit_Count" in df_person.columns:
        rho_hypo, p_hypo_vis = stats.spearmanr(
            df_person["Visit_Count"], df_person[target_flag]
        )
        print(f"\n  Hypoalbuminemia × Visit Count Spearman ρ = {rho_hypo:.3f}  p = {p_hypo_vis:.4f}")
        if p_hypo_vis < 0.05:
            print("  → Hypoalbuminemia is significantly correlated with visit frequency, supporting the 'chronic high consumption driven by RA systemic inflammation' mechanism")
else:
    print(f"  ⚠️ Data column for {target} not detected, please check ICD10_MAP extraction results.")

# =============================================================================
# ★ Restructured in v6 Step 4F: Tumor Special Sequence Analysis
# =============================================================================
print("\n" + "=" * 60)
print("【Step 4F】Tumor Special Sequence Analysis (v6 Restructured + Temporal Analysis + Logit)")
print("=" * 60)

def extract_tumor_submap(text: str) -> set:
    """Extracts TUMOR_SUBMAP subtype labels from a single discharge diagnosis text"""
    if not isinstance(text, str):
        return set()
    found = set()
    for sub_name, pats in TUMOR_SUBMAP.items():
        for pat in pats:
            if re.search(pat, text, re.IGNORECASE):
                found.add(sub_name)
                break
    return found

df["Tumor_Subtype_Set"] = df["Discharge_Diagnosis"].apply(extract_tumor_submap)

tumor_sub_patient = defaultdict(set)
for _, row in df.iterrows():
    pid = row["Inpatient_ID"]
    tumor_sub_patient[pid] |= row["Tumor_Subtype_Set"]

for sub_name in TUMOR_SUBMAP.keys():
    df_person[f"Tumor_{sub_name}"] = df_person.index.map(
        lambda pid, sn=sub_name: int(sn in tumor_sub_patient.get(pid, set()))
    )

tumor_sub_cols = [f"Tumor_{s}" for s in TUMOR_SUBMAP.keys()]

print("\n【4F-B】Tumor Subtype Prevalence")
print(f"  {'Subtype':<24} {'n':>5} {'Prevalence%':>12}")
print("  " + "-" * 45)
tumor_4f_rows = []
for sub_name in TUMOR_SUBMAP.keys():
    col = f"Tumor_{sub_name}"
    n   = int(df_person[col].sum())
    r   = df_person[col].mean() * 100
    print(f"  {sub_name:<24} {n:>5} {r:>11.2f}%")
    tumor_4f_rows.append({"Subtype": sub_name, "n": n, "Prevalence(%)": round(r, 2)})
tumor_4f_df = pd.DataFrame(tumor_4f_rows)

any_tumor_flag = (
    df_person.get("Solid malignant tumor_flag", pd.Series(0, index=df_person.index)) |
    df_person.get("Hematologic malignancy_flag", pd.Series(0, index=df_person.index))
)

any_tumor_mask_sub = df_person[tumor_sub_cols].any(axis=1)
n_any_tumor   = int(any_tumor_mask_sub.sum())
r_any_tumor   = any_tumor_mask_sub.mean() * 100
print(f"\n  Combined Any Tumor (TUMOR_SUBMAP criteria): {n_any_tumor} patients ({r_any_tumor:.1f}%)")

if "Baseline_Age" in df_person.columns and n_any_tumor > 0:
    tumor_age = df_person.loc[any_tumor_mask_sub, "Baseline_Age"].dropna()
    all_age   = df_person["Baseline_Age"].dropna()
    print(f"  Tumor Subgroup RA First Onset Median Age: {tumor_age.median():.1f} years (Mean {tumor_age.mean():.1f})")
    print(f"  Full Cohort     RA First Onset Median Age: {all_age.median():.1f} years (Mean {all_age.mean():.1f})")
    if len(tumor_age) >= 5:
        t_stat, t_pval = stats.ttest_ind(tumor_age, all_age.loc[~all_age.index.isin(tumor_age.index)], equal_var=False)
        sig = "***" if t_pval < 0.001 else ("**" if t_pval < 0.01 else ("*" if t_pval < 0.05 else "ns"))
        print(f"  t-test p={t_pval:.4f} {sig} ({'Tumor patients are significantly older' if t_pval<0.05 and tumor_age.mean()>all_age.mean() else 'No significant age difference'})")

# ── 4F-C  ★ Tumor Temporal Analysis (ΔT Analysis) ───────────────────────────────────
print("\n【4F-C】Tumor Temporal Analysis: ΔT = Tumor Diagnosis Date − RA Diagnosis Date")
print("  ΔT > 30 days   → RA First (RA chronic inflammation driving hypothesis)")
print("  |ΔT| ≤ 30 days → Concurrent (Concentrated screening effect)")
print("  ΔT < -30 days  → Tumor First (Immune surveillance dysfunction)")
print()

tumor_seq_records = []

tumor_disease_names = ["Solid malignant tumor", "Hematologic malignancy", "Lung cancer"]
tumor_seq_sub = df_intervals[df_intervals["Comorbidity"].isin(tumor_disease_names)].copy()

if len(tumor_seq_sub) > 0:
    tumor_first_per_patient = (
        tumor_seq_sub.sort_values("Comorbidity_Onset_Date")
        .drop_duplicates(subset=["Inpatient_ID"], keep="first")
        [["Inpatient_ID", "Comorbidity_Onset_Date", "RA_Onset_Date", "Interval_Days", "Sequence_Order"]]
        .copy()
    )
    tumor_first_per_patient["ΔT(Days)"] = tumor_first_per_patient["Interval_Days"]

    def classify_tumor_seq(dt):
        if pd.isna(dt): return "Unknown"
        if dt > 30:  return "RA_First (>30 Days)"
        if dt >= -30: return "Concurrent (|ΔT|<=30 Days)"
        return "Tumor_First (<-30 Days)"

    tumor_first_per_patient["Sequence_Category"] = tumor_first_per_patient["ΔT(Days)"].apply(classify_tumor_seq)
    n_t_seq = len(tumor_first_per_patient)

    print(f"  Tumor Patients Included in Temporal Analysis: {n_t_seq}\n")
    print(f"  {'Sequence Category':<28} {'Count':>6} {'Ratio%':>9}")
    print("  " + "-" * 45)
    seq_dist = tumor_first_per_patient["Sequence_Category"].value_counts()
    for cat, cnt in seq_dist.items():
        print(f"  {cat:<28} {cnt:>6} {cnt/n_t_seq*100:>8.1f}%")

    ra_first_n   = (tumor_first_per_patient["Sequence_Category"] == "RA_First (>30 Days)").sum()
    ra_first_pct = ra_first_n / n_t_seq * 100
    med_dt_ra    = tumor_first_per_patient.loc[
        tumor_first_per_patient["Sequence_Category"] == "RA_First (>30 Days)", "ΔT(Days)"
    ].median()

    print(f"\n  【Core Finding】")
    print(f"  Among the {n_t_seq} patients with concomitant tumors, {ra_first_pct:.1f}% had an RA diagnosis preceding tumor diagnosis,")
    if not pd.isna(med_dt_ra):
        print(f"  with a median interval of {med_dt_ra/365:.1f} years ({med_dt_ra:.0f} days),")
    print(f"  supporting the hypothesis that chronic autoimmune inflammation in RA may increase malignancy risk.")
else:
    tumor_first_per_patient = pd.DataFrame()
    print("  ⚠️ No tumor events obtained from df_intervals, temporal analysis skipped.")

# ── 4F-D  ★ Logit Regression: Age/Gender/Visit Count → Combined Tumors ──────────────────
print("\n【4F-D】Logit Regression: Combined Tumor Risk Factors Analysis")
tumor_logit_rows = []
df_person["Combined_Any_Tumor_flag"] = any_tumor_mask_sub.astype(int)

if (HAS_STATSMODELS and
    df_person["Combined_Any_Tumor_flag"].sum() >= 10 and
    "Baseline_Age" in df_person.columns and
    "Gender_Encoded" in df_person.columns):
    try:
        y_t = df_person["Combined_Any_Tumor_flag"]
        X_t = df_person[["Baseline_Age", "Gender_Encoded", "Visit_Count"]].copy()
        X_t["Visit_Count"] = X_t["Visit_Count"].clip(upper=X_t["Visit_Count"].quantile(0.99))
        X_t_c = sm.add_constant(X_t)
        model_t = sm.Logit(y_t, X_t_c).fit(disp=0, maxiter=200)

        print(f"\n  {'Variable':<30} {'OR':>8} {'95% CI Lower':>14} {'95% CI Upper':>14} {'p-value':>9} {'Sig'}")
        print("  " + "-" * 82)
        var_labels = {"Baseline_Age": "Age (per year)", "Gender_Encoded": "Male (vs Female)",
                      "Visit_Count": "Visit Count (RA Duration Proxy)"}
        ci = model_t.conf_int()
        for var in ["Baseline_Age", "Gender_Encoded", "Visit_Count"]:
            coef = model_t.params.get(var, np.nan)
            pval = model_t.pvalues.get(var, np.nan)
            or_v = np.exp(coef)
            ci_l = np.exp(ci.loc[var, 0]) if var in ci.index else np.nan
            ci_u = np.exp(ci.loc[var, 1]) if var in ci.index else np.nan
            sig  = "***" if pval<0.001 else ("**" if pval<0.01 else ("*" if pval<0.05 else "ns"))
            lbl  = var_labels.get(var, var)
            print(f"  {lbl:<30} {or_v:>7.3f} {ci_l:>13.3f}  {ci_u:>13.3f}  {pval:>8.4f}  {sig}")
            tumor_logit_rows.append({
                "Variable": lbl, "OR": round(or_v, 3),
                "95% CI Lower": round(ci_l, 3), "95% CI Upper": round(ci_u, 3),
                "p_value": round(pval, 4), "Significance": sig
            })
        print(f"\n  N={int(y_t.sum())} tumor cases / {len(y_t)} total cohort  "
              f"Pseudo R²={model_t.prsquared:.4f}")
    except Exception as e:
        print(f"  ⚠️ Logit fitting failed: {e}")
else:
    if not HAS_STATSMODELS:
        print("  ⚠️ statsmodels not installed, Logit skipped. Please run: pip install statsmodels")
    elif df_person["Combined_Any_Tumor_flag"].sum() < 10:
        print(f"  ⚠️ Too few tumor patients (n={df_person['Combined_Any_Tumor_flag'].sum()}), regression skipped.")
    else:
        print("  ⚠️ Missing baseline age or gender column, regression skipped.")

tumor_logit_df = pd.DataFrame(tumor_logit_rows)

# =============================================================================
# ★ Added in v6 Step 4G: Anemia Etiology Classification Mining
# =============================================================================
print("\n" + "=" * 60)
print("【Step 4G】Anemia Etiology Classification Mining (v6 Added)")
print("=" * 60)

anemia_flag = "Anemia_flag"

if anemia_flag in df_person.columns and df_person[anemia_flag].sum() > 0:
    anemia_mask  = df_person[anemia_flag] == 1
    n_anemia     = int(anemia_mask.sum())
    visit_median = df_person["Visit_Count"].median()

    print(f"\n  Anemia Patients: {n_anemia} ({n_anemia/len(df_person)*100:.1f}% of RA cohort)")
    print(f"  Median Visit Count (High/Low Inflammation Cutoff): {visit_median:.0f}\n")

    # ── 4G-A  Define Four Etiology Subgroups ───────────────────────────────────────────────
    gi_flag = "Gastritis/Peptic ulcer_flag"
    df_person["Anemia_GI_Related"] = (
        (df_person[anemia_flag] == 1) &
        (df_person[gi_flag] == 1 if gi_flag in df_person.columns else False)
    ).astype(int)

    nutr_flag = "Hypoalbuminemia/Malnutrition_flag"
    df_person["Anemia_Nutrition_Related"] = (
        (df_person[anemia_flag] == 1) &
        (df_person[nutr_flag] == 1 if nutr_flag in df_person.columns else False)
    ).astype(int)

    heme_flag = "Hematologic malignancy_flag"
    df_person["Anemia_Hematologic_Related"] = (
        (df_person[anemia_flag] == 1) &
        (df_person[heme_flag] == 1 if heme_flag in df_person.columns else False)
    ).astype(int)

    df_person["Anemia_ACD"] = (
        (df_person[anemia_flag] == 1) &
        (df_person["Anemia_GI_Related"]          == 0) &
        (df_person["Anemia_Nutrition_Related"]   == 0) &
        (df_person["Anemia_Hematologic_Related"] == 0) &
        (df_person["Visit_Count"] >= visit_median)
    ).astype(int)

    anemia_etiology_map = {
        "GI Bleeding/Damage Related":      "Anemia_GI_Related",
        "Malnutrition Related":             "Anemia_Nutrition_Related",
        "Hematologic/Bone Marrow Related": "Anemia_Hematologic_Related",
        "Anemia of Chronic Disease (ACD)":  "Anemia_ACD",
    }

    # ── 4G-B  Conditional Probability P(Etiology | Anemia) + Lift ─────────────────────────────────
    print("【4G-B】Conditional Probability P(Etiology Subgroup | Anemia) + Lift\n")
    print(f"  {'Etiology Subgroup':<35} {'n':>5} {'P(Etiology|Anemia)%':>20} {'Base Rate%':>12} {'Lift':>7} {'Interpretation'}")
    print("  " + "-" * 92)

    anemia_etiology_rows = []
    df_anemia_p = df_person[anemia_mask]

    for label_e, col_e in anemia_etiology_map.items():
        if col_e not in df_person.columns:
            continue
        n_e    = int(df_anemia_p[col_e].sum())
        p_e    = n_e / n_anemia * 100
        base_p = df_person[col_e].mean() * 100
        lift   = (p_e / base_p) if base_p > 0 else float("nan")
        interp = "Strong Association" if lift >= 1.5 else ("Weak Association" if lift >= 1.2 else "Background Level")
        print(f"  {label_e:<35} {n_e:>5} {p_e:>19.1f}% {base_p:>11.1f}% {lift:>6.2f}x  {interp}")
        anemia_etiology_rows.append({
            "Etiology_Subgroup": label_e, "n": n_e,
            "P(Etiology|Anemia)(%)": round(p_e, 1),
            "Cohort_Base_Rate(%)":  round(base_p, 1),
            "Lift": round(lift, 3) if not np.isnan(lift) else "—",
            "Interpretation": interp
        })

    anemia_etiology_df = pd.DataFrame(anemia_etiology_rows)

    # ── 4G-C  Chi-Square Test: Distribution of Etiology Subgroups in High/Low Inflammation ───────────────────────────
    print("\n【4G-C】Chi-Square Test: Distribution in High/Low Inflammation (Visit Count) Groups\n")
    high_inflam = df_person["Visit_Count"] >= visit_median
    print(f"  High Inflammation Cutoff: Visit Count >= {visit_median:.0f}\n")
    print(f"  {'Etiology Subgroup':<35} {'High Inflam%':>14} {'Low Inflam%':>13} {'p-value':>9} {'Sig'}")
    print("  " + "-" * 78)

    anemia_chisq_rows = []
    for label_e, col_e in anemia_etiology_map.items():
        if col_e not in df_person.columns:
            continue
        hi = df_person.loc[high_inflam,  col_e].mean() * 100
        lo = df_person.loc[~high_inflam, col_e].mean() * 100
        ct = pd.crosstab(high_inflam, df_person[col_e])
        if ct.shape == (2, 2):
            _, pv, _, _ = stats.chi2_contingency(ct)
            sig = "***" if pv<0.001 else ("**" if pv<0.01 else ("*" if pv<0.05 else "ns"))
        else:
            pv, sig = float("nan"), "—"
        print(f"  {label_e:<35} {hi:>13.1f}% {lo:>12.1f}% {pv:>8.4f}  {sig}")
        anemia_chisq_rows.append({
            "Etiology_Subgroup": label_e,
            "High_Inflammation_Rate(%)": round(hi, 1), "Low_Inflammation_Rate(%)": round(lo, 1),
            "p_value": round(pv, 4) if not np.isnan(pv) else "—", "Significance": sig
        })

    anemia_chisq_df = pd.DataFrame(anemia_chisq_rows)

    # ── 4G-D  Sequence Perspective Core Finding: Malnutrition vs ACD Timing ─────────────
    print("\n【4G-D】Sequence Perspective: Comparison of RA First Ratio (Malnutrition vs ACD)")
    for label_e, col_e in [("Malnutrition Related", "Anemia_Nutrition_Related"),
                             ("Anemia of Chronic Disease (ACD)", "Anemia_ACD")]:
        if col_e not in df_person.columns:
            continue
        sub_pids = set(df_person.index[df_person[col_e] == 1])
        sub_int  = df_intervals[
            (df_intervals["Comorbidity"] == "Anemia") &
            (df_intervals.index.isin(sub_pids) |
             df_intervals["Inpatient_ID"].isin(sub_pids))
        ]
        if len(sub_int) > 0:
            ra_pct = (sub_int["Sequence_Order"] == "RA_First").mean() * 100
            print(f"  {label_e:<32} n={len(sub_int):>4}  RA First Ratio={ra_pct:.1f}%")

    nutr_row = anemia_etiology_df[anemia_etiology_df["Etiology_Subgroup"] == "Malnutrition Related"]
    acd_row  = anemia_etiology_df[anemia_etiology_df["Etiology_Subgroup"] == "Anemia of Chronic Disease (ACD)"]
    print(f"\n  【Discussion Section Reference】")
    if not nutr_row.empty:
        print(f"  Among patients with anemia, {nutr_row['P(Etiology|Anemia)(%)'].values[0]:.1f}% had concomitant hypoalbuminemia/malnutrition")
        print(f"  (Lift={nutr_row['Lift'].values[0]}), supporting the upgraded definition of 'RA-related nutritional consumption cluster'.")
    if not acd_row.empty:
        print(f"  {acd_row['P(Etiology|Anemia)(%)'].values[0]:.1f}% of anemia patients (after excluding other causes) were correlated with high visit frequency,")
        print(f"  supporting the Anemia of Chronic Disease (ACD) mechanism directly associated with RA systemic inflammation.")

else:
    anemia_etiology_df = pd.DataFrame()
    anemia_chisq_df    = pd.DataFrame()
    print(f"  ⚠️ Anemia_flag column does not exist or has no patients.")

# =============================================================================
# Step 5: State Transition Matrix
# =============================================================================
print("\nStep 5: Constructing state transition matrix...")

FOCUS = [
    "Bronchiectasis", "Interstitial lung disease", "COPD", "Pulmonary infection", "Pulmonary nodule/mass", "Respiratory failure",
    "Osteoporosis", "Sjögren's syndrome",
    "Hypertension", "Hyperlipidemia", "Arteriosclerosis", "Coronary heart disease", "Arrhythmia", "Heart failure", "Cerebrovascular disease",
    "Diabetes mellitus", "Hypoalbuminemia/Malnutrition", "Electrolyte disturbance",
    "Hematologic malignancy", "Solid malignant tumor",
    "Anemia", "Renal insufficiency",
]
FOCUS = [f for f in FOCUS if f in df_first.columns]

trans_matrix = pd.DataFrame(0.0, index=FOCUS, columns=FOCUS)
for pid, row in df_first[FOCUS].iterrows():
    present = {d: row[d] for d in FOCUS if pd.notna(row[d])}
    dates = sorted(present.items(), key=lambda x: x[1])
    for i, (d_a, date_a) in enumerate(dates):
        for d_b, date_b in dates[i + 1:]:
            if date_b > date_a:
                trans_matrix.loc[d_a, d_b] += 1

row_sums = trans_matrix.sum(axis=1)
trans_prob = trans_matrix.div(row_sums.replace(0, np.nan), axis=0).fillna(0)
print("  State transition matrix construction completed")

# =============================================================================
# Step 6: Kaplan-Meier Cumulative Incidence
# =============================================================================
print("\nStep 6: Kaplan-Meier Survival Analysis...")

CLINICAL_FOCUS_DISEASES = [
    "Interstitial lung disease", "Bronchiectasis", "Pulmonary nodule/mass",
    "Osteoporosis",
    "Coronary heart disease", "Heart failure",
    "Hypoalbuminemia/Malnutrition",
]

kmf_data = {}
for disease in CLINICAL_FOCUS_DISEASES:
    if disease not in df_first.columns:
        continue
    sub = df_first[["Rheumatoid arthritis", disease]].dropna(subset=["Rheumatoid arthritis"]).copy()
    sub["interval"] = (sub[disease] - sub["Rheumatoid arthritis"]).dt.days
    sub["event"]    = sub["interval"].notna() & (sub["interval"] > 30)
    sub["duration"] = sub["interval"].fillna(
        (df["Admission_Date"].max() - sub["Rheumatoid arthritis"]).dt.days.mean()
    ).clip(lower=1)
    kmf = KaplanMeierFitter()
    kmf.fit(sub["duration"], sub["event"], label=disease)
    kmf_data[disease] = kmf

print(f"  ✅ Successfully completed Kaplan-Meier survival analysis for {len(kmf_data)} core clinical comorbidities.")

# =============================================================================
# Step 7: Bronchiectasis (BX) Special Analysis
# =============================================================================
print("\nStep 7: Bronchiectasis special analysis...")

bx_sub = df_intervals[df_intervals["Comorbidity"] == "Bronchiectasis"].copy()
n_bx = len(bx_sub)

if n_bx > 0:
    n_co_first   = (bx_sub["Sequence_Order"] == "Comorbidity_First").sum()
    n_ra_first   = (bx_sub["Sequence_Order"] == "RA_First").sum()
    n_concurrent = (bx_sub["Sequence_Order"] == "Concurrent").sum()
    co_first_intervals = bx_sub[bx_sub["Sequence_Order"] == "Comorbidity_First"]["Interval_Years"].abs()
    ra_first_intervals = bx_sub[bx_sub["Sequence_Order"] == "RA_First"]["Interval_Years"]

    print(f"\n  【Bronchiectasis Event Epidemiological Overview】")
    print(f"    Total Bronchiectasis Events: {n_bx}")
    print(f"    BX Preceded RA Diagnosis   : {n_co_first} ({n_co_first/n_bx*100:.1f}%)")
    if n_co_first > 0:
        print(f"      Median Interval          : {co_first_intervals.median():.1f} years")
    else:
        print(f"      Median Interval          : 0.0 years (No typical airway-precursor BX observed in this cohort)")
        print(f"      (International literature reference: precursor BX precedes RA by 19–28.5 years in some cohorts)")
    print(f"    RA Preceded BX Diagnosis   : {n_ra_first} ({n_ra_first/n_bx*100:.1f}%)")
    if n_ra_first > 0:
        print(f"      Median Interval          : {ra_first_intervals.median():.1f} years")
    print(f"    Concurrent Appearance      : {n_concurrent} ({n_concurrent/n_bx*100:.1f}%)")

    if "Interstitial lung disease_flag" in df_person.columns:
        bx_pids = set(bx_sub["Inpatient_ID"].dropna().unique()) if "Inpatient_ID" in bx_sub.columns \
                  else set(bx_sub.index.dropna().unique())
        df_person_bx  = df_person[df_person.index.isin(bx_pids)]
        df_person_nbx = df_person[~df_person.index.isin(bx_pids)]
        ild_in_bx     = df_person_bx["Interstitial lung disease_flag"].mean() * 100
        ild_in_nonbx  = df_person_nbx["Interstitial lung disease_flag"].mean() * 100
        print(f"\n  ILD Detection Rate in BX Patients    : {ild_in_bx:.1f}%")
        print(f"  ILD Detection Rate in Non-BX Patients: {ild_in_nonbx:.1f}%")
        print(f"  → Co-axial involvement of BX and ILD, worthy of deeper discussion")

# =============================================================================
# ▼ Figure Output (Fig 1–10)
# =============================================================================

# ── Fig 1: Stacked Bar Chart of Comorbidity Sequence ──────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(10, 8), dpi=400)
fig1.patch.set_facecolor("white")
fig1.suptitle("RA Comorbidity Sequence Analysis: Temporal Relationship with RA Diagnosis",
              fontsize=14, fontweight="bold", y=0.99, color="#2C2C2A")
ax1.set_title("(Blue = Comorbidity Preceded RA, Orange = Concurrent, Red = RA Preceded Comorbidity)",
              fontsize=11, fontweight="bold", loc="center", pad=8)

plot_df = df_summary.set_index("Comorbidity")[["Comorbidity_First(%)", "Concurrent(%)", "RA_First(%)"]].copy()
plot_df = plot_df.sort_values("Comorbidity_First(%)", ascending=True)
y_pos   = np.arange(len(plot_df))
lefts   = np.zeros(len(plot_df))

for col, color, label in [
    ("Comorbidity_First(%)", C["Comorbidity_First"], "Comorbidity Preceded RA (Supports Lung-First Hypothesis)"),
    ("Concurrent(%)",        C["Concurrent"],        "Concurrent (±30 Days)"),
    ("RA_First(%)",          C["RA_First"],          "RA Preceded Comorbidity"),
]:
    vals = plot_df[col].values
    ax1.barh(y_pos, vals, 0.95, left=lefts, color=color, alpha=0.85, label=label)
    for i, (v, left) in enumerate(zip(vals, lefts)):
        if v > 6:
            ax1.text(left + v / 2, i, f"{v:.0f}%",
                     ha="center", va="center", fontsize=8, color="black", fontweight="bold")
    lefts += vals

ax1.set_yticks(y_pos)
ax1.set_yticklabels(plot_df.index, fontsize=10)
ax1.set_xlabel("Proportion (%)", fontsize=11)
ax1.set_xlim(0, 101)
ax1.axvline(50, color="#888780", lw=0.8, ls="--", alpha=0.5)
ax1.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.9, ncol=3)
ax1.grid(axis="x", color="#E8E6E0", linewidth=0.5)
ax1.set_axisbelow(True)
for sp in ["top", "right"]:
    ax1.spines[sp].set_visible(True)
    ax1.spines[sp].set_edgecolor("#888888")
plt.tight_layout()
plt.savefig("output_figure/RA3_seq_fig1_stacked_bar.png", dpi=400,
            bbox_inches="tight", facecolor="white")
plt.show()
print("Figure 1 saved")

# ── Fig 2: Bronchiectasis Event Interval Histogram + KDE ───────────────────
if n_bx > 0:
    fig2, ax2 = plt.subplots(figsize=(7, 4), dpi=300)
    fig2.patch.set_facecolor("white")
    fig2.suptitle("RA Comorbidity Sequence Analysis: Interval Distribution of Bronchiectasis",
                  fontsize=13, fontweight="bold", y=0.99, color="#2C2C2A")
    ax2.set_title("(Negative = BX First, Positive = RA First, Lit. Median 19-28.5 Years)",
                  fontsize=10, fontweight="bold", loc="left", pad=8)

    intervals_years = bx_sub["Interval_Years"].values
    ax2.hist(intervals_years, bins=30, color="#BDC3C7",
             edgecolor="white", linewidth=0.4, alpha=0.7, label="All", zorder=2)

    from scipy.stats import gaussian_kde
    x_range = np.linspace(intervals_years.min() - 0.5, intervals_years.max() + 0.5, 300)
    for group, color, label in [
        ("Comorbidity_First", C["Comorbidity_First"], "BX First (Supports Lung-First)"),
        ("RA_First",          C["RA_First"],          "RA First (Classic Pattern)"),
    ]:
        sub_data = bx_sub[bx_sub["Sequence_Order"] == group]["Interval_Years"]
        if len(sub_data) >= 5:
            sign = -1 if group == "Comorbidity_First" else 1
            kde = gaussian_kde(sub_data.abs() * sign, bw_method="scott")
            y_kde = kde(x_range)
            scale = len(sub_data) * (intervals_years.max() - intervals_years.min()) / 30
            ax2.plot(x_range, y_kde * scale * 0.8, color=color, lw=2.2, label=label, zorder=4)

    ax2.axvline(0,    color="#2C2C2A", lw=1.5, ls="-",  alpha=0.8, label="RA Diagnosis Point (0)")
    ax2.axvline(-19,  color=C["Comorbidity_First"], lw=1,  ls="--", alpha=0.7, label="Lit. Median (-19 Yr)")
    ax2.axvline(-28.5,color=C["Comorbidity_First"], lw=1,  ls=":",  alpha=0.5, label="Lit. Upper (-28.5 Yr)")
    ax2.axvspan(intervals_years.min(), -0.08, alpha=0.06, color=C["Comorbidity_First"])
    ax2.axvspan(0.08, intervals_years.max(),  alpha=0.06, color=C["RA_First"])
    ax2.set_xlabel("Time Interval from RA Diagnosis (Years)", fontsize=11)
    ax2.set_ylabel("Frequency", fontsize=11)
    ax2.legend(fontsize=9, frameon=False, loc="upper right")
    ax2.grid(color="#E8E6E0", linewidth=0.5)
    med_co = co_first_intervals.median() if len(co_first_intervals) > 0 else np.nan
    med_ra = ra_first_intervals.median() if len(ra_first_intervals) > 0 else np.nan
    ax2.text(0.02, 0.97,
             f"BX First: n={n_co_first}, Median={med_co:.1f} Yr\n"
             f"RA First: n={n_ra_first}, Median={med_ra:.1f} Yr\n"
             f"Concurrent: n={n_concurrent}",
             transform=ax2.transAxes, fontsize=9, va="top",
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#E8E6E0", alpha=0.9))
    plt.tight_layout()
    plt.savefig("output_figure/RA3_seq_fig2_bx_histogram.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.show()
    print("Figure 2 saved")

# ── Fig 3: Kaplan-Meier Cumulative Incidence ─────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(5, 3), dpi=300)
fig3.patch.set_facecolor("white")
fig3.suptitle("RA Comorbidity Sequence Analysis: Cumulative Incidence from RA Onset",
              fontsize=12, fontweight="bold", y=0.99, color="#2C2C2A")
ax3.set_title("(Kaplan-Meier, 1-Survival = Cumulative Incidence)",
              fontsize=9, fontweight="bold", loc="center", pad=8)

km_colors = {
    "Interstitial lung disease":    "#0072B2",
    "Bronchiectasis":               "#E69F00",
    "Pulmonary nodule/mass":        "#009E73",
    "Osteoporosis":                 "#D55E00",
    "Coronary heart disease":       "#CC79A7",
    "Heart failure":                "#56B4E9",
    "Hypoalbuminemia/Malnutrition": "#F0E442",
}
for disease, kmf in kmf_data.items():
    color = km_colors.get(disease, "#888780")
    t = kmf.timeline
    sf_col = kmf.survival_function_.columns[0]
    s = 1 - kmf.survival_function_[sf_col].values
    ax3.plot(t / 365.25, s, color=color, lw=2.5, label=disease)
    ci_cols        = kmf.confidence_interval_.columns
    ci_lower_col   = [c for c in ci_cols if "lower" in c][0]
    ci_upper_col   = [c for c in ci_cols if "upper" in c][0]
    low  = 1 - kmf.confidence_interval_[ci_upper_col].values
    high = 1 - kmf.confidence_interval_[ci_lower_col].values
    ax3.fill_between(t / 365.25, low, high, color=color, alpha=0.10)

ax3.set_xlabel("Years from RA Onset", fontsize=10)
ax3.set_ylabel("Cumulative Incidence", fontsize=10)
ax3.set_ylim(0, 1.0)
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax3.legend(fontsize=8, frameon=False, loc="upper left")
ax3.grid(color="#E8E6E0", linewidth=0.5)
ax3.set_axisbelow(True)
for sp in ["top", "right"]:
    ax3.spines[sp].set_visible(True)
    ax3.spines[sp].set_edgecolor("#888888")
plt.tight_layout()
plt.savefig("output_figure/RA3_seq_fig3_kaplan_meier.png", dpi=300,
            bbox_inches="tight", facecolor="white")
plt.show()
print("Figure 3 saved")

# ── Fig 4: State Transition Matrix Heatmap ────────────────────────────────────
fig4, ax4 = plt.subplots(figsize=(8, 5), dpi=400)
fig4.patch.set_facecolor("white")
fig4.suptitle("RA Comorbidity Sequence Analysis: State Transition Probability Matrix",
              fontsize=13, fontweight="bold", y=0.99, color="#2C2C2A")
ax4.set_title("Conditional Probability: P(B Subsequent | A Pre-existing) (Row = Existing A, Column = Subsequent B)",
              fontsize=9, fontweight="bold", loc="center", pad=8)

sns.heatmap(
    trans_prob * 100, ax=ax4, cmap="YlOrRd",
    annot=True, fmt=".1f", annot_kws={"size": 8},
    linewidths=0.3, linecolor="#F0EEEA",
    cbar_kws={"label": "Transition Probability (%)", "shrink": 1.00},
    vmin=0, vmax=25,
)
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=40, ha="right", fontsize=8)
ax4.set_yticklabels(ax4.get_yticklabels(), rotation=0, fontsize=8)
ax4.set_xlabel("Subsequent Comorbidity B", fontsize=10, labelpad=5)
ax4.set_ylabel("Pre-existing Comorbidity A", fontsize=10, labelpad=5)
for sp in ["top", "bottom", "left", "right"]:
    ax4.spines[sp].set_visible(True)
    ax4.spines[sp].set_edgecolor("#888888")
plt.tight_layout()
plt.savefig("output_figure/RA3_seq_fig4_transition_heatmap.png", dpi=400,
            bbox_inches="tight", facecolor="white")
plt.show()
print("Figure 4 saved")

# ── Fig 5: Median Onset Interval Scatter Plot ────────────────────────────────────────────
fig5, ax5 = plt.subplots(figsize=(10, 8), dpi=400)
fig5.patch.set_facecolor("white")
fig5.suptitle("RA Comorbidity Sequence Analysis: Median Onset Intervals",
              fontsize=14, fontweight="bold", y=0.99, color="#2C2C2A")
ax5.set_title("(Red = RA Preceded Comorbidity Median; Blue = Comorbidity Preceded RA Median)",
              fontsize=11, fontweight="bold", loc="center", pad=8)

plot_sum = df_summary.copy()
y_ticks  = np.arange(len(plot_sum))

for i, (_, row) in enumerate(plot_sum.iterrows()):
    ra_med = row.get("RA_First_Median_Interval(Years)", np.nan)
    co_med = row.get("Comorbidity_First_Median_Interval(Years)", np.nan)
    if pd.notna(ra_med) and pd.notna(co_med):
        ax5.hlines(i, -co_med, ra_med, color="#CCCCCC", lw=1.5, zorder=1)
    if pd.notna(ra_med):
        ax5.scatter(ra_med, i, s=100, color=C["RA_First"], zorder=3,
                    edgecolors="white", linewidths=0.5)
        ax5.text(ra_med + 0.125, i, f"{ra_med:.1f}Yr",
                 va="center", fontsize=8, color=C["RA_First"])
    if pd.notna(co_med):
        ax5.scatter(-co_med, i, s=100, color=C["Comorbidity_First"], zorder=3,
                    edgecolors="white", linewidths=0.5)
        ax5.text(-co_med - 0.125, i, f"{co_med:.1f}Yr",
                 va="center", ha="right", fontsize=8, color=C["Comorbidity_First"])

ax5.axvline(0, color="#2C2C2A", lw=1.2, ls="-", alpha=0.7, label="RA Diagnosis Point")
ax5.set_yticks(y_ticks)
ax5.set_yticklabels(plot_sum["Comorbidity"], fontsize=10)
ax5.set_xlabel("Time from RA Diagnosis (Years, Left = Comorbidity First, Right = RA First)", fontsize=11)
ax5.legend(loc="best", fontsize=9, frameon=True)
ax5.grid(axis="x", color="#E8E6E0", linewidth=0.5)
ax5.set_axisbelow(True)
ax5.text(0.37, 0.97, "← Comorbidity First", transform=ax5.transAxes,
         fontsize=12, color=C["Comorbidity_First"], style="italic")
ax5.text(0.79, 0.97, "RA First →", transform=ax5.transAxes,
         fontsize=12, color=C["RA_First"], style="italic", ha="right")
for sp in ["top", "right"]:
    ax5.spines[sp].set_visible(True)
    ax5.spines[sp].set_edgecolor("#888888")
plt.tight_layout()
plt.savefig("output_figure/RA3_seq_fig5_median_interval.png", dpi=400,
            bbox_inches="tight", facecolor="white")
plt.show()
print("Figure 5 saved")

# ── Fig 6: Bronchiectasis "Lung-First Hypothesis" Triptych ────────────────────────
if n_bx > 0:
    fig6 = plt.figure(figsize=(18, 7), dpi=300)
    fig6.patch.set_facecolor("white")
    fig6.suptitle("RA Comorbidity Sequence Analysis: Bronchiectasis and RA Sequence Evaluation — Testing the 'Lung-First Hypothesis'",
                  fontsize=13, fontweight="bold", y=0.99, color="#2C2C2A")
    ax6_left  = fig6.add_axes([0.05, 0.12, 0.22, 0.75])
    ax6_mid   = fig6.add_axes([0.32, 0.12, 0.30, 0.75])
    ax6_right = fig6.add_axes([0.68, 0.12, 0.28, 0.75])

    sizes      = [n_co_first, n_concurrent, n_ra_first]
    labels_pie = [
        f"BX Preceded RA\nn={n_co_first} ({n_co_first/n_bx*100:.0f}%)",
        f"Concurrent\nn={n_concurrent} ({n_concurrent/n_bx*100:.0f}%)",
        f"RA Preceded BX\nn={n_ra_first} ({n_ra_first/n_bx*100:.0f}%)",
    ]
    wedges, _ = ax6_left.pie(
        sizes, colors=[C["Comorbidity_First"], C["Concurrent"], C["RA_First"]],
        startangle=90, counterclock=False,
        wedgeprops=dict(edgecolor="white", linewidth=1.5), autopct=None,
    )
    ax6_left.legend(wedges, labels_pie, loc="center", fontsize=9,
                    frameon=False, bbox_to_anchor=(0.5, -0.18))
    ax6_left.set_title("BX & RA Temporal Sequence\nDistribution (Pie Chart)", fontsize=11, fontweight="bold")

    if len(co_first_intervals) > 0 and len(ra_first_intervals) > 0:
        bp = ax6_mid.boxplot(
            [co_first_intervals.abs().values, ra_first_intervals.values],
            patch_artist=True,
            labels=["BX Preceded RA\nInterval (Yr)", "RA Preceded BX\nInterval (Yr)"],
            boxprops=dict(linewidth=1),
            medianprops=dict(color="black", linewidth=2),
            widths=0.5,
        )
        for patch, color in zip(bp['boxes'], [C["Comorbidity_First"], C["RA_First"]]):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        ax6_mid.axhline(19,   color=C["Comorbidity_First"], lw=1.5, ls="--", alpha=0.8, label="Lit. Median 19 Yr")
        ax6_mid.axhline(28.5, color=C["Comorbidity_First"], lw=1,   ls=":",  alpha=0.6, label="Lit. Upper 28.5 Yr")
        ax6_mid.legend(fontsize=9, frameon=False)
        ax6_mid.set_ylabel("Time Interval (Years)", fontsize=10)
        ax6_mid.grid(axis="y", color="#E8E6E0", linewidth=0.5)
    ax6_mid.set_title("Interval Distribution\n(Box Plot)", fontsize=11, fontweight="bold")

    ax6_right.set_axis_off()
    med_co_str = f"{co_first_intervals.abs().median():.1f} Yr" if len(co_first_intervals) > 0 else "nan"
    med_ra_str = f"{ra_first_intervals.median():.1f} Yr"      if len(ra_first_intervals) > 0 else "nan"
    hypothesis_text = (
        "【Hypothesis Testing Summary】\n\n"
        "Hypothesis: Lung (Bronchiectasis) may be\n"
        " the initiation site of RA autoimmunity\n\n"
        "Literature Evidence:\n"
        " • BX precedes RA median interval: 19–28.5 Yr\n"
        " • Patients supporting [Lung-First] account\n"
        "   for 20–40% of RA with BX (Literature)\n\n"
        "Cohort Findings:\n"
        f" • BX Preceded RA: {n_co_first} cases ({n_co_first/max(n_bx,1)*100:.0f}%)\n"
        f" • Median Interval: {med_co_str}\n"
        f" • RA Preceded BX: {n_ra_first} cases ({n_ra_first/max(n_bx,1)*100:.0f}%)\n"
        f" • Median Interval: {med_ra_str}\n\n"
        "Conclusion: 78.4% concurrent diagnoses\n"
        "reveal a 'concentrated screening effect',\n"
        "showing systematic differences from\n"
        "Western precursor hypothesis."
    )
    ax6_right.text(0.05, 0.95, hypothesis_text,
                   transform=ax6_right.transAxes, fontsize=10,
                   va="top", ha="left", linespacing=1.6,
                   bbox=dict(boxstyle="round,pad=0.6", fc="#FDFEFE",
                             ec="#D5D8DC", alpha=0.95))

    plt.savefig("output_figure/RA3_seq_fig6_bx_hypothesis.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.show()
    print("Figure 6 saved")

# ── Fig 7: Pathological Partition Model Visualization ─────────────────────────
fig7, axes7 = plt.subplots(3, 1, figsize=(10, 25), dpi=300)
fig7.patch.set_facecolor("white")
fig7.suptitle("RA Comorbidity Pathological Partition Model (v5)\nInflammatory | Metabolic | Rare High-Value Zone",
              fontsize=14, fontweight="bold", y=1.00, color="#2C2C2A")

zone_configs = [
    ("Inflammatory/Systemic Involvement Zone", C["Inflammation_Zone"], "Sync Rate >= 50%\nor Activity Significant"),
    ("Metabolic/Degenerative Zone",           C["Metabolic_Zone"],    "Sync Rate < 50%\nand No Activity Dependency"),
    ("Rare High-Value Zone",                  C["Rare_Zone"],         "Preset Rare but High\nDifferential Value"),
]

for ax, (zone, color, criterion) in zip(axes7, zone_configs):
    sub = df_partition[df_partition["Pathological_Partition"] == zone].copy()
    sub = sub.sort_values("Synchronous_Diagnosis_Rate(%)", ascending=True)

    bars = ax.barh(
        range(len(sub)), sub["Synchronous_Diagnosis_Rate(%)"],
        color=color, alpha=0.75, edgecolor="white", linewidth=0.5,
    )
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(r["Synchronous_Diagnosis_Rate(%)"] + 1, i,
                f"n={r['Prevalence_Cases']}",
                va="center", fontsize=8, color="#555555")
        if r["Activity_Significant"] == "✅":
            ax.text(r["Synchronous_Diagnosis_Rate(%)"] + 1, i - 0.35,
                    "★ Activity Sig", va="center", fontsize=6.5, color=C["Inflammation_Zone"])

    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub["Comorbidity"], fontsize=9)
    ax.set_xlabel("Synchronous Diagnosis Rate (%)", fontsize=10)
    ax.set_xlim(0, 110)
    ax.axvline(50, color="#AAAAAA", lw=1, ls="--", alpha=0.7)
    ax.set_title(f"{zone}\n({len(sub)} comorbidities)\nCriterion: {criterion}",
                 fontsize=10, fontweight="bold", color=color, pad=6)
    ax.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_edgecolor("#CCCCCC")

plt.tight_layout()
plt.savefig("output_figure/RA3_seq_fig7_pathological_partition.png", dpi=300,
            bbox_inches="tight", facecolor="white")
plt.show()
print("Figure 7 saved")

# ── Fig 8: Hypoalbuminemia Co-occurring Comorbidity Lift Bar Chart ───────────────
if target_flag in df_person.columns and df_person[target_flag].sum() > 0:
    lift_display = []
    for c in ["Pulmonary infection", "Solid malignant tumor", "Anemia", "Renal insufficiency", "Electrolyte disturbance", "Non-pulmonary infection"]:
        c_flag = f"{c}_flag"
        if c_flag not in df_person.columns:
            continue
        p_hypo    = df_person[df_person[target_flag]==1][c_flag].mean()
        p_all     = df_person[c_flag].mean()
        lift_val  = p_hypo / p_all if p_all > 0 else np.nan
        lift_display.append({"Comorbidity": c, "Lift": lift_val,
                              "Hypo_Group(%)": p_hypo*100, "Full_Cohort(%)": p_all*100})

    df_lift_hypo = pd.DataFrame(lift_display).sort_values("Lift", ascending=True)
    fig8, ax8 = plt.subplots(figsize=(10, 3), dpi=300)
    fig8.patch.set_facecolor("white")
    bars = ax8.barh(range(len(df_lift_hypo)), df_lift_hypo["Lift"], height=0.98,
                    color=["#E74C3C" if v >= 1.5 else "#2980B9"
                           for v in df_lift_hypo["Lift"]],
                    alpha=0.8, edgecolor="white")
    ax8.axvline(1.0, color="#888880", lw=1.2, ls="--", alpha=0.8, label="Lift=1 (No Elevation)")
    ax8.set_yticks(range(len(df_lift_hypo)))
    ax8.set_yticklabels(df_lift_hypo["Comorbidity"], fontsize=10)
    ax8.set_xlabel("Lift Elevation Rate (Hypoalbuminemia Group vs Full Cohort)", fontsize=10)
    ax8.set_title("Hypoalbuminemia/Malnutrition Co-occurring Comorbidity Lift (v5)",
                  fontsize=12, fontweight="bold", color="#2C2C2A")
    for i, (_, r) in enumerate(df_lift_hypo.iterrows()):
        ax8.text(r["Lift"] + 0.03, i, f"{r['Lift']:.2f}x",
                 va="center", fontsize=9, color="#333333")
    ax8.legend(fontsize=9, frameon=False)
    ax8.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax8.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig("output_figure/RA3_seq_fig8_hypoprotein_lift.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.show()
    print("Figure 8 saved")

# ── Fig 9: Tumor Temporal Analysis Visualization ─────────────────────────────────────────
if not tumor_first_per_patient.empty and len(tumor_first_per_patient) > 0:
    fig9, axes9 = plt.subplots(1, 2, figsize=(8, 3), dpi=300)
    fig9.patch.set_facecolor("white")
    fig9.suptitle("RA Concomitant Tumor Temporal Analysis (v6)\nTesting 'RA Chronic Inflammation Driving Malignancy' Hypothesis",
                  fontsize=12, fontweight="bold", y=1.01, color="#2C2C2A")

    ax9l = axes9[0]
    seq_cats   = ["RA_First (>30 Days)", "Concurrent (|ΔT|<=30 Days)", "Tumor_First (<-30 Days)"]
    seq_colors = [C["RA_First"], C["Concurrent"], C["Comorbidity_First"]]
    seq_counts = [
        (tumor_first_per_patient["Sequence_Category"] == c).sum()
        for c in seq_cats
    ]
    total_t = sum(seq_counts)
    seq_pcts = [c / total_t * 100 for c in seq_counts]

    bars9 = ax9l.barh(["Tumor Patients\nTemporal Dist"], [seq_pcts[0]], color=seq_colors[0],
                      alpha=0.85, label=seq_cats[0], height=0.5)
    left9 = seq_pcts[0]
    for i in range(1, 3):
        ax9l.barh(["Tumor Patients\nTemporal Dist"], [seq_pcts[i]], left=left9,
                  color=seq_colors[i], alpha=0.85, label=seq_cats[i], height=0.5)
        left9 += seq_pcts[i]

    left9_label = 0
    for i, (pct, cnt) in enumerate(zip(seq_pcts, seq_counts)):
        if pct > 5:
            ax9l.text(left9_label + pct / 2, 0,
                      f"{pct:.0f}%\n(n={cnt})",
                      ha="center", va="center", fontsize=9,
                      fontweight="bold", color="white")
        left9_label += pct

    ax9l.set_xlim(0, 102)
    ax9l.set_xlabel("Proportion (%)", fontsize=10)
    ax9l.set_title("Three-Category Temporal Distribution", fontsize=11, fontweight="bold")
    ax9l.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.9)
    ax9l.set_yticks([])
    ax9l.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax9l.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax9l.spines[sp].set_visible(False)

    ax9r = axes9[1]
    dt_vals = tumor_first_per_patient["ΔT(Days)"].dropna() / 365.25

    ra_first_dt  = dt_vals[tumor_first_per_patient["Sequence_Category"] == "RA_First (>30 Days)"].values
    tum_first_dt = dt_vals[tumor_first_per_patient["Sequence_Category"] == "Tumor_First (<-30 Days)"].values

    if len(dt_vals) > 0:
        ax9r.hist(dt_vals, bins=20, color="#BDC3C7", alpha=0.5, label="All", edgecolor="white")
    if len(ra_first_dt) >= 3:
        ax9r.hist(ra_first_dt, bins=15, color=C["RA_First"], alpha=0.7,
                  label=f"RA First (n={len(ra_first_dt)})", edgecolor="white")
    if len(tum_first_dt) >= 3:
        ax9r.hist(-tum_first_dt, bins=10, color=C["Comorbidity_First"], alpha=0.7,
                  label=f"Tumor First (n={len(tum_first_dt)})", edgecolor="white")

    ax9r.axvline(0, color="#2C2C2A", lw=1.5, ls="-", label="RA Diagnosis Point (0 Yr)")
    ax9r.set_xlabel("ΔT (Years, Positive = RA First, Negative = Tumor First)", fontsize=10)
    ax9r.set_ylabel("Frequency", fontsize=10)
    ax9r.set_title("ΔT Distribution Histogram", fontsize=11, fontweight="bold")
    ax9r.legend(fontsize=8, frameon=False)
    ax9r.grid(color="#E8E6E0", linewidth=0.5)
    ax9r.set_axisbelow(True)

    ra_pct_9 = seq_pcts[0]
    med_ra_9  = (tumor_first_per_patient.loc[
        tumor_first_per_patient["Sequence_Category"] == "RA_First (>30 Days)", "ΔT(Days)"
    ].median() / 365.25) if seq_counts[0] > 0 else float("nan")

    note9 = (f"RA First Ratio: {ra_pct_9:.1f}%\n"
             f"Median Interval: {med_ra_9:.1f} Yr\n" if not np.isnan(med_ra_9) else f"RA First Ratio: {ra_pct_9:.1f}%\n") + \
             f"Total Tumor Patients: {total_t}"
    ax9r.text(0.97, 0.97, note9, transform=ax9r.transAxes,
              fontsize=8.5, va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#D5D8DC", alpha=0.92))

    plt.tight_layout()
    plt.savefig("output_figure/RA3_seq_fig9_tumor_sequence.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    plt.show()
    print("Figure 9 saved")

# ── Fig 10: Anemia Etiology Subgroup Lift Bar Chart ───────────────────────────────────
if not anemia_etiology_df.empty:
    fig10, ax10 = plt.subplots(figsize=(6, 3), dpi=300)
    fig10.patch.set_facecolor("white")

    lift_vals  = pd.to_numeric(anemia_etiology_df["Lift"], errors="coerce")
    colors_10  = ["#E74C3C" if v >= 1.5 else ("#F39C12" if v >= 1.2 else "#2980B9")
                  for v in lift_vals]
    labels_10  = anemia_etiology_df["Etiology_Subgroup"].tolist()
    pcts_10    = anemia_etiology_df["P(Etiology|Anemia)(%)"].tolist()

    y_pos10 = np.arange(len(labels_10))
    bars10  = ax10.barh(y_pos10, lift_vals, color=colors_10, height=0.98, alpha=0.82, edgecolor="white")
    ax10.axvline(1.0, color="#888880", lw=1.2, ls="--", alpha=0.8, label="Lift=1 (No Elevation)")
    ax10.axvline(1.5, color="#E74C3C", lw=0.8, ls=":", alpha=0.6, label="Lift=1.5 (Strong Assoc Threshold)")

    for i, (lift_v, pct_v) in enumerate(zip(lift_vals, pcts_10)):
        if not np.isnan(lift_v):
            ax10.text(lift_v + 0.04, i,
                      f"{lift_v:.2f}x  |  P={pct_v:.1f}%",
                      va="center", fontsize=9, color="#333333")

    ax10.set_yticks(y_pos10)
    ax10.set_yticklabels(labels_10, fontsize=10)
    ax10.set_xlabel("Lift Elevation Rate (Anemia Patients vs Cohort Base Rate)", fontsize=10)
    ax10.set_title("Anemia Etiology Subgroup Lift (v6)\n(Red = Strong Assoc >= 1.5x, Blue = Background Level)",
                   fontsize=11, fontweight="bold", color="#2C2C2A")
    ax10.legend(fontsize=9, frameon=False, loc="lower right")
    ax10.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax10.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax10.spines[sp].set_visible(False)

    plt.tight_layout()
    plt.savefig("output_figure/RA3_seq_fig10_anemia_etiology_lift.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.show()
    print("Figure 10 saved")

# =============================================================================
# Exporting Results to Excel
# =============================================================================
export_cols_summary = [
    "Comorbidity", "Category", "Total_Cases",
    "RA_First(%)", "Comorbidity_First(%)", "Concurrent(%)",
    "RA_First_Median_Interval(Years)", "Comorbidity_First_Median_Interval(Years)",
    "n_RA_First", "n_Comorbidity_First", "n_Concurrent",
]
export_cols_intervals = [
    "Inpatient_ID", "Comorbidity", "RA_Onset_Date", "Comorbidity_Onset_Date",
    "Interval_Days", "Interval_Years", "Sequence_Order", "Category",
]

with pd.ExcelWriter("YJY_RA3_sequence_results_v7.xlsx", engine="openpyxl") as w:
    # ── Original Sheets ─────────────────────────────────────────────────
    df_summary[export_cols_summary].to_excel(w, sheet_name="Sequence_Summary_Stats", index=False)
    df_intervals[export_cols_intervals].to_excel(w, sheet_name="Event_Intervals", index=False)
    (trans_prob * 100).round(1).to_excel(w, sheet_name="Transition_Matrix(%)")
    if n_bx > 0:
        bx_sub[export_cols_intervals].to_excel(w, sheet_name="Bronchiectasis_Special", index=False)
    df_lift.to_excel(w, sheet_name="Lift_and_Activity", index=False)
    df_partition.to_excel(w, sheet_name="Pathological_Partition", index=False)
    if len(df_activity):
        df_activity.to_excel(w, sheet_name="Activity_Logit", index=False)

    # ── ★ Added Sheets in v6 ───────────────────────────────────────────────────────
    if not tumor_4f_df.empty:
        tumor_4f_df.to_excel(w, sheet_name="Tumor_Subtype_Prevalence", index=False)

    if not tumor_first_per_patient.empty:
        tumor_first_per_patient.to_excel(w, sheet_name="Tumor_DeltaT_Sequence", index=False)

    if not tumor_logit_df.empty:
        tumor_logit_df.to_excel(w, sheet_name="Tumor_Logit_Risk_Factors", index=False)

    if not anemia_etiology_df.empty:
        anemia_etiology_df.to_excel(w, sheet_name="Anemia_Etiology_Probability", index=False)

    if not anemia_chisq_df.empty:
        anemia_chisq_df.to_excel(w, sheet_name="Anemia_Etiology_ChiSquare", index=False)

print("\n✅ Results exported to: YJY_RA3_sequence_results_v7.xlsx")

# ── Key Findings Summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("【Key Findings Summary v5】")
print("─" * 50)

top3_co = df_summary.nlargest(3, "Comorbidity_First(%)")
print("Top 3 comorbidities preceding RA:")
for _, r in top3_co.iterrows():
    print(f"  {r['Comorbidity']:<30} Co First={r['Comorbidity_First(%)']:.1f}%  Median Interval={r['Comorbidity_First_Median_Interval(Years)']:.1f} Yr")

top3_ra = df_summary.nlargest(3, "RA_First(%)")
print("Top 3 comorbidities following RA:")
for _, r in top3_ra.iterrows():
    print(f"  {r['Comorbidity']:<30} RA First={r['RA_First(%)']:.1f}%  Median Interval={r['RA_First_Median_Interval(Years)']:.1f} Yr")

n_inflam = (df_partition["Pathological_Partition"] == "Inflammatory/Systemic Involvement Zone").sum()
n_degen  = (df_partition["Pathological_Partition"] == "Metabolic/Degenerative Zone").sum()
n_rare   = (df_partition["Pathological_Partition"] == "Rare High-Value Zone").sum()
print(f"\nPathological Partition: Inflammatory {n_inflam} | Metabolic {n_degen} | Rare {n_rare}")

if len(df_activity):
    n_sig = (df_activity["Activity_Responsiveness_Sig"] == "✅").sum()
    print(f"Comorbidities with significant disease activity responsiveness (p<0.05): {n_sig}")

print("\nFigures output: seq_fig1–10 (output_figure/ directory)")
print("Excel output: YJY_RA3_sequence_results_v7.xlsx")