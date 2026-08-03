# =============================================================================
# Theme 3: RA Comorbidity Network and Interplay Analysis v6
# Methods:
#   1. Apriori Association Rule Mining —— Discover comorbidities that "bundle together"
#   2. Co-occurrence Matrix & Conditional Probability —— Quantify "Given A, likelihood of B"
#   3. Comorbidity Network Graph —— Visualize link strength (nodes colored by pathological zones)
#   4. Bronchiectasis special validation
#   5. ★ Added in v5: Lift ranking plot (fig6)
#   6. ★ Added in v5: Conditional probability plot for hypoproteinemia (fig7)
#   7. ★ Added in v5: Node annotations based on 3-zone pathological model
#   8. ★ Added in v6: TUMOR_SUBMAP fine-grained tumor subclassification dictionary + tumor conditional probability plot (fig8)
#   9. ★ Added in v6: Anemia etiology subgroup Lift plot (fig9)
#  10. ★ Added in v6: Nutrient depletion/Tumor color buckets + DISEASE_CATEGORY synchronized update
#
# v6 Changelog Basis:
#   - Reply document for Query 4 (fine-grained tumor dictionary, anemia etiology classification)
#   - Kept fully consistent with RA1-v7 / RA2-v6 / RA3 sequence analysis-v6
# =============================================================================

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import networkx as nx
import seaborn as sns
from itertools import combinations
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

warnings.filterwarnings("ignore")

# ── Fonts & Style ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         300,
})

# ── Color Palette ──────────────────────────────────────────────────────────────
COLORS = {
    "Respiratory":           "#2980B9",
    "Skeletal":              "#8E44AD",
    "Cardiovascular":        "#E74C3C",
    "Metabolic":             "#E67E22",
    "Infection":             "#16A085",
    "Rheumatologic":         "#D35400",
    "Gastrointestinal":      "#27AE60",
    "Other":                 "#7F8C8D",
    "Malignancy":            "#2C3E50",
    # ★ Added in v6: Aligned with RA1-v7 / RA2-v6 DISEASE_CATEGORY
    "Nutrient Depletion":    "#F39C12",  # Merged category for Anemia + Hypoproteinemia
    # ★ Added in v5: 3-Zone Color Palette
    "Inflammatory Zone":     "#C0392B",
    "Degenerative Zone":     "#2471A3",
    "Rare Zone":             "#1E8449",
}

# =============================================================================
# 0. Data Loading
# =============================================================================
df_person_ra = pd.read_excel("output_excel/df_person_cumulation_ra.xlsx")
print(f"Loaded records: {len(df_person_ra)} patients")

# ★ Added in v6: Load anemia etiology subgroups wide table from RA1-v7 / RA2-v6 and merge
_anemia_etiology_cols = ["贫血_消化道相关", "贫血_营养相关", "贫血_血液病相关", "贫血_ACD"]
_anemia_etiology_loaded = False

for _ae_path in [
    "output_excel/YJY_RA2_demographic_analysis_v7.xlsx",
    "output_excel/YJY_RA1_summary_results_v7.xlsx",
]:
    try:
        _ae_df = pd.read_excel(_ae_path, sheet_name=None)
        for _sheet_name in ["16E_贫血亚组宽表_供RA3", "17C_贫血亚组宽表"]:
            if _sheet_name in _ae_df:
                _ae_wide = _ae_df[_sheet_name]
                if "住院号" in _ae_wide.columns:
                    _key = "住院号" if "住院号" in df_person_ra.columns else df_person_ra.columns[0]
                    _avail = [c for c in _anemia_etiology_cols if c in _ae_wide.columns]
                    if _avail:
                        df_person_ra = df_person_ra.merge(
                            _ae_wide[["住院号"] + _avail], left_on=_key,
                            right_on="住院号", how="left"
                        )
                        for c in _avail:
                            df_person_ra[c] = df_person_ra[c].fillna(0).astype(int)
                        _anemia_etiology_loaded = True
                        print(f"  ✅ Anemia etiology columns merged from {_ae_path}[{_sheet_name}]")
                        break
        if _anemia_etiology_loaded:
            break
    except Exception:
        pass

if not _anemia_etiology_loaded:
    print("  ℹ️  Anemia etiology wide table not found. Fig9 will be calculated via real-time cluster logic.")


# 1. ICD-10 Comorbidity Extraction (v5 Expanded Version)
# =============================================================================
ICD10_MAP = {
    # —— RA Primary Disease ————————————————————————————————————————————————
    "Rheumatoid arthritis": [
        r"类风湿[性]?关节炎",
        r"血清反应[阳阴]性[的]?类风湿",
    ],

    # —— Respiratory System ————————————————————————————————————————————————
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
    # ★ v5 New: Lung cancer (Subdivided from Solid Malignant Tumor for ILD association analysis)
    "Lung cancer": [r"肺[腺鳞]癌", r"肺恶性肿瘤", r"非小细胞肺癌", r"小细胞肺癌"],

    # —— Musculoskeletal System ——————————————————————————————————————————
    "Osteoporosis": [r"骨质疏松", r"骨密度降低", r"骨量减少"],
    "Osteoarthritis": [r"骨关节[炎病]", r"退行性关节", r"骨性关节炎"],
    # ★ v5 New: Atlantoaxial subluxation (Rare high-value zone)
    "Atlantoaxial subluxation": [r"寰枢[关节]*脱位", r"颈椎受累", r"颈椎不稳"],

    # —— Cardiovascular System ————————————————————————————————————————————
    "Hypertension": [r"高血压", r"原发性高血压", r"继发性高血压"],
    "Coronary heart disease": [r"冠[状动脉]心病", r"冠心病", r"心绞痛", r"心肌梗[塞死]"],
    "Heart failure": [r"心力衰竭", r"心衰", r"心功能不全"],
    "Arrhythmia": [r"心律失常", r"心房颤动", r"心房扑动", r"室性心动过速"],
    "Valvular heart disease": [r"心脏瓣膜", r"瓣膜病", r"二尖瓣", r"主动脉瓣"],
    "Cerebrovascular disease": [
        r"脑血管[病意外]", r"脑梗[塞死]", r"脑出血",
        r"卒中", r"脑卒中", r"短暂性脑缺血",
    ],
    "Atherosclerosis": [r"动脉硬化", r"动脉粥样硬化", r"颈动脉斑块"],
    "Venous thromboembolism": [r"静脉血栓", r"深静脉血栓", r"肺栓塞", r"血栓栓塞"],
    # ★ v5 New: Heart block (Rare high-value zone)
    "Cardiac conduction block": [r"房室传导阻滞", r"束支传导阻滞", r"心室内传导阻滞"],

    # —— Metabolic / Endocrine —————————————————————————————————───────────
    "Hyperlipidemia": [r"高脂血症", r"高血脂", r"血脂异常", r"高胆固醇", r"高甘油三酯"],
    "Diabetes mellitus": [r"糖尿病", r"2型糖尿病", r"1型糖尿病", r"糖耐量异常"],
    "Hyperuricemia": [r"高尿酸血症", r"痛风", r"尿酸升高"],
    "Thyroid disease": [
        r"甲状腺", r"甲亢", r"甲减", r"甲状腺功能", r"桥本", r"甲状腺炎",
    ],
    "Hypoproteinemia/Malnutrition": [
        r"低蛋白血症", r"低白蛋白血症", r"营养不良",
        r"蛋白质营养不良", r"低营养状态", r"营养缺乏",
    ],
    "Electrolyte disturbance": [
        r"电解质紊乱", r"低钾血症", r"高钾血症",
        r"低钠血症", r"高钠血症", r"低钙血症",
        r"高钙血症", r"低镁血症", r"电解质失衡",
    ],

    # —— Infection ——————————————————————————————————————————————————————
    # Bug2 fix: Negative lookahead to exclude "Infective endocarditis"
    "Non-pulmonary infection": [
        r"感染(?!性心内膜炎)", r"败血症", r"脓毒症",
        r"泌尿系感染", r"皮肤感染", r"软组织感染", r"肠道感染",
    ],

    # —— Rheumatic / Autoimmune —————————————————————————————————────────
    "Sjögren's syndrome": [r"干燥综合征", r"Sjogren", r"继发性干燥"],
    "Other rheumatic diseases": [
        r"系统性红斑狼疮", r"强直性脊柱炎", r"银屑病关节炎", r"混合性结缔组织",
    ],
    # ★ v5 New: Inflammatory bowel disease (Rare high-value zone)
    "Inflammatory bowel disease": [r"克罗恩", r"溃疡性结肠炎", r"IBD", r"炎性肠病"],
    # ★ v5 New: Sinusitis (Rare high-value zone)
    "Sinusitis": [r"鼻窦炎"],

    # —— Gastrointestinal System ——————————————————————————————————————————
    "Gastritis/Peptic ulcer": [
        r"胃炎", r"胃溃疡", r"十二指肠溃疡", r"消化性溃疡", r"胃食管反流",
    ],
    "Gallbladder disease": [r"胆囊炎", r"胆石症", r"胆囊结石", r"胆囊息肉"],
    "Liver disease": [r"肝[炎硬化]", r"肝功能异常", r"脂肪肝", r"肝损", r"药物性肝"],

    # —— Hematology ————————————————————————————————————————————————————
    "Anemia": [r"贫血", r"缺铁性贫血", r"慢性病贫血", r"血红蛋白降低"],

    # —— Renal ————————————————————————————————————————————————————————
    "Renal insufficiency": [
        r"肾功能不全", r"慢性肾病", r"肾功能衰竭", r"肾衰", r"肾小球肾炎",
    ],
    "Renal cyst/Lesion": [
        r"肾囊肿", r"单纯性肾囊肿", r"后天性肾囊肿",
        r"肾囊性病变", r"肾占位", r"多囊肾",
    ],

    # —— Neurology —————————————————————————————————————————————————────
    "Neurological disease": [r"周围神经病", r"神经病变", r"多发性神经炎", r"腕管综合征"],

    # —— Neoplasm ——————————————————————————————————————————————————————
    "Hematologic malignancy": [
        r"淋巴瘤", r"非霍奇金淋巴瘤", r"霍奇金淋巴瘤",
        r"白血病", r"多发性骨髓瘤", r"骨髓增生异常综合征", r"MDS",
    ],
    "Solid malignant tumor": [
        r"恶性肿瘤",
        r"乳腺癌", r"结直肠癌", r"胃癌", r"肝细胞癌",
        r"宫颈癌", r"甲状腺癌", r"肾细胞癌", r"前列腺癌",
        r"膀胱癌", r"皮肤癌", r"恶性黑色素瘤", r"肿瘤转移", r"癌症",
    ],
}

# =============================================================================
# DISEASE_CATEGORY (v5 Synchronized Expansion)
# =============================================================================
DISEASE_CATEGORY = {
    # Respiratory System
    "Bronchiectasis": "Respiratory", "Interstitial lung disease": "Respiratory", "COPD": "Respiratory",
    "Pleural disease": "Respiratory", "Respiratory failure": "Respiratory", "Pulmonary hypertension": "Respiratory",
    "Pulmonary nodule/mass": "Respiratory",
    "Pulmonary tuberculosis": "Infection", "Lung cancer": "Neoplasm",
    # Infection
    "Pulmonary infection": "Infection", "Non-pulmonary infection": "Infection",
    # Musculoskeletal System
    "Osteoporosis": "Musculoskeletal", "Osteoarthritis": "Musculoskeletal", "Atlantoaxial subluxation": "Musculoskeletal",
    # Cardiovascular System
    "Hypertension": "Cardiovascular", "Coronary heart disease": "Cardiovascular", "Heart failure": "Cardiovascular",
    "Arrhythmia": "Cardiovascular", "Valvular heart disease": "Cardiovascular", "Cerebrovascular disease": "Cardiovascular",
    "Atherosclerosis": "Cardiovascular", "Venous thromboembolism": "Cardiovascular", "Hyperlipidemia": "Cardiovascular",
    "Cardiac conduction block": "Cardiovascular",
    # Metabolic / Endocrine
    "Diabetes mellitus": "Metabolic", "Hyperuricemia": "Metabolic", "Thyroid disease": "Metabolic",
    "Electrolyte disturbance": "Metabolic",
    # ★ v6 Update: Anemia + Hypoproteinemia categorized under "Nutritional/Wasting"
    "Anemia": "Nutritional/Wasting",
    "Hypoproteinemia/Malnutrition": "Nutritional/Wasting",
    # Gastrointestinal System
    "Gastritis/Peptic ulcer": "Gastrointestinal", "Gallbladder disease": "Gastrointestinal", "Liver disease": "Gastrointestinal",
    "Inflammatory bowel disease": "Gastrointestinal", "Sinusitis": "Other",
    # ★ v6 Update: Neoplasm category added TUMOR_SUBMAP 5 subcategories
    "Hematologic malignancy": "Neoplasm", "Solid malignant tumor": "Neoplasm",
    "Respiratory malignancy": "Neoplasm", "Gastrointestinal malignancy": "Neoplasm",
    "Female-specific malignancy": "Neoplasm", "Hematologic malignancy_sub": "Neoplasm", "Urologic malignancy": "Neoplasm",
    # Other
    "Sjögren's syndrome": "Rheumatic", "Other rheumatic diseases": "Rheumatic",
    "Renal insufficiency": "Other", "Renal cyst/Lesion": "Other", "Neurological disease": "Other",
}

# =============================================================================
# ★ v5 New: Pathological 3-Zone Preset Definitions
# =============================================================================
# Inflammatory / Systemic Involvement Zone: Highly synchronized with RA diagnosis, driven by admission frequency (disease activity)
INFLAMMATION_CLUSTER = {
    "Anemia", "Interstitial lung disease", "Hypoproteinemia/Malnutrition", "Atlantoaxial subluxation",
    "Pleural disease", "Sjögren's syndrome", "Valvular heart disease", "Pulmonary hypertension",
    "Venous thromboembolism", "Renal insufficiency", "Neurological disease", "Electrolyte disturbance",
}
# Metabolic / Degenerative Zone: Increases linearly with age, relatively independent of RA diagnosis sequence
DEGENERATIVE_CLUSTER = {
    "Hypertension", "Atherosclerosis", "Hyperlipidemia", "Diabetes mellitus", "Osteoporosis",
    "Osteoarthritis", "Gallbladder disease", "Hyperuricemia", "Renal cyst/Lesion", "Thyroid disease",
    "Gastritis/Peptic ulcer", "Liver disease",
}
# Rare High-Value Zone: Low sample size but high differential diagnostic value
RARE_CLUSTER = {
    "Atlantoaxial subluxation", "Inflammatory bowel disease", "Cardiac conduction block", "Sinusitis",
    "Hematologic malignancy", "Solid malignant tumor", "Lung cancer", "Other rheumatic diseases",
}

# 3-Zone Node Shapes (for Network Graph)
ZONE_SHAPE = {
    "Inflammatory Zone": "o",   # Circle
    "Metabolic Zone":    "s",   # Square
    "Rare Zone":         "^",   # Triangle
}

def get_zone(disease: str) -> str:
    if disease in RARE_CLUSTER:
        return "Rare Zone"
    if disease in INFLAMMATION_CLUSTER:
        return "Inflammatory Zone"
    return "Metabolic Zone"

df_person_ra.shape

# =============================================================================
# 2. Comorbidity Extraction → Transaction Database
# =============================================================================
COMORBIDITIES = [d for d in ICD10_MAP if d != "Rheumatoid arthritis"]

df_trans = df_person_ra


# ── TUMOR_SUBMAP: Fine-grained Tumor Subclassification Dictionary (v6 New) ──
TUMOR_SUBMAP = {
    "Respiratory malignancy": [
        r"肺癌", r"肺恶性肿瘤", r"支气管癌",
        r"肺[腺鳞小大]细胞癌", r"非小细胞肺癌", r"小细胞肺癌",
    ],
    "Gastrointestinal malignancy": [
        r"胃癌", r"胃恶性肿瘤",
        r"结直肠癌", r"结肠癌", r"直肠癌",
        r"食管癌", r"食管恶性肿瘤",
        r"肝癌", r"肝细胞癌", r"原发性肝癌",
        r"胰腺癌", r"胰腺恶性肿瘤",
        r"胆管癌", r"胆囊癌",
    ],
    "Female-specific malignancy": [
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
    "Urologic malignancy": [
        r"肾癌", r"肾细胞癌", r"肾盂癌",
        r"膀胱癌", r"膀胱恶性肿瘤",
        r"前列腺癌", r"前列腺恶性肿瘤",
    ],
}
cols_keep = [c for c in df_trans.columns if c in COMORBIDITIES]
df_trans = df_trans[cols_keep]

# ── 中文表头自动正则映射为英文 ───────────────────────────────────────
matched_columns = {}
for col in df_person_ra.columns:
    for eng_name, patterns in ICD10_MAP.items():
        if eng_name == "Rheumatoid arthritis": 
            continue
        # 匹配任意一个中文正则
        if any(re.search(p, str(col), re.IGNORECASE) for p in patterns):
            matched_columns[col] = eng_name
            break

if matched_columns:
    # 仅保留匹配到的列，并重命名为标准英文
    df_trans = df_person_ra[list(matched_columns.keys())].rename(columns=matched_columns)
    # 如果有重复的映射目标列，进行按位或合并（防止一个英文并了多个中文列）
    df_trans = df_trans.groupby(level=0, axis=1).max() 
    print(f"✅ Auto-mapped {df_trans.shape[1]} Chinese columns to standard English medical terms.")
else:
    print("❌ Fatal: No columns matched the regex patterns in ICD10_MAP.")
    print("Excel headers preview:", list(df_person_ra.columns)[:10])

print(f"\nTransaction Matrix: {df_trans.shape[0]} rows × {df_trans.shape[1]} columns")
print("Top 15 Comorbidity Frequencies:")
freq_top = (df_trans.mean() * 100).sort_values(ascending=False).head(15)
for name, pct in freq_top.items():
    print(f"  {name:<35} {pct:.1f}%")

# =============================================================================
# 3. Apriori Association Rule Mining
# =============================================================================
print("\n─── Apriori Association Rule Mining ───")

MIN_SUPPORT    = 0.05
MIN_CONFIDENCE = 0.20
MIN_LIFT       = 1.2
N_RA = df_person_ra.shape[0]

frequent_items = apriori(df_trans,
                         min_support=MIN_SUPPORT,
                         use_colnames=True,
                         max_len=3)
print(f"Number of Frequent Itemsets: {len(frequent_items)}")

rules = association_rules(frequent_items, metric="lift", min_threshold=MIN_LIFT)
rules = rules[rules["confidence"] >= MIN_CONFIDENCE].copy()
rules["antecedents_str"] = rules["antecedents"].apply(lambda x: " + ".join(sorted(x)))
rules["consequents_str"] = rules["consequents"].apply(lambda x: " + ".join(sorted(x)))
rules = rules[rules["antecedents_str"] != rules["consequents_str"]]
rules_sorted = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

print(f"Valid Association Rules: {len(rules_sorted)}")
print("\nTop 20 Association Rules:")
print(f"{'Antecedent':<35} {'→'} {'Consequent':<35} {'Support':>10} {'Conf':>8} {'Lift':>8}")
print("─" * 105)
for _, row in rules_sorted.head(20).iterrows():
    print(f"{row['antecedents_str']:<35} → {row['consequents_str']:<35} "
          f"{row['support']:>9.1%} {row['confidence']:>7.1%} {row['lift']:>7.2f}x")

# =============================================================================
# ★ v5 Restructure: FOCUS_DISEASES grouped by pathological zones
# =============================================================================
FOCUS_DISEASES = [
    # ── Inflammatory/Systemic Zone (RA Core Pathology) ──────────────────────────
    "Interstitial Lung Disease",
    "Bronchiectasis",
    "Chronic Obstructive Pulmonary Disease",
    "Pulmonary Infection",
    "Pleural Disease",
    "Pulmonary Nodule/Mass",
    "Pulmonary Hypertension",
    "Osteoporosis",
    "Sjögren's Syndrome",
    "Heart Failure",
    "Venous Thromboembolism",
    "Anemia",
    "Hypoproteinemia/Malnutrition",
    "Renal Insufficiency",
    # ── Degenerative/Aging Zone (Background Comorbidities) ──────────────────────────────
    "Hypertension",
    "Coronary Heart Disease",
    "Cerebrovascular Disease",
    "Arteriosclerosis",
    "Diabetes Mellitus",
]

# =============================================================================
# 4. Co-occurrence Matrix & Conditional Probability
# =============================================================================
FOCUS_DISEASES = [d for d in FOCUS_DISEASES if d in df_trans.columns]
df_focus = df_trans[FOCUS_DISEASES]

cooccur = pd.DataFrame(0, index=FOCUS_DISEASES, columns=FOCUS_DISEASES)
for i, di in enumerate(FOCUS_DISEASES):
    for j, dj in enumerate(FOCUS_DISEASES):
        if i != j:
            cooccur.loc[di, dj] = (df_focus[di] & df_focus[dj]).sum()

cond_prob = pd.DataFrame(0.0, index=FOCUS_DISEASES, columns=FOCUS_DISEASES)
for di in FOCUS_DISEASES:
    n_di = df_focus[di].sum()
    for dj in FOCUS_DISEASES:
        if di != dj and n_di > 0:
            cond_prob.loc[di, dj] = cooccur.loc[di, dj] / n_di

print("\n─── Conditional Probability Matrix (P(Col|Row), Top 5×5) ───")
print(cond_prob.iloc[:5, :5].map(lambda x: f"{x:.1%}"))

# =============================================================================
# ★ Added in v5: Lift Calculation (Quantify association strength with RA)
# =============================================================================
print("\n─── Lift Calculation (Synchronous Prevalence Proxy) ───")
lift_records = []
for d in COMORBIDITIES:
    if d not in df_trans.columns:
        continue
    prev = df_trans[d].mean() * 100
    n    = int(df_trans[d].sum())
    if n < 5:
        continue
    zone = get_zone(d)
    lift_records.append({
        "Comorbidity":       d,
        "Category":          DISEASE_CATEGORY.get(d, "Other"),
        "Pathological Zone": zone,
        "Prevalence (%)":    round(prev, 1),
        "Cases":             n,
    })

df_lift_summary = pd.DataFrame(lift_records).sort_values("Prevalence (%)", ascending=False)

# =============================================================================
# Helper Functions
# =============================================================================
def _rgba_to_hex(rgba):
    r, g, b, _ = rgba
    return "#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255))

def save_show(fig, fname):
    fig.savefig(fname, dpi=800, bbox_inches="tight", facecolor="white")
    print(f"✅ Saved: {fname}")
    plt.show()
    plt.close(fig)

# =============================================================================
# Fig 1: Association Rules Bubble Plot
# =============================================================================
print("\n─── Plotting Fig 1: Association Rules Bubble Plot ───")
top_rules = rules_sorted.head(25).copy()
x_vals = np.arange(len(top_rules))
y_vals = top_rules["confidence"].values
s_vals = top_rules["support"].values * 8000
c_vals = top_rules["lift"].values

fig1, ax = plt.subplots(figsize=(11, 5))
fig1.patch.set_facecolor("white")
norm = mcolors.Normalize(vmin=c_vals.min(), vmax=c_vals.max())
scat = ax.scatter(x_vals, y_vals, s=s_vals, c=c_vals,
                  cmap="RdYlGn", norm=norm, alpha=0.78,
                  edgecolors="#444", linewidths=0.6, zorder=3)
ax.set_xticks(x_vals)
ax.set_xticklabels(
    [f"{r['antecedents_str']}\n→ {r['consequents_str']}"
     for _, r in top_rules.iterrows()],
    rotation=45, ha="right", fontsize=7,
)
ax.set_ylabel("Confidence", fontsize=12)
ax.set_ylim(0.15, 1.02)
ax.axhline(0.5, color="#E74C3C", lw=1, ls="--", alpha=0.55, label="Confidence = 50%")
ax.grid(axis="y", color="#EBEBEB", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
cbar = plt.colorbar(scat, ax=ax, shrink=0.85, pad=0.01)
cbar.set_label("Lift", fontsize=11)
cbar.ax.tick_params(labelsize=9)
for sup, lbl in [(0.05, "Support 5%"), (0.15, "Support 15%"), (0.30, "Support 30%")]:
    ax.scatter([], [], s=sup*8000, c="#888", alpha=0.55,
               edgecolors="#444", linewidths=0.5, label=lbl)
ax.legend(loc="upper right", fontsize=8.5, frameon=True,
          framealpha=0.92, edgecolor="#DDDDDD", ncol=2)
ax.set_title("Top 25 Association Rules Bubble Plot\nBubble Size = Support | Color = Lift (Green=High, Red=Low)",
             fontsize=13, fontweight="bold", loc="left", pad=10)
fig1.tight_layout()
save_show(fig1, "output_figure/RA3_AR_fig1_bubble.png")

# =============================================================================
# Fig 2: Conditional Probability Heatmap
# =============================================================================
print("\n─── Plotting Fig 2: Conditional Probability Heatmap ───")
mask = np.eye(len(FOCUS_DISEASES), dtype=bool)

fig2, ax = plt.subplots(figsize=(8, 6), dpi=300)
fig2.patch.set_facecolor("white")
sns.heatmap(
    cond_prob * 100, ax=ax, mask=mask,
    cmap="YlOrRd", fmt=".0f", annot=True,
    annot_kws={"size": 7.5, "weight": "bold"},
    linewidths=0.35, linecolor="#F2F0EC",
    cbar_kws={"label": "Conditional Probability (%)", "shrink": 0.82},
    vmin=0, vmax=65,
)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
ax.set_xlabel("Consequent Comorbidity", fontsize=11, labelpad=8)
ax.set_ylabel("Antecedent Comorbidity", fontsize=11, labelpad=8)
ax.set_title("Conditional Probability Matrix P(Column | Row)\n(Row = Antecedent Disease; Column = Consequent Disease)",
             fontsize=11, fontweight="bold", loc="center", pad=10)
for spine_name in ["top", "bottom", "left", "right"]:
    ax.spines[spine_name].set_visible(True)
    ax.spines[spine_name].set_edgecolor("#888888")
    ax.spines[spine_name].set_linewidth(0.8)
fig2.tight_layout()
save_show(fig2, "output_figure/RA3_AR_fig2_cond_prob_heatmap.png")

# =============================================================================
# Fig 3A: Comorbidity Co-occurrence Adjacency Network Graph (Undirected)
# =============================================================================
print("\n─── Plotting Fig 3A: Comorbidity Co-occurrence Adjacency Network ───")
net_diseases = [c for c in df_trans.columns]
n_dis = len(net_diseases)

adjacency = np.zeros((n_dis, n_dis))
for i, di in enumerate(net_diseases):
    idx1 = df_trans[di]
    for j, dj in enumerate(net_diseases):
        adjacency[i, j] = (idx1 & df_trans[dj]).sum()

adj_df = pd.DataFrame(adjacency, index=net_diseases, columns=net_diseases)
n_each = np.diagonal(adjacency).copy()
row_idx, col_idx = np.diag_indices_from(adjacency)
adjacency[row_idx, col_idx] = 0

G6 = nx.from_numpy_array(adjacency)
mapping = {i: net_diseases[i] for i in range(n_dis)}
G6 = nx.relabel_nodes(G6, mapping)
zero_edges = [(u, v) for u, v, d in G6.edges(data=True) if d["weight"] == 0]
G6.remove_edges_from(zero_edges)

for d in net_diseases:
    G6.nodes[d]["prevalence"] = df_trans[d].mean() * 100
    G6.nodes[d]["category"]   = DISEASE_CATEGORY.get(d, "Other")
    G6.nodes[d]["zone"]       = get_zone(d)
    G6.nodes[d]["n_cases"]    = int(df_trans[d].sum())

print(f"  Graph Nodes: {G6.number_of_nodes()} | Edges: {G6.number_of_edges()}")

# ★ v5: Nodes colored by 3 pathological zones
ZONE_COLORS = {"Inflammatory Zone": COLORS["Inflammatory Zone"], "Degenerative Zone": COLORS["Degenerative Zone"], "Rare Zone": COLORS["Rare Zone"]}
pos6 = nx.spring_layout(G6, k=80, seed=42, iterations=120)
node_sizes6   = [G6.nodes[n]["prevalence"] * 20 + 400 for n in G6.nodes]
node_colors6  = [ZONE_COLORS.get(G6.nodes[n]["zone"], "#7F8C8D") for n in G6.nodes]

all_weights6 = np.array([d["weight"] for _, _, d in G6.edges(data=True)], dtype=float)
max_w6 = all_weights6.max() if len(all_weights6) else 1.0
edge_widths6  = [w / max_w6 * 30.0 + 0.4 for w in all_weights6]
edge_alphas6  = all_weights6 / max_w6

fig6a, ax6 = plt.subplots(figsize=(10, 7), dpi=300)
fig6a.patch.set_facecolor("white")
ax6.set_facecolor("#FAFAFA")

edges6 = list(G6.edges(data=True))
for (u, v, d), ew, ea in zip(edges6, edge_widths6, edge_alphas6):
    nx.draw_networkx_edges(G6, pos6, ax=ax6, edgelist=[(u, v)],
                           width=ew, edge_color="#808080", alpha=float(ea))

nx.draw_networkx_nodes(G6, pos6, ax=ax6,
                       node_size=node_sizes6, node_color=node_colors6,
                       alpha=0.88, linewidths=1.0, edgecolors="white")
nx.draw_networkx_labels(G6, pos6, ax=ax6,
                        font_size=10, font_weight="bold", font_color="#1A1A1A")

# Legend: 3 Zones
zone_patches = [
    mpatches.Patch(color=ZONE_COLORS[z], label=z, alpha=0.88)
    for z in ["Inflammatory Zone", "Degenerative Zone", "Rare Zone"]
]
leg1 = ax6.legend(handles=zone_patches, loc="upper left", fontsize=9,
                  frameon=True, framealpha=0.92, edgecolor="#DDDDDD",
                  title="Pathological Zones (v5)", title_fontsize=9)
ax6.add_artist(leg1)

max_edge_idx = int(np.argmax(all_weights6))
u_max, v_max, d_max = edges6[max_edge_idx]

ax6.set_title("RA Comorbidity Co-occurrence Adjacency Network (v5)\n"
              "Node Size = Prevalence | Node Color = Pathological Zone | Edge Width & Alpha = Co-occurrence Cases",
              fontsize=12, fontweight="bold", loc="center", pad=10)

for spine_name in ["top", "bottom", "left", "right"]:
    ax6.spines[spine_name].set_visible(True)
    ax6.spines[spine_name].set_edgecolor("#888888")
    ax6.spines[spine_name].set_linewidth(0.8)
    
fig6a.tight_layout()
save_show(fig6a, "output_figure/RA3_AR_fig3A_comorbidity_adjacency_network.png")

# =============================================================================
# Fig 3B: Directed Comorbidity Network Graph (Based on Association Rules)
# =============================================================================
print("\n─── Plotting Fig 3B: Directed Comorbidity Network Graph ───")
G = nx.DiGraph()
for d in FOCUS_DISEASES:
    prev = df_focus[d].mean() * 100
    G.add_node(d, prevalence=prev,
               category=DISEASE_CATEGORY.get(d, "Other"),
               zone=get_zone(d))

two_item_rules = rules_sorted[
    (rules_sorted["antecedents"].apply(len) == 1) &
    (rules_sorted["consequents"].apply(len) == 1) &
    (rules_sorted["support"] >= 0.03)
].copy()

for _, row in two_item_rules.iterrows():
    a = list(row["antecedents"])[0]
    b = list(row["consequents"])[0]
    if a in FOCUS_DISEASES and b in FOCUS_DISEASES:
        G.add_edge(a, b,
                   weight=float(cooccur.loc[a, b]),
                   lift=float(row["lift"]),
                   confidence=float(row["confidence"]))

print(f"  Nodes: {G.number_of_nodes()} | Edges: {G.number_of_edges()}")
pos = nx.spring_layout(G, k=50, seed=42, iterations=100)

node_sizes  = [G.nodes[n]["prevalence"] * 30 + 300 for n in G.nodes]
node_colors = [ZONE_COLORS.get(G.nodes[n]["zone"], "#7F8C8D") for n in G.nodes]

edges   = list(G.edges())
weights = [G[u][v]["weight"] for u, v in edges]
lifts   = [G[u][v].get("lift", 1.0) for u, v in edges]
max_w   = max(weights) if weights else 1
edge_widths = [w / max_w * 4.0 + 0.5 for w in weights]
lift_norm   = mcolors.Normalize(vmin=1.0, vmax=max(lifts) if lifts else 2)
edge_colors = [_rgba_to_hex(plt.cm.plasma(lift_norm(l))) for l in lifts]

fig3, ax = plt.subplots(figsize=(10, 8), dpi=400)
fig3.patch.set_facecolor("white")
ax.set_facecolor("#FAFAFA")
nx.draw_networkx_nodes(G, pos, ax=ax,
                       node_size=node_sizes, node_color=node_colors,
                       alpha=0.90, linewidths=0.8, edgecolors="white")

# ★ Fix 2: Adjusted edge parameters
nx.draw_networkx_edges(G, pos, ax=ax,
                       width=edge_widths, edge_color=edge_colors,
                       alpha=0.85,
                       arrows=True,
                       arrowsize=15,
                       connectionstyle="arc3,rad=0.1",
                       min_source_margin=0,
                       min_target_margin=0)

nx.draw_networkx_labels(G, pos, ax=ax,
                        font_size=11, font_weight="bold", font_color="#1A1A1A")

legend_zone = [
    mpatches.Patch(color=ZONE_COLORS[z], label=z, alpha=0.88)
    for z in ["Inflammatory Zone", "Degenerative Zone", "Rare Zone"]
]
ax.legend(handles=legend_zone, loc="lower right", fontsize=11, ncol=1,
          frameon=True, framealpha=0.92, edgecolor="#DDDDDD",
          title="Pathological Zones", title_fontsize=10)

sm = plt.cm.ScalarMappable(cmap="plasma", norm=lift_norm)
sm.set_array([])
cbar3 = fig3.colorbar(sm, ax=ax, shrink=1.0, pad=0.005)
cbar3.set_label("Edge Lift", fontsize=10)
cbar3.ax.tick_params(labelsize=10)
ax.set_title("RA Comorbidity Network Graph\n"
             "Node Size = Prevalence | Node Color = Pathological Zone\n Edge Width = Co-occurrence Frequency | Edge Color = Lift",
             fontsize=12, fontweight="bold", loc="center", pad=10)

for spine_name in ["top", "bottom", "left", "right"]:
    ax.spines[spine_name].set_visible(True)
    ax.spines[spine_name].set_edgecolor("#888888")
    ax.spines[spine_name].set_linewidth(0.8)

fig3.tight_layout()
save_show(fig3, "output_figure/RA3_AR_fig3B_network.png")

# =============================================================================
# Fig 4: Bronchiectasis Special Bar Plot
# =============================================================================
print("\n─── Plotting Fig 4: Bronchiectasis Special Plot ───")
fig4, ax = plt.subplots(figsize=(9, 5), dpi=300)
fig4.patch.set_facecolor("white")

if "Bronchiectasis" in df_focus.columns:
    bx_mask   = df_focus["Bronchiectasis"].astype(bool)
    bx_rates  = df_focus[bx_mask].mean() * 100
    all_rates = df_focus.mean() * 100
    compare = pd.DataFrame({
        "BX Patients (%)":   bx_rates,
        "All RA (%)":        all_rates,
    }).drop(index="Bronchiectasis", errors="ignore")
    compare["Excess Risk (pp)"] = compare["BX Patients (%)"] - compare["All RA (%)"]
    compare = compare.sort_values("Excess Risk (pp)", ascending=True)
    y_pos = np.arange(len(compare))
    h = 0.95

    ax.barh(y_pos, compare["All RA (%)"], h,
            color="#BDC3C7", alpha=0.65, label="All RA Baseline", zorder=2)
    pos_mask = compare["Excess Risk (pp)"] > 0
    ax.barh(y_pos[pos_mask], compare.loc[pos_mask, "Excess Risk (pp)"], h,
            left=compare.loc[pos_mask, "All RA (%)"],
            color="#E74C3C", alpha=0.82, label="BX Excess Risk (+)", zorder=3)
    neg_mask = compare["Excess Risk (pp)"] < 0
    if neg_mask.any():
        ax.barh(y_pos[neg_mask], compare.loc[neg_mask, "Excess Risk (pp)"].abs(), h,
                left=compare.loc[neg_mask, "BX Patients (%)"],
                color="#2980B9", alpha=0.82, label="BX Below Baseline (-)", zorder=3)

    for i, (idx, row) in enumerate(compare.iterrows()):
        bx_v  = row["BX Patients (%)"]
        delta = row["Excess Risk (pp)"]
        color  = "#C0392B" if delta > 0 else "#1A6FA8"
        symbol = "+" if delta > 0 else ""
        ax.text(max(bx_v, row["All RA (%)"]) + 0.8, i,
                f"{bx_v:.0f}% ({symbol}{delta:.1f}pp)",
                va="center", fontsize=8.5, color=color, fontweight="bold")

    overall_bx = df_focus["Bronchiectasis"].mean() * 100
    ax.axvline(overall_bx, color="#888", lw=1, ls=":",
               alpha=0.6, label=f"Overall BX Prevalence {overall_bx:.1f}%")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(compare.index, fontsize=9)
    ax.set_xlabel("Comorbidity Detection Rate (%)", fontsize=11)
    ax.set_xlim(0, compare["BX Patients (%)"].max() + 22)
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=9, frameon=True,
              framealpha=0.9, edgecolor="#DDDDDD")
    ax.grid(axis="x", color="#EBEBEB", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    n_bx = bx_mask.sum()
    ax.set_title(f"Special Comorbidity Analysis for Bronchiectasis (BX) Patients\n"
                 f"P(X | BX) vs. All RA Patients Baseline ─ BX Patients n = {n_bx}",
                 fontsize=11, fontweight="bold", loc="center", pad=10)
    for spine_name in ["top", "right"]:
        ax.spines[spine_name].set_visible(True)
        ax.spines[spine_name].set_edgecolor("#888888")
        ax.spines[spine_name].set_linewidth(0.8)

fig4.tight_layout()
save_show(fig4, "output_figure/RA3_AR_fig4_bronchiectasis.png")

# =============================================================================
# Fig 5: Association Rules Metrics Scatter Plot
# =============================================================================
print("\n─── Plotting Fig 5: Association Rules Scatter Plot ───")
fig5, ax = plt.subplots(figsize=(9, 6), dpi=300)
fig5.patch.set_facecolor("white")
norm5 = mcolors.Normalize(vmin=rules_sorted["lift"].min(),
                          vmax=rules_sorted["lift"].max())
sc = ax.scatter(
    rules_sorted["support"] * 100, rules_sorted["confidence"] * 100,
    c=rules_sorted["lift"], s=80, cmap="RdYlGn", norm=norm5,
    alpha=0.72, edgecolors="#444", linewidths=0.5, zorder=3,
)
for _, row in rules_sorted.head(12).iterrows():
    label = f"{row['antecedents_str']} → {row['consequents_str']}"
    ax.annotate(label,
                xy=(row["support"] * 100, row["confidence"] * 100),
                fontsize=6.5, color="#2C2C2A",
                xytext=(6, 3), textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color="#BBBBBB", lw=0.5))
ax.axvline(MIN_SUPPORT * 100, color="#E74C3C", lw=1.2, ls="--", alpha=0.65,
           label=f"min_support = {MIN_SUPPORT:.0%}")
ax.axhline(MIN_CONFIDENCE * 100, color="#2980B9", lw=1.2, ls="--", alpha=0.65,
           label=f"min_confidence = {MIN_CONFIDENCE:.0%}")
ax.axvspan(MIN_SUPPORT * 100, rules_sorted["support"].max() * 100 + 1,
           alpha=0.04, color="#27AE60", zorder=0)
ax.axhspan(MIN_CONFIDENCE * 100, rules_sorted["confidence"].max() * 100 + 1,
           alpha=0.04, color="#27AE60", zorder=0)
ax.text(MIN_SUPPORT * 100 + 0.3, rules_sorted["confidence"].max() * 100 - 2,
        "Strong Rules Region", fontsize=9.5, color="#1E8449", style="italic")
ax.set_xlabel("Support (%)", fontsize=12)
ax.set_ylabel("Confidence (%)", fontsize=12)
ax.legend(fontsize=9.5, frameon=True, framealpha=0.9,
          edgecolor="#DDDDDD", loc="lower right")
ax.grid(color="#EBEBEB", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
ax.set_title("Association Rules Metrics Space\nX = Support | Y = Confidence | Color = Lift | Top-Right = Strong Rules",
             fontsize=12, fontweight="bold", loc="left", pad=10)
cbar5 = plt.colorbar(sc, ax=ax, shrink=1.0, pad=0.02)
cbar5.set_label("Lift", fontsize=11)
cbar5.ax.tick_params(labelsize=9)
n_strong = ((rules_sorted["support"] >= MIN_SUPPORT) &
            (rules_sorted["confidence"] >= MIN_CONFIDENCE)).sum()
ax.text(0.98, 0.02,
        f"Total Rules: {len(rules_sorted)}\nStrong Rules: {n_strong}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#555",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#DDDDDD", alpha=0.9))
for spine_name in ["top", "right"]:
    ax.spines[spine_name].set_visible(True)
    ax.spines[spine_name].set_edgecolor("#888888")
    ax.spines[spine_name].set_linewidth(0.8)
fig5.tight_layout()
save_show(fig5, "output_figure/RA3_AR_fig5_scatter.png")

# =============================================================================
# ★ v5 Added Fig 6: Comorbidity Prevalence Ranking by Pathological Zone
# =============================================================================
print("\n─── Plotting Fig 6 (v5 Added): Prevalence Ranking by Pathological Zone ───")

zone_order  = ["Inflammatory/Systemic Zone", "Degenerative/Aging Zone", "Rare/High-Value Zone"]
zone_map    = {"Inflammatory Zone": "Inflammatory/Systemic Zone", "Degenerative Zone": "Degenerative/Aging Zone", "Rare Zone": "Rare/High-Value Zone"}
zone_colors_fig = {
    "Inflammatory/Systemic Zone": COLORS["Inflammatory Zone"],
    "Degenerative/Aging Zone":    COLORS["Degenerative Zone"],
    "Rare/High-Value Zone":       COLORS["Rare Zone"],
}

df_lift_summary["Pathological_Zone_Display"] = df_lift_summary["Pathological Zone"].map(zone_map)

fig6, axes6 = plt.subplots(1, 3, figsize=(13, 6), dpi=300)
fig6.patch.set_facecolor("white")
fig6.suptitle("RA Comorbidity Pathological Zone Model (v5)\nPrevalence Ranking in Each Zone",
              fontsize=14, fontweight="bold", y=1.01, color="#2C2C2A")

for ax6i, zone_label in zip(axes6, zone_order):
    sub = df_lift_summary[df_lift_summary["Pathological_Zone_Display"] == zone_label].copy()
    sub = sub.sort_values("Prevalence (%)", ascending=True)
    color = zone_colors_fig[zone_label]

    bars = ax6i.barh(range(len(sub)), sub["Prevalence (%)"],
                     color=color, alpha=0.78, edgecolor="white", linewidth=0.5, 
                     height=0.98)
    for i, (_, r) in enumerate(sub.iterrows()):
        ax6i.text(r["Prevalence (%)"] + 0.5, i,
                  f"{r['Prevalence (%)']}% (n={r['Cases']})",
                  va="center", fontsize=8, color="#444444")

    ax6i.set_yticks(range(len(sub)))
    ax6i.set_yticklabels(sub["Comorbidity"], fontsize=8.5)
    ax6i.set_xlabel("Prevalence (%)", fontsize=10)
    ax6i.set_xlim(0, sub["Prevalence (%)"].max() + 18)
    ax6i.set_title(f"{zone_label}\n({len(sub)} Comorbidities)",
                   fontsize=9.5, fontweight="bold", color=color, pad=6)
    ax6i.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax6i.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax6i.spines[sp].set_visible(True)
        ax6i.spines[sp].set_edgecolor("#CCCCCC")

plt.tight_layout()
save_show(fig6, "output_figure/RA3_AR_fig6_pathological_partition.png")

# =============================================================================
# ★ v5 Added Fig 7: Hypoproteinemia/Malnutrition Associated Comorbidity Conditional Probability Plot
# =============================================================================
print("\n─── Plotting Fig 7 (v5 Added): Hypoproteinemia Special Plot ───")

TARGET = "Hypoproteinemia/Malnutrition"
if TARGET in df_focus.columns:
    hypo_mask   = df_focus[TARGET].astype(bool)
    df_hypo     = df_focus[hypo_mask]
    df_non_hypo = df_focus[~hypo_mask]
    n_hypo      = hypo_mask.sum()

    correlate_diseases = [d for d in FOCUS_DISEASES if d != TARGET]
    hypo_rates = df_hypo[correlate_diseases].mean() * 100
    all_rates  = df_focus[correlate_diseases].mean() * 100
    lift_vals  = hypo_rates / all_rates.replace(0, np.nan)

    compare7 = pd.DataFrame({
        "Hypoproteinemia Group (%)":   hypo_rates,
        "Full Cohort Baseline (%)":    all_rates,
        "Lift":                        lift_vals,
    }).sort_values("Lift", ascending=True)

    y_pos7 = np.arange(len(compare7))
    h7 = 0.98

    fig7, ax7 = plt.subplots(figsize=(9, 7), dpi=300)
    fig7.patch.set_facecolor("white")

    # Full Cohort Baseline Bars (Grey)
    ax7.barh(y_pos7, compare7["Full Cohort Baseline (%)"], h7,
             color="#BDC3C7", alpha=0.60, label="Full RA Cohort Baseline", zorder=2)
    # Hypoproteinemia Group Excess (Red) or Below Baseline (Blue)
    delta = compare7["Hypoproteinemia Group (%)"] - compare7["Full Cohort Baseline (%)"]
    pos_m = delta > 0
    neg_m = delta <= 0
    ax7.barh(y_pos7[pos_m], delta[pos_m], h7,
             left=compare7.loc[pos_m, "Full Cohort Baseline (%)"],
             color="#C0392B", alpha=0.82, label="Hypoproteinemia Group Excess Risk", zorder=3)
    if neg_m.any():
        ax7.barh(y_pos7[neg_m], delta[neg_m].abs(), h7,
                 left=compare7.loc[neg_m, "Hypoproteinemia Group (%)"],
                 color="#2980B9", alpha=0.82, label="Hypoproteinemia Group Below Baseline", zorder=3)

    # Numerical Annotations (Lift values)
    for i, (idx, row) in enumerate(compare7.iterrows()):
        lift_str = f"Lift={row['Lift']:.2f}x"
        color_t  = "#C0392B" if delta.iloc[i] > 0 else "#1A6FA8"
        ax7.text(max(row["Hypoproteinemia Group (%)"], row["Full Cohort Baseline (%)"]) + 1.0,
                 i, lift_str, va="center", fontsize=8.5,
                 color=color_t, fontweight="bold")

    ax7.set_yticks(y_pos7)
    ax7.set_yticklabels(compare7.index, fontsize=9.5)
    ax7.set_xlabel("Comorbidity Detection Rate (%)", fontsize=11)
    ax7.set_xlim(0, compare7["Hypoproteinemia Group (%)"].max() + 22)
    ax7.invert_yaxis()
    ax7.axvline(compare7["Full Cohort Baseline (%)"].mean(), color="#888",
                lw=1, ls=":", alpha=0.5)
    ax7.legend(loc="lower right", fontsize=9, frameon=True,
               framealpha=0.9, edgecolor="#DDDDDD")
    ax7.grid(axis="x", color="#EBEBEB", linewidth=0.7, zorder=0)
    ax7.set_axisbelow(True)
    ax7.set_title(
        f"Hypoproteinemia/Malnutrition Co-occurring Comorbidity Analysis (v5)\n"
        f"P(X | Hypoproteinemia) vs. Full Cohort Baseline ─ Hypoproteinemia Group n={n_hypo}\n"
        f"(Labels = Lift; >1.0 indicates positive association with hypoproteinemia)",
        fontsize=11, fontweight="bold", loc="center", pad=10,
    )
    for spine_name in ["top", "right"]:
        ax7.spines[spine_name].set_visible(True)
        ax7.spines[spine_name].set_edgecolor("#888888")
        ax7.spines[spine_name].set_linewidth(0.8)

    fig7.tight_layout()
    save_show(fig7, "output_figure/RA3_AR_fig7_hypoprotein_lift.png")

    # Console Summary
    print(f"\n  Hypoproteinemia Special Summary (n={n_hypo}):")
    print(f"  {'Comorbidity':<30} {'Hypo Group':>12} {'Full Cohort':>12} {'Lift':>8}")
    print("  " + "─" * 66)
    for _, r in compare7.sort_values("Lift", ascending=False).iterrows():
        print(f"  {r.name:<30} {r['Hypoproteinemia Group (%)']:>11.1f}% "
              f"{r['Full Cohort Baseline (%)']:>11.1f}% {r['Lift']:>7.2f}x")
else:
    print(f"  ⚠️  {TARGET} column not in FOCUS_DISEASES. Skipping Fig7.")

# =============================================================================
# ★ v6 Added Fig 8: Tumor Subclass × FOCUS_DISEASES Conditional Probability Plot
# =============================================================================
print("\n─── Plotting Fig 8 (v6 Added): Tumor Subclass Prevalence Plot ───")

_diag_col = None
for _c in ["Discharge_Diagnosis", "Diagnosis_Text", "diagnosis"]:
    if _c in df_person_ra.columns:
        _diag_col = _c
        break

tumor_sub_rates = {}
tumor_sub_ns    = {}

if _diag_col:
    for sub_name, pats in TUMOR_SUBMAP.items():
        col_vals = df_person_ra[_diag_col].apply(
            lambda x: int(any(re.search(p, str(x), re.IGNORECASE) for p in pats))
        )
        tumor_sub_rates[sub_name] = col_vals.mean() * 100
        tumor_sub_ns[sub_name]    = int(col_vals.sum())
else:
    for sub_name in TUMOR_SUBMAP.keys():
        _mapped = {"Hematologic Malignancy Sub": "Hematologic Malignancy"}.get(sub_name, sub_name)
        if _mapped in df_person_ra.columns:
            tumor_sub_rates[sub_name] = df_person_ra[_mapped].mean() * 100
            tumor_sub_ns[sub_name]    = int(df_person_ra[_mapped].sum())
        else:
            tumor_sub_rates[sub_name] = 0.0
            tumor_sub_ns[sub_name]    = 0

tumor_sub_df8 = pd.DataFrame({
    "Subclass":   list(tumor_sub_rates.keys()),
    "Prevalence (%)": [round(v, 2) for v in tumor_sub_rates.values()],
    "n":          list(tumor_sub_ns.values()),
}).sort_values("Prevalence (%)", ascending=True)

# ── 8B Plot Horizontal Bar Chart ─────────────────────────────────────────────────
if tumor_sub_df8["n"].sum() > 0:
    fig8, axes8 = plt.subplots(1, 2, figsize=(15, 5), dpi=300)
    fig8.patch.set_facecolor("white")
    fig8.suptitle("RA Comorbidity Malignancy Subclass Special Analysis (v6)",
                  fontsize=14, fontweight="bold", y=1.02, color="#2C2C2A")

    # Left plot: Subclass prevalence chart
    ax8l = axes8[0]
    bar_colors8 = [COLORS.get("Malignancy", "#2C3E50")] * len(tumor_sub_df8)
    bars8 = ax8l.barh(range(len(tumor_sub_df8)), tumor_sub_df8["Prevalence (%)"],
                      color=bar_colors8, alpha=0.82, edgecolor="white", height=0.98)
    for i, (_, r) in enumerate(tumor_sub_df8.iterrows()):
        ax8l.text(r["Prevalence (%)"] + 0.05, i,
                  f"{r['Prevalence (%)']}% (n={r['n']})",
                  va="center", fontsize=8.5, color="#333333")
    ax8l.set_yticks(range(len(tumor_sub_df8)))
    ax8l.set_yticklabels(tumor_sub_df8["Subclass"], fontsize=9)
    ax8l.set_xlabel("Prevalence (%)", fontsize=10)
    ax8l.set_xlim(0, tumor_sub_df8["Prevalence (%)"].max() * 1.5 + 0.5)
    ax8l.set_title("Malignancy Subclass Prevalence\n(Based on TUMOR_SUBMAP across full course)",
                   fontsize=10, fontweight="bold")
    ax8l.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax8l.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax8l.spines[sp].set_visible(False)

    # Right plot: Malignancy Patients vs. Cohort Core Comorbidities
    ax8r = axes8[1]
    _any_tumor_mask = pd.Series(False, index=df_person_ra.index)
    for _tc in ["Solid Malignancy", "Hematologic Malignancy", "Lung Cancer"]:
        if _tc in df_person_ra.columns:
            _any_tumor_mask |= (df_person_ra[_tc] == 1)

    n_tumor_pts = _any_tumor_mask.sum()
    if n_tumor_pts >= 5:
        _compare_diseases = [
            "Osteoporosis", "Hypoproteinemia/Malnutrition", "Anemia",
            "Pulmonary Infection", "Hypertension", "Renal Insufficiency", "Interstitial Lung Disease"
        ]
        _compare_diseases = [d for d in _compare_diseases if d in df_person_ra.columns]

        tumor_pts_rates  = df_person_ra.loc[_any_tumor_mask, _compare_diseases].mean() * 100
        all_pts_rates    = df_person_ra[_compare_diseases].mean() * 100
        delta_8r         = tumor_pts_rates - all_pts_rates

        y_pos8r = np.arange(len(_compare_diseases))
        ax8r.barh(y_pos8r, all_pts_rates.values, 0.6,
                  color="#BDC3C7", alpha=0.6, label="Full Cohort Baseline")
        pos_mask8 = delta_8r > 0
        neg_mask8 = delta_8r <= 0
        if pos_mask8.any():
            ax8r.barh(y_pos8r[pos_mask8.values], delta_8r[pos_mask8].values, 0.98,
                      left=all_pts_rates[pos_mask8].values,
                      color="#C0392B", alpha=0.80, label="Tumor Patients Excess")
        if neg_mask8.any():
            ax8r.barh(y_pos8r[neg_mask8.values], delta_8r[neg_mask8].abs().values, 0.98,
                      left=tumor_pts_rates[neg_mask8].values,
                      color="#2980B9", alpha=0.80, label="Tumor Patients Below Baseline")

        for i, d in enumerate(_compare_diseases):
            rate_t = tumor_pts_rates[d]
            rate_a = all_pts_rates[d]
            lift_v = rate_t / rate_a if rate_a > 0 else float("nan")
            ax8r.text(max(rate_t, rate_a) + 1.0, i,
                      f"Lift={lift_v:.2f}x",
                      va="center", fontsize=8.5,
                      color="#C0392B" if lift_v > 1 else "#1A6FA8")

        ax8r.set_yticks(y_pos8r)
        ax8r.set_yticklabels(_compare_diseases, fontsize=9.5)
        ax8r.set_xlabel("Comorbidity Detection Rate (%)", fontsize=10)
        ax8r.set_xlim(0, max(tumor_pts_rates.max(), all_pts_rates.max()) + 22)
        ax8r.set_title(f"Co-occurring Comorbidities in Tumor Patients vs. Baseline\n(Merged Any Malignancy, n={n_tumor_pts})",
                       fontsize=10, fontweight="bold")
        ax8r.legend(fontsize=9, frameon=False)
        ax8r.grid(axis="x", color="#E8E6E0", linewidth=0.5)
        ax8r.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax8r.spines[sp].set_visible(False)
    else:
        ax8r.text(0.5, 0.5, f"Insufficient tumor patients (n={n_tumor_pts}). Skipping plot.",
                  transform=ax8r.transAxes, ha="center", va="center", fontsize=10)
        ax8r.set_axis_off()

    plt.tight_layout()
    save_show(fig8, "output_figure/RA3_AR_fig8_tumor_subclass.png")
    print(f"  Malignancy Subclass Summary (Prevalence):")
    for _, r in tumor_sub_df8.sort_values("Prevalence (%)", ascending=False).iterrows():
        print(f"    {r['Subclass']:<35} {r['Prevalence (%)']}% (n={r['n']})")
else:
    tumor_sub_df8 = pd.DataFrame()
    print("  ⚠️  No tumor diagnoses detected. Skipping Fig 8.")

# =============================================================================
# ★ v6 Added Fig 9: Anemia Etiology Subgroup Lift Bar Chart
# =============================================================================
print("\n─── Plotting Fig 9 (v6 Added): Anemia Etiology Subgroup Lift Plot ───")

_anemia_col  = "Anemia"
_anemia_flag = "Anemia"

anemia_etiology_map = {
    "Gastrointestinal-related": "Anemia_GI_related",
    "Nutrition-related":        "Anemia_Nutrition_related",
    "Hematologic-related":      "Anemia_Hematologic_related",
    "Anemia of Chronic Disease (ACD)": "Anemia_ACD",
}

# ── Construct columns in real-time if subgroups do not exist ──────────────────
if _anemia_col in df_person_ra.columns and df_person_ra[_anemia_col].sum() > 0:
    _visit_col = next((c for c in ["Admission_Count", "visit_count"] if c in df_person_ra.columns), None)
    _visit_median = df_person_ra[_visit_col].median() if _visit_col else 3.0

    if "Anemia_GI_related" not in df_person_ra.columns:
        _gi_col   = "Gastritis/Peptic Ulcer"
        _nutr_col = "Hypoproteinemia/Malnutrition"
        _heme_col = "Hematologic Malignancy"
        df_person_ra["Anemia_GI_related"] = (
            (df_person_ra[_anemia_col] == 1) &
            (df_person_ra[_gi_col] == 1 if _gi_col in df_person_ra.columns else False)
        ).astype(int)
        df_person_ra["Anemia_Nutrition_related"] = (
            (df_person_ra[_anemia_col] == 1) &
            (df_person_ra[_nutr_col] == 1 if _nutr_col in df_person_ra.columns else False)
        ).astype(int)
        df_person_ra["Anemia_Hematologic_related"] = (
            (df_person_ra[_anemia_col] == 1) &
            (df_person_ra[_heme_col] == 1 if _heme_col in df_person_ra.columns else False)
        ).astype(int)
        if _visit_col:
            df_person_ra["Anemia_ACD"] = (
                (df_person_ra[_anemia_col] == 1) &
                (df_person_ra["Anemia_GI_related"] == 0) &
                (df_person_ra["Anemia_Nutrition_related"]   == 0) &
                (df_person_ra["Anemia_Hematologic_related"] == 0) &
                (df_person_ra[_visit_col] >= _visit_median)
            ).astype(int)
        else:
            df_person_ra["Anemia_ACD"] = 0

    _anemia_mask9 = df_person_ra[_anemia_col] == 1
    _n_anemia9    = int(_anemia_mask9.sum())
    _df_anemia9   = df_person_ra[_anemia_mask9]

    ae9_rows = []
    for label_e, col_e in anemia_etiology_map.items():
        if col_e not in df_person_ra.columns:
            ae9_rows.append({"Etiology Subgroup": label_e, "n": 0,
                             "P(Subgroup|Anemia)(%)": 0.0, "Baseline Rate(%)": 0.0,
                             "Lift": float("nan"), "Interpretation": "—"})
            continue
        n_e    = int(_df_anemia9[col_e].sum())
        p_e    = n_e / _n_anemia9 * 100 if _n_anemia9 > 0 else 0.0
        base_p = df_person_ra[col_e].mean() * 100
        lift   = (p_e / base_p) if base_p > 0 else float("nan")
        interp = "⬆⬆ Strong Association" if lift >= 1.5 else ("⬆ Weak Association" if lift >= 1.2 else "≈ Background Level")
        ae9_rows.append({
            "Etiology Subgroup": label_e, "n": n_e,
            "P(Subgroup|Anemia)(%)": round(p_e, 1),
            "Baseline Rate(%)": round(base_p, 1),
            "Lift": round(lift, 3) if not np.isnan(lift) else float("nan"),
            "Interpretation": interp
        })

    ae9_df = pd.DataFrame(ae9_rows)

    # Plot
    lift_vals9 = pd.to_numeric(ae9_df["Lift"], errors="coerce")
    colors9    = ["#E74C3C" if v >= 1.5 else ("#F39C12" if v >= 1.2 else "#2980B9")
                  for v in lift_vals9]

    fig9, ax9 = plt.subplots(figsize=(8, 2.5), dpi=300)
    fig9.patch.set_facecolor("white")
    y9 = np.arange(len(ae9_df))
    ax9.barh(y9, lift_vals9, color=colors9, alpha=0.83, edgecolor="white")
    ax9.axvline(1.0, color="#888880", lw=1.2, ls="--", alpha=0.8, label="Lift=1 (No Lift)")
    ax9.axvline(1.5, color="#E74C3C", lw=0.8, ls=":",  alpha=0.6, label="Lift=1.5 (Strong Threshold)")

    for i, row9 in ae9_df.iterrows():
        lv = lift_vals9.iloc[i]
        if not np.isnan(lv):
            ax9.text(lv + 0.04, i,
                     f"{lv:.2f}x | P={row9['P(Subgroup|Anemia)(%)']:.1f}% (n={row9['n']})",
                     va="center", fontsize=8.5, color="#333333")

    ax9.set_yticks(y9)
    ax9.set_yticklabels(ae9_df["Etiology Subgroup"], fontsize=9.5)
    ax9.set_xlabel("Lift (Anemia Patients vs. Full Cohort Baseline)", fontsize=10)
    ax9.set_title(f"Anemia Etiology Subgroup Lift Analysis (v6)\n"
                  f"(Red=Strong Association≥1.5x, Orange=Weak Association≥1.2x, Blue=Background | n_Anemia={_n_anemia9})",
                  fontsize=10, fontweight="bold", color="#2C2C2A")
    ax9.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax9.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax9.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax9.spines[sp].set_visible(False)

    plt.tight_layout()
    save_show(fig9, "output_figure/RA3_AR_fig9_anemia_etiology_lift.png")

    print(f"\n  Anemia Etiology Subgroup Summary (n_Anemia={_n_anemia9}):")
    print(f"  {'Etiology Subgroup':<35} {'n':>5} {'P(Etiology|Anemia)%':>20} {'Lift':>7} {'Interpretation'}")
    print("  " + "-" * 85)
    for _, r9 in ae9_df.iterrows():
        lv_str = f"{r9['Lift']:.3f}x" if not np.isnan(r9["Lift"]) else "  nan"
        print(f"  {r9['Etiology Subgroup']:<35} {r9['n']:>5} {r9['P(Subgroup|Anemia)(%)']:>19.1f}% "
              f"{lv_str:>7}  {r9['Interpretation']}")
else:
    ae9_df = pd.DataFrame()
    print(f"  ⚠️  Anemia column not found or no cases available. Skipping Fig 9.")


# 7. Export Association Rules Table & Key Summary
# ══════════════════════════════════════════════════════════════════
export_cols = ["antecedents_str", "consequents_str",
               "support", "confidence", "lift",
               "antecedent support", "consequent support"]
rules_export = rules_sorted[export_cols].copy()
rules_export.columns = ["Antecedent", "Consequent", "Support", "Confidence",
                        "Lift", "Antecedent_Frequency", "Consequent_Frequency"]
for col in ["Support", "Confidence", "Antecedent_Frequency", "Consequent_Frequency"]:
    rules_export[col] = (rules_export[col] * 100).round(2)
rules_export["Lift"] = rules_export["Lift"].round(3)

with pd.ExcelWriter("output_excel/YJY_RA3_association_rules_v7del.xlsx",
                    engine="openpyxl") as w:
    rules_export.to_excel(w, sheet_name="Association_Rules_Details", index=False)
    (cond_prob * 100).round(1).to_excel(w, sheet_name="Conditional_Prob_Matrix(%)")
    freq_summary = (df_focus.mean() * 100).sort_values(ascending=False)\
                   .rename("Detection_Rate(%)").reset_index()
    freq_summary.columns = ["Comorbidity", "Detection_Rate(%)"]
    freq_summary["Detection_Rate(%)"] = freq_summary["Detection_Rate(%)"].round(1)
    freq_summary.to_excel(w, sheet_name="Comorbidity_Freq_Summary", index=False)
    df_lift_summary.to_excel(w, sheet_name="Pathological_Zones_v5", index=False)
    if TARGET in df_focus.columns:
        compare7.reset_index().rename(columns={"index": "Comorbidity"})\
                .to_excel(w, sheet_name="Hypoproteinemia_Analysis_v5", index=False)
    # ── ★ v6 Added Sheets ───────────────────────────────────────────────────────
    if not tumor_sub_df8.empty:
        tumor_sub_df8.to_excel(w, sheet_name="Tumor_Subclass_Prevalence_v6", index=False)
    if not ae9_df.empty:
        ae9_df.to_excel(w, sheet_name="Anemia_Etiology_Lift_v6", index=False)

print("✅ Rules table saved: YJY_RA3_association_rules_v7.xlsx (7 sheets)")

# ── Console Summary ────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("【Key Findings Summary v6】")
print("─" * 80)
print("\nTop 5 Strongest Association Rules (Highest Lift):")
for i, (_, row) in enumerate(rules_sorted.head(5).iterrows(), 1):
    print(f"  {i}. {row['antecedents_str']} → {row['consequents_str']}")
    print(f"     Support={row['support']:.1%} | Confidence={row['confidence']:.1%}"
          f" | Lift={row['lift']:.2f}x")

if "Bronchiectasis" in df_focus.columns:
    bx_n = df_focus["Bronchiectasis"].sum()
    print(f"\nBronchiectasis Patients: {bx_n} cases (Detection Rate {bx_n/N_RA*100:.1f}%)")
    bx_rules = rules_sorted[
        rules_sorted["antecedents_str"].str.contains("Bronchiectasis") |
        rules_sorted["consequents_str"].str.contains("Bronchiectasis")
    ].head(5)
    if len(bx_rules):
        print("  Involved Association Rules for Bronchiectasis:")
        for _, row in bx_rules.iterrows():
            print(f"    {row['antecedents_str']} → {row['consequents_str']}"
                  f" | lift={row['lift']:.2f} | conf={row['confidence']:.1%}")

print(f"\nPathological Zones (v5):")
for zone_lbl in ["Inflammatory Zone", "Degenerative Zone", "Rare Zone"]:
    n_z = (df_lift_summary["Pathological Zone"] == zone_lbl).sum()
    print(f"  {zone_lbl}: {n_z} Comorbidities")

print("\nOutput Figures (output_figure/):")
print("  AR_fig1_bubble.png                         Association Rules Bubble Plot")
print("  AR_fig2_cond_prob_heatmap.png               Conditional Probability Heatmap")
print("  AR_fig3A_comorbidity_adjacency_network.png  Co-occurrence Adjacency Network (Undirected)")
print("  AR_fig3B_network.png                        Directed Comorbidity Network Graph")
print("  AR_fig4_bronchiectasis.png                  Bronchiectasis Special Plot")
print("  AR_fig5_scatter.png                         Association Rules Scatter Plot")
print("  AR_fig6_pathological_partition.png          ★ v5 Pathological Zone Ranking Plot")
print("  AR_fig7_hypoprotein_lift.png                ★ v5 Hypoproteinemia Special Lift Plot")
print("  AR_fig8_tumor_subclass.png                  ★ v6 Tumor Subclass Prevalence & Contrast Plot")
print("  AR_fig9_anemia_etiology_lift.png            ★ v6 Anemia Etiology Subgroup Lift Chart")
print()
print("Exported Sheets (7 total):")
print("  Association_Rules_Details / Conditional_Prob_Matrix(%) / Comorbidity_Freq_Summary")
print("  Pathological_Zones_v5 / Hypoproteinemia_Analysis_v5")
print("  Tumor_Subclass_Prevalence_v6 ★ v6 / Anemia_Etiology_Lift_v6 ★ v6")
print("=" * 80)

plt.show()