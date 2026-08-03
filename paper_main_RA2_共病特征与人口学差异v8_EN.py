import os
import numpy as np
import pandas as pd
import re
from collections import defaultdict, Counter
from scipy import stats
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

os.makedirs("output_figure", exist_ok=True)
os.makedirs("output_excel",  exist_ok=True)

# ── 字体设置（中文支持）──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":     "sans-serif",
    "font.sans-serif": ["STSong", "Arial Unicode MS", "DejaVu Sans"],
})

C_AGE0 = "#4E79A7"   # ≤39 years
C_AGE1 = "#59A14F"   # 40–49 years
C_AGE2 = "#F28E2B"   # 50–59 years
C_AGE3 = "#E15759"   # 60–69 years
C_AGE4 = "#B07AA1"   # 70–79 years
C_AGE5 = "#9C755F"   # ≥80 years
C_NEUTRAL = "#888780"

# ══════════════════════════════════════════════════════════════════════════════
# 1  数据加载
# ══════════════════════════════════════════════════════════════════════════════

df = pd.read_excel('data/cleaned_data_去除箭头标记_97523.xlsx')
df["admission_date"] = pd.to_datetime(df["入院时间"], errors="coerce")
df["discharge_date"] = pd.to_datetime(df["出院时间"], errors="coerce")

print("=" * 60)
print("【Raw Data Overview】")
print(f"  Total Admissions: {len(df):,}")
print(f"  Unique Patient IDs: {df['住院号'].nunique():,}")


# ══════════════════════════════════════════════════════════════════════════════
# 2  ICD-10 共病词典 【v6 版本，与 RA1-v6 完全一致】
# ══════════════════════════════════════════════════════════════════════════════

"""
ICD10_MAP v6 — 与 main_RA1_数据预处理与共病提取v6.py 保持完全一致
53个分类 / 270条正则 / 4个DISEASE_CATEGORY颜色桶
"""

ICD10_MAP = {

    # ── RA 本身 ─────────────────────────────────────────────────────────────
    "Rheumatoid arthritis": [
        r"类风湿[性]?关节炎",
        r"血清反应[阳阴]性[的]?类风湿",
    ],

    # ── 呼吸系统 ─────────────────────────────────────────────────────────────
    "Bronchiectasis": [r"支气管扩张"],
    "Interstitial lung disease": [
        r"间质性肺[炎病]",
        r"肺间质纤维化",
        r"类风湿性关节炎伴肺间质",
    ],
    "Chronic obstructive pulmonary disease": [
        r"慢性阻塞性肺",
        r"慢阻肺",
        r"COPD",
    ],
    # ★ v5新增：慢性支气管炎独立拆出
    "Chronic bronchitis": [r"慢性支气管炎"],
    "Pulmonary infection": [
        r"肺炎",
        r"肺部感染",
        r"支气管肺炎",
        r"大叶性肺炎",
    ],
    "Pleural disease": [
        r"胸膜炎",
        r"胸腔积液",
        r"胸膜增厚",
        r"胸膜肥厚",
        r"类风湿性胸膜",
    ],
    "Respiratory failure": [
        r"呼吸衰竭",
        r"呼吸功能不全",
    ],
    "Pulmonary arterial hypertension": [
        r"肺动脉高压",
        r"肺高压",
    ],
    "Pulmonary nodule/space-occupying lesion": [
        r"肺结节",
        r"肺占位",
        r"肺占位性病变",
        r"肺部影像学异常",
        r"肺部阴影",
        r"肺部肿物",
        r"肺诊断性影像异常",
        r"肺诊断性影像检查的异常所见",
        r"腹部诊断性影像异常",
    ],
    # ★ v5新增：肺气肿独立分类
    "Emphysema": [
        r"肺气肿",
        r"肺气肿合并肺大泡",
        r"肺大泡",
    ],
    "Pulmonary tuberculosis": [
        r"肺结核",
        r"结核性",
        r"结核病",
        r"TB",
    ],

    # ── 骨骼肌肉 ─────────────────────────────────────────────────────────────
    "Osteoporosis": [
        r"骨质疏松",
        r"骨密度降低",
        r"骨量减少",
    ],
    "Osteoarthritis": [
        r"骨关节[炎病]",
        r"退行性关节",
        r"骨性关节炎",
    ],

    # ── 心血管系统 ───────────────────────────────────────────────────────────
    "Hypertension": [
        r"高血压",
        r"原发性高血压",
        r"继发性高血压",
    ],
    "Coronary heart disease": [
        r"冠[状动脉]心病",
        r"冠心病",
        r"心绞痛",
        r"心肌梗[塞死]",
    ],
    "Heart failure": [
        r"心力衰竭",
        r"心衰",
        r"心功能不全",
        r"心功能[Ⅰ-Ⅳ级\d]",
    ],
    "Arrhythmia": [
        r"心律失常",
        r"心房颤动",
        r"心房扑动",
        r"室性心动过速",
    ],
    "Valvular heart disease": [
        r"心脏瓣膜",
        r"瓣膜病",
        r"二尖瓣",
        r"主动脉瓣",
    ],
    "Cerebrovascular disease": [
        r"脑血管[病意外]",
        r"脑梗[塞死]",
        r"脑出血",
        r"卒中",
        r"脑卒中",
        r"短暂性脑缺血",
    ],
    "Arteriosclerosis": [
        r"动脉硬化",
        r"动脉粥样硬化",
        r"颈动脉斑块",
    ],
    "Venous thromboembolism": [
        r"静脉血栓",
        r"深静脉血栓",
        r"肺栓塞",
        r"血栓栓塞",
        r"下肢静脉肌间血栓",
        r"下肢深静脉血栓",
    ],
    # ★ v5新增：凝血功能异常
    "Coagulopathy": [
        r"D-二聚体升高",
        r"D二聚体升高",
        r"凝血功能异常",
        r"凝血功能障碍",
        r"弥散性血管内凝血",
        r"DIC",
        r"纤维蛋白原升高",
    ],

    # ── 代谢/内分泌 ──────────────────────────────────────────────────────────
    "Dyslipidemia": [
        r"高脂血症",
        r"高血脂",
        r"血脂异常",
        r"高胆固醇",
        r"高甘油三酯",
        r"混合性高脂血症",
    ],
    "Diabetes mellitus": [
        r"糖尿病",
        r"2型糖尿病",
        r"1型糖尿病",
        r"糖耐量异常",
    ],
    "Hyperuricemia": [
        r"高尿酸血症",
        r"痛风",
        r"尿酸升高",
    ],
    "Thyroid disorder": [
        r"甲状腺",
        r"甲亢",
        r"甲减",
        r"甲状腺功能",
        r"桥本",
        r"甲状腺炎",
    ],
    # ★ v5新增：高同型半胱氨酸血症
    "Hyperhomocysteinemia": [
        r"高同型半胱氨酸血症",
        r"同型半胱氨酸升高",
        r"HCY升高",
        r"Hcy升高",
    ],
    "Hypoalbuminemia/Malnutrition": [
        r"低蛋白血症",
        r"低白蛋白血症",
        r"营养不良",
        r"蛋白质营养不良",
        r"低营养状态",
        r"营养缺乏",
    ],
    "Electrolyte imbalance": [
        r"电解质紊乱",
        r"电解质代谢紊乱",
        r"低钾血症",
        r"高钾血症",
        r"低钠血症",
        r"高钠血症",
        r"低钙血症",
        r"高钙血症",
        r"低镁血症",
        r"电解质失衡",
    ],

    # ── 感染 ─────────────────────────────────────────────────────────────────
    # Bug2修复：负向前瞻排除"感染性心内膜炎"
    "Non-pulmonary infection": [
        r"感染(?!性心内膜炎)",
        r"败血症",
        r"脓毒症",
        r"泌尿系感染",
        r"皮肤感染",
        r"软组织感染",
        r"肠道感染",
    ],

    # ── 风湿/免疫 ─────────────────────────────────────────────────────────────
    "Sjögren's syndrome": [
        r"干燥综合征",
        r"Sjogren",
        r"继发性干燥",
    ],
    "Other rheumatic diseases": [
        r"系统性红斑狼疮",
        r"强直性脊柱炎",
        r"银屑病关节炎",
        r"混合性结缔组织",
    ],

    # ── 消化系统 ─────────────────────────────────────────────────────────────
    "Gastritis/Peptic ulcer": [
        r"胃炎",
        r"胃溃疡",
        r"十二指肠溃疡",
        r"消化性溃疡",
        r"胃食管反流",
    ],
    "Gallbladder disease": [
        r"胆囊炎",
        r"胆石症",
        r"胆囊结石",
        r"胆囊息肉",
    ],
    "Liver disease": [
        r"肝[炎硬化]",
        r"肝功能异常",
        r"脂肪肝",
        r"肝损",
        r"药物性肝",
        r"乙肝表面抗原携带者",
        r"乙型肝炎病毒携带",
        r"肝功能不全",
        r"肝功能检查的异常结果",
    ],

    # ── 血液 ─────────────────────────────────────────────────────────────────
    "Anemia": [
        r"贫血",
        r"缺铁性贫血",
        r"慢性病贫血",
        r"血红蛋白降低",
    ],

    # ── 肾脏 ─────────────────────────────────────────────────────────────────
    "Renal insufficiency": [
        r"肾功能不全",
        r"慢性肾病",
        r"肾功能衰竭",
        r"肾衰",
        r"肾小球肾炎",
    ],
    "Renal cyst/Nephropathy": [
        r"肾囊肿",
        r"单纯性肾囊肿",
        r"后天性肾囊肿",
        r"肾囊性病变",
        r"肾占位",
        r"多囊肾",
    ],

    # ── 神经/精神 ────────────────────────────────────────────────────────────
    "Neurological disorder": [
        r"周围神经病",
        r"神经病变",
        r"多发性神经炎",
        r"腕管综合征",
        r"脑萎缩",
        r"认知障碍",
        r"老年性痴呆",
    ],
    # ★ v5新增：心理/睡眠障碍
    "Psychological/Sleep disorder": [
        r"焦虑状态",
        r"焦虑症",
        r"抑郁状态",
        r"抑郁症",
        r"睡眠障碍",
        r"非器质性睡眠障碍",
        r"失眠",
        r"睡眠[紊乱障碍问题]",
    ],

    # ── 肿瘤 ─────────────────────────────────────────────────────────────────
    # Bug1修复：键名"血液系统肿瘤"，补充白血病/骨髓瘤
    "Hematologic malignancy": [
        r"淋巴瘤",
        r"非霍奇金淋巴瘤",
        r"霍奇金淋巴瘤",
        r"白血病",
        r"多发性骨髓瘤",
        r"骨髓增生异常综合征",
        r"MDS",
    ],
    # Bug1修复：精化正则，避免误匹配
    "Solid malignancy": [
        r"恶性肿瘤",
        r"肺[腺鳞]癌",
        r"乳腺癌",
        r"结直肠癌",
        r"胃癌",
        r"肝细胞癌",
        r"宫颈癌",
        r"甲状腺癌",
        r"肾细胞癌",
        r"前列腺癌",
        r"膀胱癌",
        r"皮肤癌",
        r"恶性黑色素瘤",
        r"肿瘤转移",
        r"癌症",
    ],
    # ★ v5新增：肿瘤标记物异常
    "Abnormal tumor marker": [
        r"CA199升高",
        r"CA125升高",
        r"CEA升高",
        r"AFP升高",
        r"肿瘤标记物升高",
        r"肿瘤标志物升高",
        r"肿瘤标记物异常",
    ],

    # ── 偶然共病对照组 ───────────────────────────────────────────────────────
    "Benign prostatic hyperplasia": [
        r"前列腺增生",
        r"良性前列腺增生",
        r"前列腺肥大",
        r"前列腺增大",
    ],
    "Benign hepatic lesion": [
        r"肝囊肿",
        r"肝血管瘤",
        r"肝脏占位",
        r"肝脏良性占位",
    ],
    "Urolithiasis": [
        r"肾结石",
        r"输尿管结石",
        r"泌尿系结石",
        r"膀胱结石",
        r"尿路结石",
    ],
    "Spinal degenerative disease": [
        r"腰椎间盘突出",
        r"颈椎间盘突出",
        r"椎间盘突出",
        r"腰椎退行性",
        r"颈椎退行性",
        r"脊柱退行性",
        r"腰椎管狭窄",
        r"颈椎病",
    ],
    "Benign gynecological lesion": [
        r"子宫平滑肌瘤",
        r"子宫肌瘤",
        r"乳房结节",
        r"乳腺结节",
        r"乳腺增生",
        r"卵巢囊肿",
        r"子宫内膜息肉",
    ],

    # ── 罕见高价值区（RA特异）★ v6新增 ─────────────────────────────────────
    "Atlantoaxial subluxation": [
        r"寰枢[关节]*脱位",
        r"寰枢椎脱位",
        r"颈椎受累",
        r"颈椎不稳",
        r"C1[\-\s]*C2[^\d]",
        r"寰椎脱位",
        r"齿突受压",
    ],
    "Inflammatory bowel disease": [
        r"克罗恩[病]?",
        r"Crohn",
        r"溃疡性结肠炎",
        r"炎症性肠病",
        r"炎性肠病",
        r"IBD",
    ],
    "Cardiac conduction block": [
        r"房室传导阻滞",
        r"束支传导阻滞",
        r"心室内传导阻滞",
        r"左束支传导阻滞",
        r"右束支传导阻滞",
        r"完全性传导阻滞",
        r"传导阻滞",
    ],
    "Sinusitis": [
        r"鼻窦炎",
        r"慢性鼻窦炎",
        r"急性鼻窦炎",
        r"上颌窦炎",
        r"额窦炎",
        r"筛窦炎",
    ],
}


# ── DISEASE_CATEGORY：共病大类归组（与 RA1-v6 完全一致）────────────────────
DISEASE_CATEGORY = {
    "Bronchiectasis": "Respiratory system", "Interstitial lung disease": "Respiratory system",
    "Chronic obstructive pulmonary disease": "Respiratory system", "Chronic bronchitis": "Respiratory system",
    "Pulmonary infection": "Respiratory system", "Pleural disease": "Respiratory system",
    "Respiratory failure": "Respiratory system", "Pulmonary arterial hypertension": "Respiratory system",
    "Pulmonary nodule/space-occupying lesion": "Respiratory system", "Emphysema": "Respiratory system",
    "Pulmonary tuberculosis": "Infection",
    "Hypertension": "Cardiovascular system", "Coronary heart disease": "Cardiovascular system",
    "Heart failure": "Cardiovascular system", "Arrhythmia": "Cardiovascular system",
    "Valvular heart disease": "Cardiovascular system", "Cerebrovascular disease": "Cardiovascular system",
    "Arteriosclerosis": "Cardiovascular system", "Venous thromboembolism": "Cardiovascular system",
    "Coagulopathy": "Cardiovascular system",
    "Dyslipidemia": "Metabolic/Endocrine", "Diabetes mellitus": "Metabolic/Endocrine",
    "Hyperuricemia": "Metabolic/Endocrine", "Thyroid disorder": "Metabolic/Endocrine",
    "Hyperhomocysteinemia": "Metabolic/Endocrine",
    "Hypoalbuminemia/Malnutrition": "Nutritional/Wasting",
    "Electrolyte imbalance": "Nutritional/Wasting", "Anemia": "Nutritional/Wasting",
    "Non-pulmonary infection": "Infection",
    "Sjögren's syndrome": "Rheumatic/Immunological", "Other rheumatic diseases": "Rheumatic/Immunological",
    "Gastritis/Peptic ulcer": "Gastrointestinal system", "Gallbladder disease": "Gastrointestinal system",
    "Liver disease": "Gastrointestinal system",
    "Renal insufficiency": "Renal system", "Renal cyst/Nephropathy": "Renal system",
    "Osteoporosis": "Musculoskeletal system", "Osteoarthritis": "Musculoskeletal system",
    "Neurological disorder": "Nervous system/Psychiatry", "Psychological/Sleep disorder": "Nervous system/Psychiatry",
    "Hematologic malignancy": "Malignancy", "Solid malignancy": "Malignancy",
    "Abnormal tumor marker": "Malignancy",
    # 偶然共病对照组
    "Benign prostatic hyperplasia": "Incidental comorbidity (Control group)",
    "Benign hepatic lesion": "Incidental comorbidity (Control group)",
    "Urolithiasis": "Incidental comorbidity (Control group)",
    "Spinal degenerative disease": "Incidental comorbidity (Control group)",
    "Benign gynecological lesion": "Incidental comorbidity (Control group)",
    # 罕见高价值区
    "Atlantoaxial subluxation": "Rare high-value (RA-specific)",
    "Inflammatory bowel disease": "Rare high-value (RA-specific)",
    "Cardiac conduction block": "Rare high-value (RA-specific)",
    "Sinusitis": "Rare high-value (RA-specific)",
}


# ── TUMOR_SUBMAP：肿瘤精细化子分类词典（v6新增，与 RA1-v7 完全一致）───────
# 用于模块15：各子类患病率 × 性别 × 年龄组交叉统计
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
    "Hematologic malignancy subtype": [
        r"淋巴瘤", r"非霍奇金淋巴瘤", r"霍奇金淋巴瘤",
        r"白血病", r"急性白血病", r"慢性白血病",
        r"多发性骨髓瘤", r"骨髓增生异常综合征", r"MDS",
    ],
    "Urological malignancy": [
        r"肾癌", r"肾细胞癌", r"肾盂癌",
        r"膀胱癌", r"膀胱恶性肿瘤",
        r"前列腺癌", r"前列腺恶性肿瘤",
    ],
}


# ── 分析用共病分组（v5同步扩充）──────────────────────────────────────────────
# 心血管：新增"凝血功能异常""心脏传导阻滞"
CV_DISEASES = [
    "Coronary heart disease", "Heart failure", "Arrhythmia", "Valvular heart disease",
    "Hypertension", "Cerebrovascular disease", "Arteriosclerosis", "Dyslipidemia", "Venous thromboembolism",
    "Coagulopathy",       # ★ v5新增
    "Cardiac conduction block",       # ★ v6新增（罕见高价值区心脏相关）
]

# 呼吸系统：新增"慢性支气管炎""肺气肿"
RESP_DISEASES = [
    "Interstitial lung disease", "Bronchiectasis", "Chronic obstructive pulmonary disease",
    "Pulmonary infection", "Pleural disease", "Respiratory failure",
    "Pulmonary arterial hypertension", "Pulmonary nodule/space-occupying lesion",
    "Chronic bronchitis",       # ★ v5新增
    "Emphysema",             # ★ v5新增
]

# 重点分析疾病：全面覆盖52个共病（含v5/v6新增）
KEY_DISEASES = [
    # 原有核心共病
    "Bronchiectasis", "Interstitial lung disease", "Osteoporosis", "Sjögren's syndrome",
    "Coronary heart disease", "Hypertension", "Cerebrovascular disease", "Heart failure",
    "Diabetes mellitus", "Pulmonary infection", "Chronic obstructive pulmonary disease",
    "Hypoalbuminemia/Malnutrition", "Electrolyte imbalance",
    "Pulmonary nodule/space-occupying lesion", "Renal cyst/Nephropathy", "Anemia",
    "Hematologic malignancy", "Solid malignancy",
    # ★ v5新增（RA相关）
    "Chronic bronchitis", "Emphysema",
    "Coagulopathy", "Hyperhomocysteinemia",
    "Psychological/Sleep disorder", "Abnormal tumor marker",
    # ★ v5新增（偶然共病对照组）
    "Benign prostatic hyperplasia", "Benign hepatic lesion", "Urolithiasis",
    "Spinal degenerative disease", "Benign gynecological lesion",
    # ★ v6新增（罕见高价值区）
    "Atlantoaxial subluxation", "Inflammatory bowel disease", "Cardiac conduction block", "Sinusitis",
]


# ══════════════════════════════════════════════════════════════════════════════
# 3  共病提取函数
# ══════════════════════════════════════════════════════════════════════════════

def extract_comorbidities(text):
    if not isinstance(text, str):
        return {}
    terms = [t.strip() for t in re.split(r"[,，；;\n]", text) if t.strip()]
    hits  = {}
    for disease, patterns in ICD10_MAP.items():
        matched = []
        for term in terms:
            for pat in patterns:
                if re.search(pat, term, re.IGNORECASE):
                    matched.append(term)
                    break
        if matched:
            hits[disease] = matched
    return hits


# ══════════════════════════════════════════════════════════════════════════════
# 4  置疑1修订：全病程共病汇总（Cumulative Comorbidities）
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("【Revision Query 1】 Cumulative Comorbidities Analysis")
print("  Strategy: Aggregated across all admissions per patient (binary indicator = 1 if present in any admission)")
print()

df_sorted = df.sort_values(["住院号", "admission_date"]).copy()

print("  Extracting comorbidities row-by-row...")
comorbidity_records = df_sorted["出院诊断"].apply(extract_comorbidities)

for disease in ICD10_MAP:
    df_sorted[disease] = comorbidity_records.apply(
        lambda r, d=disease: 1 if d in r else 0
    )

# 按住院号做 OR 汇总（任意一次出现 = 1）
agg_dict = {col: "max" for col in ICD10_MAP.keys()}
df_cumulative = (
    df_sorted
    .groupby("住院号")
    .agg(agg_dict)
    .reset_index()
)

print(f"  Cumulative aggregation complete: N = {len(df_cumulative):,} patients")
print(f"  Comorbidity categories: {len(ICD10_MAP) - 1} (excluding RA itself)")


# ══════════════════════════════════════════════════════════════════════════════
# 5  置疑2修订：年龄基准 → RA首诊时年龄
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("【Revision Query 2】 Baseline Age Setting → Age at First RA Diagnosis")
print()

df_ra_first = (
    df_sorted[df_sorted["Rheumatoid arthritis"] == 1]
    .sort_values("admission_date")
    .drop_duplicates(subset="住院号", keep="first")
    [["住院号", "年龄", "性别", "住址", "admission_date", "科室"]]
    .rename(columns={"年龄": "baseline_age", "admission_date": "ra_first_diag_date", "性别": "gender", "住址": "address", "科室": "department", "住院号": "patient_id"})
)

print(f"  Successfully extracted first RA diagnosis records: N = {len(df_ra_first):,} patients")

df_person = df_cumulative.rename(columns={"住院号": "patient_id"}).merge(df_ra_first, on="patient_id", how="inner")
print(f"  Final Analysis Cohort: N = {len(df_person):,} (patients with RA diagnosis and baseline age)")


# ══════════════════════════════════════════════════════════════════════════════
# 6  RA队列基础统计
# ══════════════════════════════════════════════════════════════════════════════

disease_cols = [d for d in ICD10_MAP if d != "Rheumatoid arthritis"]

df_ra = df_person[df_person["Rheumatoid arthritis"] == 1].copy()

df_ra["comorbidity_count"]  = df_ra[disease_cols].sum(axis=1)
df_ra["cv_risk_score"]       = df_ra[CV_DISEASES].sum(axis=1)
df_ra["resp_risk_score"]     = df_ra[RESP_DISEASES].sum(axis=1)

# ★ 关键修订：年龄分层使用「基准年龄」（RA首诊时）
bins   = [0, 39, 49, 59, 69, 79, 120]
labels = ["≤39 years", "40–49 years", "50–59 years", "60–69 years", "70–79 years", "≥80 years"]
df_ra["age_group"] = pd.cut(df_ra["baseline_age"], bins=bins, labels=labels, right=True)

N_ra = len(df_ra)
N_f  = (df_ra["gender"] == "女").sum()
N_m  = (df_ra["gender"] == "男").sum()

print(f"\n{'='*60}")
print(f"【RA Patient Cohort Baseline Characteristics (Age at First RA Diagnosis)】")
print(f"  Total Patients: {N_ra}  Female: {N_f} ({N_f/N_ra*100:.1f}%)  Male: {N_m} ({N_m/N_ra*100:.1f}%)")
print(f"\n  Baseline Age Statistics:")
print(f"    Mean: {df_ra['baseline_age'].mean():.1f} years")
print(f"    Median: {df_ra['baseline_age'].median():.0f} years")
print(f"    Range: {df_ra['baseline_age'].min()}–{df_ra['baseline_age'].max()} years")
print(f"\n  Age Group Distribution (Baseline Age):")
age_dist = df_ra["age_group"].value_counts().sort_index()
for grp, cnt in age_dist.items():
    print(f"    {grp}: N = {cnt} ({cnt/N_ra*100:.1f}%)")


# ══════════════════════════════════════════════════════════════════════════════
# 7  性别差异分析（χ² 检验）
#    ★ 包含 v5/v6 新增共病 + 干燥综合征 Qin B 2015 引文注释
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【Gender Disparity Analysis】 (Chi-square test, * p<0.05  ** p<0.01  *** p<0.001)")
print(f"{'Comorbidity':<40} {'Female (%)':>10} {'Male (%)':>10} {'OR':>8} {'p-value':>10} {'Sig.':>6} {'Category'}")
print("-" * 105)

gender_stats = []
for disease in KEY_DISEASES:
    if disease not in df_ra.columns:
        continue
    f_pos  = df_ra[df_ra["gender"] == "女"][disease].sum()
    m_pos  = df_ra[df_ra["gender"] == "男"][disease].sum()
    f_neg  = N_f - f_pos
    m_neg  = N_m - m_pos
    f_rate = f_pos / N_f * 100
    m_rate = m_pos / N_m * 100

    chi2, p, _, _ = stats.chi2_contingency([[f_pos, f_neg], [m_pos, m_neg]])
    or_val = (f_pos / max(f_neg, 1)) / (m_pos / max(m_neg, 1)) if m_pos > 0 else float("nan")
    sig    = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    cat    = DISEASE_CATEGORY.get(disease, "—")

    gender_stats.append({
        "comorbidity": disease, "category": cat,
        "female_rate_pct": round(f_rate, 1),
        "male_rate_pct": round(m_rate, 1),
        "or_female_vs_male": round(or_val, 2),
        "p_value": round(p, 4),
        "significance": sig
    })
    print(f"{disease:<40} {f_rate:>9.1f}% {m_rate:>9.1f}% {or_val:>8.2f} {p:>10.4f} {sig:>6}  {cat}")

gender_df = pd.DataFrame(gender_stats)

# ★ 置疑2修订：补充干燥综合征引文注释
ss_row = gender_df[gender_df["comorbidity"] == "Sjögren's syndrome"]
if not ss_row.empty:
    ss_or  = ss_row["or_female_vs_male"].values[0]
    ss_sig = ss_row["significance"].values[0]
    print(f"\n  【Literature Comparison for Sjögren's Syndrome Gender Disparity】")
    print(f"  Current Cohort OR (Female/Male) = {ss_or}  {ss_sig}")
    print(f"  Reference: Qin B, et al. Epidemiology of primary Sjögren's syndrome:")
    print(f"    a systematic review and meta-analysis.")
    print(f"    Ann Rheum Dis. 2015;74(11):1983-9.")
    print(f"  Reported female-to-male ratio ~ 9:1, supporting the observed gender difference.")

# ★ v5新增：偶然共病对照组性别差异注释
print(f"\n  【Incidental Comorbidities (Control Group) Gender Disparity】")
control_group = ["Benign prostatic hyperplasia", "Benign hepatic lesion", "Urolithiasis", "Spinal degenerative disease", "Benign gynecological lesion"]
for d in control_group:
    row = gender_df[gender_df["comorbidity"] == d]
    if not row.empty:
        print(f"    {d:<30} OR={row['or_female_vs_male'].values[0]:.2f}  {row['significance'].values[0] or 'ns'}")

# ★ v6新增：罕见高价值区性别差异
print(f"\n  【Rare High-value RA-specific Comorbidities Gender Disparity】")
rare_group = ["Atlantoaxial subluxation", "Inflammatory bowel disease", "Cardiac conduction block", "Sinusitis"]
for d in rare_group:
    row = gender_df[gender_df["comorbidity"] == d]
    if not row.empty:
        n_total = int(df_ra[d].sum())
        print(f"    {d:<30} N={n_total:<4} OR={row['or_female_vs_male'].values[0]:.2f}  {row['significance'].values[0] or 'ns'}")
    else:
        n_total = int(df_ra[d].sum()) if d in df_ra.columns else 0
        print(f"    {d:<30} N={n_total:<4} (Not included in KEY_DISEASES analysis)")


# ══════════════════════════════════════════════════════════════════════════════
# 8  年龄分层共病检出率（基于RA首诊时年龄）
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【Age-Stratified Comorbidity Prevalence (%) — Based on Age at First RA Diagnosis】")

age_groups = df_ra.groupby("age_group", observed=True)
age_counts  = age_groups.size().rename("N")

age_rates = pd.DataFrame(index=labels)
for disease in KEY_DISEASES:
    if disease not in df_ra.columns:
        continue
    rates = age_groups[disease].mean() * 100
    age_rates[disease] = rates.round(1)

age_rates.insert(0, "N", age_counts)
print(age_rates.to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 8-B  ★ 保留（置疑1）：女性骨质疏松年龄分层亚组分析
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【★ Female Osteoporosis Age-Stratified Subgroup Analysis (Query 1 Response)】")
print("  Objective: Differentiating RA-mediated primary bone loss (<50 years, premenopausal) vs. postmenopausal bone loss (≥50 years)")
print("  Menopause cutoff: 50 years (Median natural menopausal age in Chinese women)")
print()

# ── 局部重新分层（仅用于本模块，不覆盖全局年龄组）────────────────────────────
MENO_BINS   = [0, 49, 59, 69, 120]
MENO_LABELS = ["<50 years", "50–59 years", "60–69 years", "≥70 years"]

df_ra["menopause_age_group"] = pd.cut(
    df_ra["baseline_age"],
    bins=MENO_BINS,
    labels=MENO_LABELS,
    right=True,
)

df_f = df_ra[df_ra["gender"] == "女"].copy()
df_m = df_ra[df_ra["gender"] == "男"].copy()

op_table_rows = []
print(f"  {'Age Group':<15} {'Female N':>10} {'Female (%)':>12} "
      f"{'Male N':>10} {'Male (%)':>12} {'OR (F/M)':>10} "
      f"{'p-value':>10} {'Sig.':>6} {'Clinical Interpretation'}")
print("  " + "-" * 115)

for g in MENO_LABELS:
    f_g   = df_f[df_f["menopause_age_group"] == g]
    m_g   = df_m[df_m["menopause_age_group"] == g]
    nf    = len(f_g);  nm    = len(m_g)
    f_pos = int(f_g["Osteoporosis"].sum())
    m_pos = int(m_g["Osteoporosis"].sum())
    f_neg = nf - f_pos;  m_neg = nm - m_pos
    f_rate = f_pos / nf * 100 if nf > 0 else 0.0
    m_rate = m_pos / nm * 100 if nm > 0 else 0.0

    # Haldane-Anscombe 连续性校正 OR（防止零格）
    or_val = ((f_pos + 0.5) / (f_neg + 0.5)) / ((m_pos + 0.5) / (m_neg + 0.5))

    contingency = [[f_pos, f_neg], [m_pos, m_neg]]
    min_cell    = min(f_pos, f_neg, m_pos, m_neg)
    if min_cell < 5:
        from scipy.stats import fisher_exact
        _, p_val  = fisher_exact(contingency)
        test_name = "Fisher"
    else:
        chi2_val, p_val, _, _ = stats.chi2_contingency(contingency)
        test_name = "χ²"

    sig = ("***" if p_val < 0.001 else
           "**"  if p_val < 0.01  else
           "*"   if p_val < 0.05  else "ns")

    # 临床解读：以 50岁 为绝经分界
    if g == "<50 years":
        interp = (
            "Premenopausal female significantly elevated -> RA/GC-mediated bone loss" if p_val < 0.05
            else "No significant difference -> Absence of additional RA bone injury signal premenopause"
        )
    elif g == "50–59 years":
        interp = "Perimenopause/early menopause superimposed with RA chronic inflammation"
    else:
        interp = "Postmenopausal long-term bone loss + RA chronic inflammation superposition"

    op_table_rows.append({
        "age_group":              g,
        "female_count":           nf,
        "female_rate_pct":        round(f_rate, 1),
        "male_count":             nm,
        "male_rate_pct":          round(m_rate, 1),
        "or_female_vs_male":      round(or_val, 2),
        "p_value":                round(p_val, 4),
        "significance":           sig,
        "statistical_method":     test_name,
        "clinical_interpretation": interp,
    })
    print(f"  {g:<15} {nf:>10}  {f_rate:>10.1f}%  {nm:>10}  {m_rate:>10.1f}%  "
          f"{or_val:>9.2f}  {p_val:>9.4f}  {sig:>5}  {interp}")

op_subgroup_df = pd.DataFrame(op_table_rows)

# ── 整体汇总 ─────────────────────────────────────────────────────────────────
f_all_pos  = int(df_f["Osteoporosis"].sum())
m_all_pos  = int(df_m["Osteoporosis"].sum())
f_all_rate = f_all_pos / len(df_f) * 100
m_all_rate = m_all_pos / len(df_m) * 100
chi2_all, p_all, _, _ = stats.chi2_contingency(
    [[f_all_pos, len(df_f) - f_all_pos],
     [m_all_pos, len(df_m) - m_all_pos]]
)
sig_all = ("***" if p_all < 0.001 else
           "**"  if p_all < 0.01  else
           "*"   if p_all < 0.05  else "ns")
print(f"\n  Overall: Female {f_all_rate:.1f}%  Male {m_all_rate:.1f}%  "
      f"χ² p={p_all:.4f} {sig_all}")

# ── <50岁（绝经前）专项解读 ──────────────────────────────────────────────────
row_lt50 = op_subgroup_df[op_subgroup_df["age_group"] == "<50 years"].iloc[0]
print(f"\n  【<50 Years Subgroup Interpretation (Premenopausal)】")
print(f"    Female prevalence {row_lt50['female_rate_pct']:.1f}% vs Male {row_lt50['male_rate_pct']:.1f}%  "
      f"OR={row_lt50['or_female_vs_male']:.2f}  {row_lt50['significance']}")
if row_lt50["significance"] != "ns":
    print(f"    -> Significantly higher prevalence in premenopausal females, suggesting RA disease activity and GC exposure as key drivers.")
else:
    print(f"    -> No significant difference in <50 group, premenopausal estrogen protective effect persists.")

# =============================================================================
# Figure 5：骨质疏松女性年龄分层分组条形图（绝经分界=50岁）
# =============================================================================
fig5, ax5 = plt.subplots(figsize=(6, 3), dpi=400)
x          = np.arange(len(MENO_LABELS))
width      = 0.40
colors_sex = {"女": "#C0392B", "男": "#2980B9"}

bars_f = ax5.bar(x - width / 2,
                 [r["female_rate_pct"] for r in op_table_rows],
                 width, label="Female", color=colors_sex["女"], alpha=0.82)
bars_m = ax5.bar(x + width / 2,
                 [r["male_rate_pct"] for r in op_table_rows],
                 width, label="Male", color=colors_sex["男"], alpha=0.82)

for bar, color in [(bars_f, colors_sex["女"]), (bars_m, colors_sex["男"])]:
    for b in bar:
        h = b.get_height()
        ax5.text(b.get_x() + b.get_width() / 2, h + 0.5,
                 f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, color=color)

y_max = max([r["female_rate_pct"] for r in op_table_rows] +
            [r["male_rate_pct"] for r in op_table_rows])

for i, row in enumerate(op_table_rows):
    sig_label = row["significance"]
    if sig_label != "ns":
        y_sig = max(row["female_rate_pct"], row["male_rate_pct"]) + 5.5
        ax5.text(x[i], y_sig, sig_label,
                 ha="center", va="bottom", fontsize=12,
                 color="#333333", fontweight="bold")
        ax5.plot([x[i] - width / 2, x[i] + width / 2],
                 [y_sig - 0.7, y_sig - 0.7],
                 color="#333333", linewidth=1)

ax5.set_xticks(x)
ax5.set_xticklabels(
    [f"{row['age_group']}\nFemale N={row['female_count']} Male N={row['male_count']}"
     for row in op_table_rows],
    fontsize=9,
)
ax5.set_ylabel("Osteoporosis Prevalence (%)", fontsize=10)
ax5.set_xlabel("Age Group at Baseline (Menopause Threshold = 50 Years)", fontsize=10)
ax5.set_ylim(0, y_max + 10)
ax5.legend(fontsize=9, frameon=False)
ax5.spines["top"].set_visible(False)
ax5.spines["right"].set_visible(False)

lt50_note = (
    f"<50 years (Premenopausal)\n"
    f"Female {row_lt50['female_rate_pct']:.1f}% vs Male {row_lt50['male_rate_pct']:.1f}%\n"
    f"OR={row_lt50['or_female_vs_male']:.2f} {row_lt50['significance']}\n"
    f"\nRA/GC-mediated bone loss\n(Non-estrogenic driver)"
)
ax5.annotate(
    lt50_note,
    xy=(x[0],
        max(op_table_rows[0]["female_rate_pct"],
            op_table_rows[0]["male_rate_pct"]) + 7),
    fontsize=7.5, color="#000000", ha='center',
    bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9F0", ec="#888888", alpha=0.92),
)

ax5.set_title(
    "Osteoporosis Prevalence: Age-Stratified Subgroup Analysis in Females\n"
    "(Menopausal Threshold at 50 Years: RA-driven vs Postmenopausal Bone Loss)",
    fontsize=11, fontweight="bold", loc="center", pad=10,
)

for spine_name in ['top', 'right']:
    ax5.spines[spine_name].set_visible(True)
    ax5.spines[spine_name].set_edgecolor("#888888")
    ax5.spines[spine_name].set_linewidth(0.8)
    
plt.tight_layout()
fig5_path = "output_figure/RA2_Figure5_Osteoporosis_Female_Age_Stratification_v7.png"
plt.savefig(fig5_path, dpi=400, bbox_inches="tight",
            facecolor="white", edgecolor="none")
plt.show()
print(f"✅ Figure saved: {fig5_path}")

# ══════════════════════════════════════════════════════════════════════════════
# 9  年龄趋势检验（Spearman相关）
# =============================================================================

print(f"\nAge Trend Test (Spearman Correlation, Based on Age at First RA Diagnosis)")

AGE_RANK = {g: i + 1 for i, g in enumerate(labels)}   # {"≤39 years":1, …, "≥80 years":6}
df_ra["age_group_numeric"] = df_ra["age_group"].map(AGE_RANK)

AGE_RANKS_LIST = list(range(1, len(labels) + 1))       # [1, 2, 3, 4, 5, 6]

header_ages = "  ".join(f"{g:>12}" for g in labels)
print(f"{'Comorbidity':<40} {header_ages}  {'Spearman ρ':>10} {'p-value':>10} {'Trend':>10} {'Category'}")
print("-" * 140)

trend_stats = []

for disease in KEY_DISEASES:
    if disease not in df_ra.columns:
        continue

    rates_by_age = [
        age_rates.loc[g, disease]
        if (g in age_rates.index and disease in age_rates.columns)
        else 0.0
        for g in labels
    ]

    rho, p = stats.spearmanr(AGE_RANKS_LIST, rates_by_age)

    trend = (
        "Increasing" if (rho >  0.5 and p < 0.05) else
        "Decreasing" if (rho < -0.5 and p < 0.05) else
        "Stable"
    )
    cat = DISEASE_CATEGORY.get(disease, "—")

    trend_stats.append({
        "comorbidity":     disease,
        "category":        cat,
        "trend":           trend,
        "spearman_rho":    round(rho, 3),
        "p_value":         round(p, 4),
        **{f"{g}_rate_pct": round(r, 1) for g, r in zip(labels, rates_by_age)},
    })

    rates_str = "  ".join(f"{r:>11.1f}%" for r in rates_by_age)
    print(f"{disease:<40} {rates_str}  {rho:>10.3f} {p:>10.4f}  {trend:>10}  [{cat}]")

trend_df = pd.DataFrame(trend_stats)

_rising = trend_df[trend_df["trend"] == "Increasing"].sort_values("spearman_rho", ascending=False)
_falling = trend_df[trend_df["trend"] == "Decreasing"]

print(f"\n  【Section 3.3 Trend Summary】")
print(f"  Increasing prevalence with age (ρ > 0.5, p < 0.05): {len(_rising)} comorbidities")
for _, r in _rising.head(5).iterrows():
    print(f"    {r['comorbidity']:<35} ρ = {r['spearman_rho']:.3f}")
if len(_falling) > 0:
    print(f"  Decreasing prevalence with age: {len(_falling)} comorbidities")

print(f"\n{'='*60}")
print("【Cardiovascular vs. Respiratory Risk Score: Age x Gender Crosstab】")
print(f"(CV Score Range: 0–{len(CV_DISEASES)}, Resp Score Range: 0–{len(RESP_DISEASES)})\n")

pivot_cv = df_ra.pivot_table(
    values="cv_risk_score", index="age_group", columns="gender",
    aggfunc="mean", observed=True
).round(2)

pivot_resp = df_ra.pivot_table(
    values="resp_risk_score", index="age_group", columns="gender",
    aggfunc="mean", observed=True
).round(2)

print("Cardiovascular Risk Score (Mean):")
print(pivot_cv.to_string())
print("\nRespiratory Risk Score (Mean):")
print(pivot_resp.to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 10-B  ★ 保留（置疑4）：心力衰竭（HF）心血管簇深度分析
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【★ Heart Failure (HF) Cardiovascular Cluster In-depth Analysis】")
print()

hf_mask   = df_ra["Heart failure"] == 1
df_hf     = df_ra[hf_mask]
n_hf      = len(df_hf)
n_hf_f    = (df_hf["gender"] == "女").sum()
n_hf_m    = (df_hf["gender"] == "男").sum()
hf_rate_f = df_ra[df_ra["gender"] == "女"]["Heart failure"].mean() * 100
hf_rate_m = df_ra[df_ra["gender"] == "男"]["Heart failure"].mean() * 100

print(f"  HF Total Patients: {n_hf}  Female: {n_hf_f} ({hf_rate_f:.1f}%)  Male: {n_hf_m} ({hf_rate_m:.1f}%)")

hf_cv_companions = [
    "Hypertension", "Coronary heart disease", "Arteriosclerosis", "Cerebrovascular disease",
    "Arrhythmia", "Valvular heart disease", "Diabetes mellitus", "Dyslipidemia",
    "Coagulopathy",
    "Cardiac conduction block",
]

print(f"\n  Conditional Probability P(X | HF) of Cardiovascular/Metabolic Comorbidities:")
print(f"  {'Comorbidity':<35} {'Prevalence in HF (%)':>22} {'Cohort Baseline (%)':>20} {'Excess Risk (pp)':>18} {'Clinical Relevance'}")
print("  " + "-" * 115)

hf_cond_rows = []
for d in hf_cv_companions:
    if d not in df_ra.columns:
        continue
    hf_rate_d   = df_hf[d].mean() * 100
    base_rate_d = df_ra[d].mean() * 100
    excess      = hf_rate_d - base_rate_d
    note_map = {
        "Hypertension":             "Primary driver (chronic hypertension -> ventricular remodeling)",
        "Coronary heart disease":   "Ischemic cardiomyopathy driver",
        "Arteriosclerosis":         "Upstream vascular pathology",
        "Coagulopathy":             "Hypercoagulable state & thrombosis risk",
        "Cardiac conduction block": "RA cardiac conduction system involvement",
    }
    note = note_map.get(d, "")
    hf_cond_rows.append({
        "comorbidity": d,
        "prevalence_in_hf_pct": round(hf_rate_d, 1),
        "cohort_baseline_pct":  round(base_rate_d, 1),
        "excess_risk_pp":      round(excess, 1),
        "clinical_relevance":  note
    })
    print(f"  {d:<35} {hf_rate_d:>20.1f}%  {base_rate_d:>18.1f}%  "
          f"{excess:>+16.1f}pp  {note}")

hf_cond_df = pd.DataFrame(hf_cond_rows)


# ══════════════════════════════════════════════════════════════════════════════
# 11  支气管扩张专项：性别×年龄联合分析
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【Bronchiectasis Special Focus: Gender x Age Combined Analysis】")

bx_cross = df_ra.pivot_table(
    values="Bronchiectasis", index="age_group", columns="gender",
    aggfunc=["mean", "sum"], observed=True
)
bx_cross.columns = [f"{a}_{b}" for a, b in bx_cross.columns]

for sex, sex_label in [("女", "Female"), ("男", "Male")]:
    mean_col = f"mean_{sex}"
    sum_col  = f"sum_{sex}"
    if mean_col in bx_cross.columns:
        bx_cross[f"{sex_label}_prevalence_pct"] = (bx_cross[mean_col] * 100).round(1)
    if sum_col in bx_cross.columns:
        bx_cross[f"{sex_label}_count"] = bx_cross[sum_col].astype(int)

display_cols = [c for c in bx_cross.columns if "prevalence" in c or "count" in c]
print(bx_cross[display_cols].to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 12  共病复杂度随年龄增长（ANOVA + 两两比较）
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【Comorbidity Complexity Progression by Age Group】")

complexity = df_ra.groupby("age_group", observed=True)["comorbidity_count"].agg(
    Mean="mean", Median="median", SD="std",
    Min="min", Max="max"
).round(2)
print(complexity.to_string())

groups_data = [df_ra[df_ra["age_group"] == g]["comorbidity_count"].dropna().values for g in labels]

# ANOVA
f_stat, p_anova = stats.f_oneway(*groups_data)
print(f"\nANOVA: F={f_stat:.2f}, p={p_anova:.4f}", "***" if p_anova < 0.001 else "")

# 两两比较（t检验 + Bonferroni校正）
from itertools import combinations

alpha_bonf = 0.05 / len(list(combinations(labels, 2)))
print(f"Pairwise Comparisons (t-test with Bonferroni correction, α={alpha_bonf:.3f}):")
for g1, g2 in combinations(labels, 2):
    a = df_ra[df_ra["age_group"] == g1]["comorbidity_count"]
    b = df_ra[df_ra["age_group"] == g2]["comorbidity_count"]
    t, p = stats.ttest_ind(a, b)
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < alpha_bonf else "ns"))
    print(f"  {g1} vs {g2}: t={t:.2f}, p={p:.4f} {sig}  "
          f"(Mean Diff = {b.mean()-a.mean():.2f})")

# ── Figure 4：共病复杂度箱线图 ──────────────────────────────
fig4, ax4 = plt.subplots(figsize=(5, 3), dpi=400)

bp = ax4.boxplot(groups_data, patch_artist=True, widths=0.5,
                 showfliers=False,
                 medianprops=dict(color="white", linewidth=1))

colors_age = [C_AGE0, C_AGE1, C_AGE2, C_AGE3, C_AGE4, C_AGE5]
for patch, color in zip(bp["boxes"], colors_age):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

for whisker in bp["whiskers"]:
    whisker.set(color="#888780", linewidth=1)
for cap in bp["caps"]:
    cap.set(color="#888780", linewidth=1)

means = [g.mean() for g in groups_data]
ax4.plot(range(1, len(labels)+1), means, "o-", color="#2C2C2A", linewidth=2,
         markersize=5, zorder=5, label="Mean")
for pos, mean in zip(range(1, len(labels)+1), means):
    ax4.text(pos, mean + 1.0, f"{mean:.2f}", ha="center",
             fontsize=9.5, fontweight="bold")

ax4.set_xticks(range(1, len(labels)+1))
ax4.set_xticklabels(
    [f"{g}\n(N={age_counts.get(g, 0)})" for g in labels], fontsize=10
)
ax4.set_ylabel("Comorbidity Count", fontsize=10)
ax4.legend(fontsize=9, frameon=False)

ax4.text(0.65, 0.95,
         f"ANOVA  F={f_stat:.2f}, p={p_anova:.3f}",
         transform=ax4.transAxes, fontsize=10, ha="right", va="top",
         color='#000000',
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#E8E6E0", alpha=0.95))
ax4.set_xlabel("Age Group at Baseline", fontsize=10, color='#000000')
plt.grid(axis='y')
plt.tight_layout()
plt.savefig("output_figure/RA2_Figure4_Comorbidity_Complexity_Boxplot_v7.png", dpi=400, bbox_inches="tight",
            facecolor="white", edgecolor="none")
plt.show()
print("✅ Figure saved: output_figure/RA2_Figure4_Comorbidity_Complexity_Boxplot_v7.png")


# ══════════════════════════════════════════════════════════════════════════════
# 13  ★ v5新增：偶然共病对照组分析
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*80}")
print("【Incidental Comorbidity Control Group Age Trend Analysis】")
print()

control_diseases = [
    "Benign prostatic hyperplasia",
    "Benign hepatic lesion",
    "Urolithiasis",
    "Spinal degenerative disease",
    "Benign gynecological lesion"
]

print(
    f"{'Incidental Comorbidity':<32}"
    f"{'≤39':>8}"
    f"{'40-49':>8}"
    f"{'50-59':>8}"
    f"{'60-69':>8}"
    f"{'70-79':>8}"
    f"{'≥80':>8}"
    f"{'Spearman ρ':>12}"
    f"{'p-value':>10}"
    f"{'Trend':>18}"
)

print("-" * 125)

control_trend_rows = []

for d in control_diseases:

    if d not in df_ra.columns:
        continue

    rates = []

    for g in labels:
        if g in age_rates.index and d in age_rates.columns:
            rates.append(age_rates.loc[g, d])
        else:
            rates.append(0)

    age_order = np.arange(1, len(labels) + 1)

    rho, p = stats.spearmanr(age_order, rates)

    if rho > 0.50 and p < 0.05:
        trend = "Increasing with age"
    elif rho < -0.50 and p < 0.05:
        trend = "Decreasing with age"
    else:
        trend = "No significant trend"

    control_trend_rows.append({
        "incidental_comorbidity": d,
        "spearman_rho":           round(rho, 3),
        "p_value":                round(p, 4),
        "age_trend":              trend
    })

    print(
        f"{d:<32}"
        f"{rates[0]:>7.1f}%"
        f"{rates[1]:>8.1f}%"
        f"{rates[2]:>8.1f}%"
        f"{rates[3]:>8.1f}%"
        f"{rates[4]:>8.1f}%"
        f"{rates[5]:>8.1f}%"
        f"{rho:>12.3f}"
        f"{p:>10.4f}"
        f"{trend:>18}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 14  ★ v6新增：罕见高价值区（RA特异）患者画像
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【Rare High-value RA-specific Comorbidities Patient Profiling】")
print()

rare_diseases = ["Atlantoaxial subluxation", "Inflammatory bowel disease", "Cardiac conduction block", "Sinusitis"]
rare_profile_rows = []

print(f"{'Rare Comorbidity':<30} {'Count':>8} {'Prevalence (%)':>15} {'Female (%)':>12} {'Mean Age':>10} {'≥65 yrs (%)':>12} {'Clinical Relevance'}")
print("-" * 115)

for d in rare_diseases:
    if d not in df_ra.columns:
        continue
    mask   = df_ra[d] == 1
    n      = int(mask.sum())
    rate   = mask.mean() * 100
    if n == 0:
        print(f"{d:<30} {'0':>8} {'0.0':>15}%  — Not detected")
        continue
    sub    = df_ra[mask]
    f_pct  = (sub["gender"] == "女").mean() * 100
    mean_a = sub["baseline_age"].mean()
    old_p  = (sub["baseline_age"] >= 65).mean() * 100
    note_map2 = {
        "Atlantoaxial subluxation":   "Aggressive RA phenotype, spinal cord compression risk",
        "Inflammatory bowel disease": "Shared IMID pathways, systemic immune dysregulation",
        "Cardiac conduction block":   "RA cardiac conduction system inflammatory infiltration",
        "Sinusitis":                  "RA-Sjögren overlap, mucosal involvement",
    }
    note = note_map2.get(d, "")
    rare_profile_rows.append({
        "rare_comorbidity": d, "patient_count": n, "prevalence_pct": round(rate, 2),
        "female_pct": round(f_pct, 1), "mean_age": round(mean_a, 1),
        "age_65_plus_pct": round(old_p, 1), "clinical_relevance": note
    })
    print(f"{d:<30} {n:>8}  {rate:>14.2f}%  {f_pct:>11.1f}%  {mean_a:>9.1f}  {old_p:>11.1f}%  {note}")

rare_profile_df = pd.DataFrame(rare_profile_rows)


# ══════════════════════════════════════════════════════════════════════════════
# 15  ★ v6新增：合并肿瘤专项性别×年龄分析（置疑4一，与 RA1-v7 模块16A 对应）
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【Comorbid Malignancies Special Analysis: Gender x Age Subtype Profiling】")
print()

tumor_sub_agg_rows = {"patient_id": df_sorted["住院号"].tolist()}
for sub_name, patterns in TUMOR_SUBMAP.items():
    tumor_sub_agg_rows[sub_name] = df_sorted["出院诊断"].apply(
        lambda x: int(any(re.search(p, str(x), re.IGNORECASE) for p in patterns))
    )
tumor_sub_df_raw = pd.DataFrame(tumor_sub_agg_rows)

tumor_sub_agg = (
    tumor_sub_df_raw.groupby("patient_id")[list(TUMOR_SUBMAP.keys())].max().reset_index()
)

df_ra_tumor = df_ra.merge(tumor_sub_agg, on="patient_id", how="left")
for sub in TUMOR_SUBMAP.keys():
    df_ra_tumor[sub] = df_ra_tumor[sub].fillna(0).astype(int)

n_ra_t = len(df_ra_tumor)

# ── 15A  各子类总患病率 × 年龄组 ─────────────────────────────────────────────
print("【15A】Malignancy Subtype Prevalence x Age Group")
print(f"  {'Subtype':<32} {'Overall (%)':>12}", end="")
for g in labels:
    print(f"  {g:>12}", end="")
print()
print("  " + "-" * 115)

tumor_15a_rows = []
for sub in TUMOR_SUBMAP.keys():
    total_rate = df_ra_tumor[sub].mean() * 100
    row_d = {"subtype": sub, "overall_prevalence_pct": round(total_rate, 2)}
    print(f"  {sub:<32} {total_rate:>11.2f}%", end="")
    for g in labels:
        g_mask = df_ra_tumor["age_group"] == g
        r_g    = df_ra_tumor.loc[g_mask, sub].mean() * 100
        row_d[f"{g}_pct"] = round(r_g, 2)
        print(f"  {r_g:>11.2f}%", end="")
    print()
    tumor_15a_rows.append(row_d)

tumor_15a_df = pd.DataFrame(tumor_15a_rows)

# ── 15B  各子类性别差异（χ²/Fisher + OR）────────────────────────────────────
print("\n【15B】Malignancy Subtype Gender Disparity (Chi-Square/Fisher's Exact Test)")
print(f"  {'Subtype':<32} {'Female (%)':>12} {'Male (%)':>12} {'OR (F/M)':>12} {'p-value':>10} {'Sig.'}")
print("  " + "-" * 95)

tumor_15b_rows = []
for sub in TUMOR_SUBMAP.keys():
    f_pos  = int(df_ra_tumor[df_ra_tumor["gender"] == "女"][sub].sum())
    m_pos  = int(df_ra_tumor[df_ra_tumor["gender"] == "男"][sub].sum())
    nf_t   = (df_ra_tumor["gender"] == "女").sum()
    nm_t   = (df_ra_tumor["gender"] == "男").sum()
    f_neg  = nf_t - f_pos;  m_neg = nm_t - m_pos
    f_rate = f_pos / nf_t * 100;  m_rate = m_pos / nm_t * 100

    or_val = ((f_pos + 0.5) / (f_neg + 0.5)) / ((m_pos + 0.5) / (m_neg + 0.5))
    ct     = [[f_pos, f_neg], [m_pos, m_neg]]
    if min(f_pos, f_neg, m_pos, m_neg) < 5:
        from scipy.stats import fisher_exact
        _, p_val = fisher_exact(ct)
        meth = "Fisher"
    else:
        _, p_val, _, _ = stats.chi2_contingency(ct)
        meth = "χ²"
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))

    if sub == "Female-specific malignancy":
        note = "(Female only, OR not applicable)"
        print(f"  {sub:<32} {f_rate:>11.2f}%  {'N/A':>12}   {'—':>12}  {'—':>10}  {note}")
    else:
        print(f"  {sub:<32} {f_rate:>11.2f}% {m_rate:>11.2f}% {or_val:>12.2f} {p_val:>10.4f}  {sig} ({meth})")

    tumor_15b_rows.append({
        "subtype": sub, "female_prevalence_pct": round(f_rate, 2), "male_prevalence_pct": round(m_rate, 2),
        "or_female_vs_male": round(or_val, 2) if sub != "Female-specific malignancy" else "—",
        "p_value": round(p_val, 4), "significance": sig, "statistical_method": meth
    })

tumor_15b_df = pd.DataFrame(tumor_15b_rows)

# ── 15C  整体肿瘤患者汇总特征 ────────────────────────────────────────────────
print("\n【15C】Overall Malignancy Cohort Characteristics")
any_tumor_mask = (
    (df_ra_tumor["Solid malignancy"] == 1) | (df_ra_tumor["Hematologic malignancy"] == 1)
)
n_any = int(any_tumor_mask.sum())
print(f"  Patients with Any Malignancy: N = {n_any} ({n_any/n_ra_t*100:.1f}%)")
if n_any > 0:
    sub_t = df_ra_tumor[any_tumor_mask]
    print(f"  Female Proportion: {(sub_t['gender']=='女').mean()*100:.1f}%")
    print(f"  Baseline Age: Mean {sub_t['baseline_age'].mean():.1f} years, Median {sub_t['baseline_age'].median():.0f} years")
    print(f"  Age ≥ 65 years Proportion: {(sub_t['baseline_age']>=65).mean()*100:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# 16  ★ v6新增：贫血病因分类挖掘（置疑4二，与 RA1-v7 模块17 对应）
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("【Anemia Etiology Subtype Categorization and Mining】")
print()

anemia_col = "Anemia"

if anemia_col in df_ra.columns and df_ra[anemia_col].sum() > 0:
    anemia_mask = df_ra[anemia_col] == 1
    df_anemia   = df_ra[anemia_mask].copy()
    n_anemia    = int(anemia_mask.sum())

    visit_count_map = df.groupby("住院号").size().rename("admission_count")
    df_ra = df_ra.join(visit_count_map, on="patient_id", how="left")
    df_ra["admission_count"] = df_ra["admission_count"].fillna(1).astype(int)
    visit_median = df_ra["admission_count"].median()

    print(f"  Anemia Total Patients: N = {n_anemia} ({n_anemia/N_ra*100:.1f}% of RA cohort)")
    print(f"  Median Admissions (Inflammation Proxy): {visit_median:.0f}\n")

    # ── 16A  定义四类病因亚组 ─────────────────────────────────────────────────
    gi_ok = [c for c in ["Gastritis/Peptic ulcer"] if c in df_ra.columns]
    df_ra["anemia_gi_related"] = (
        (df_ra[anemia_col] == 1) & df_ra[gi_ok].any(axis=1)
    ).astype(int) if gi_ok else 0

    nutr_col = "Hypoalbuminemia/Malnutrition"
    df_ra["anemia_nutrition_related"] = (
        (df_ra[anemia_col] == 1) & (df_ra[nutr_col] == 1)
    ).astype(int) if nutr_col in df_ra.columns else 0

    heme_col = "Hematologic malignancy"
    df_ra["anemia_hematologic_related"] = (
        (df_ra[anemia_col] == 1) & (df_ra[heme_col] == 1)
    ).astype(int) if heme_col in df_ra.columns else 0

    df_ra["anemia_acd"] = (
        (df_ra[anemia_col] == 1) &
        (df_ra["anemia_gi_related"] == 0) &
        (df_ra["anemia_nutrition_related"]   == 0) &
        (df_ra["anemia_hematologic_related"] == 0) &
        (df_ra["admission_count"] >= visit_median)
    ).astype(int)

    # ── 16B  条件概率 P(病因 | 贫血) + Lift ─────────────────────────────────
    print("【16B】Conditional Probability P(Etiology Subtype | Anemia) + Lift Score\n")

    etiology_map = {
        "Gastrointestinal hemorrhage/injury": "anemia_gi_related",
        "Malnutrition-related":                "anemia_nutrition_related",
        "Hematologic/Bone marrow involvement": "anemia_hematologic_related",
        "Anemia of chronic disease (ACD)":     "anemia_acd",
    }

    print(f"  {'Etiology Subtype':<40} {'N':>6} {'P(Etiology|Anemia) (%)':>22} {'Baseline (%)':>15} {'Lift':>8}")
    print("  " + "-" * 95)

    etiology_16b_rows = []
    anemia_mask_cur = df_ra[anemia_col] == 1
    df_anemia_cur   = df_ra[anemia_mask_cur]
    n_anemia_cur    = int(anemia_mask_cur.sum())

    for label_e, col_e in etiology_map.items():
        n_e    = int(df_anemia_cur[col_e].sum())
        p_e    = n_e / n_anemia_cur * 100
        base_p = df_ra[col_e].mean() * 100
        lift   = (p_e / base_p) if base_p > 0 else float("nan")
        interp = "Strong association" if lift >= 1.5 else ("Weak association" if lift >= 1.2 else "Background level")
        print(f"  {label_e:<40} {n_e:>6} {p_e:>20.1f}% {base_p:>14.1f}% {lift:>8.2f}x")
        etiology_16b_rows.append({
            "etiology_subtype": label_e, "count": n_e,
            "p_etiology_given_anemia_pct": round(p_e, 1),
            "cohort_baseline_pct": round(base_p, 1),
            "lift_score": round(lift, 3) if not np.isnan(lift) else "—",
            "interpretation": interp
        })

    etiology_16b_df = pd.DataFrame(etiology_16b_rows)

    # ── 16C  性别差异：各病因亚组在女/男中的分布 ──────────────────────────────
    print("\n【16C】Anemia Etiology Subtype Gender Disparity")
    print(f"  {'Etiology Subtype':<40} {'Female (%)':>12} {'Male (%)':>12} {'p-value':>10} {'Sig.'}")
    print("  " + "-" * 80)

    etiology_16c_rows = []
    for label_e, col_e in etiology_map.items():
        f_r = df_ra[df_ra["gender"] == "女"][col_e].mean() * 100
        m_r = df_ra[df_ra["gender"] == "男"][col_e].mean() * 100
        ct  = pd.crosstab(df_ra["gender"], df_ra[col_e])
        if ct.shape == (2, 2):
            _, pv, _, _ = stats.chi2_contingency(ct)
            sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
        else:
            pv, sig = float("nan"), "—"
        print(f"  {label_e:<40} {f_r:>11.1f}% {m_r:>11.1f}% {pv:>9.4f}  {sig}")
        etiology_16c_rows.append({
            "etiology_subtype": label_e,
            "female_prevalence_pct": round(f_r, 1), "male_prevalence_pct": round(m_r, 1),
            "p_value": round(pv, 4) if not np.isnan(pv) else "—", "significance": sig
        })

    etiology_16c_df = pd.DataFrame(etiology_16c_rows)

    # ── 16D  高/低炎症组中病因亚组分布（χ²） ────────────────────────────────
    print("\n【16D】Anemia Etiology Subtype x High/Low Inflammation Strata")
    high_inflam = df_ra["admission_count"] >= visit_median
    print(f"  High Inflammation Definition: Admissions ≥ {visit_median:.0f} (Median)\n")
    print(f"  {'Etiology Subtype':<40} {'High Inflam (%)':>15} {'Low Inflam (%)':>15} {'p-value':>10} {'Sig.'}")
    print("  " + "-" * 85)

    etiology_16d_rows = []
    for label_e, col_e in etiology_map.items():
        hi = df_ra.loc[high_inflam,  col_e].mean() * 100
        lo = df_ra.loc[~high_inflam, col_e].mean() * 100
        ct = pd.crosstab(high_inflam, df_ra[col_e])
        if ct.shape == (2, 2):
            _, pv, _, _ = stats.chi2_contingency(ct)
            sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
        else:
            pv, sig = float("nan"), "—"
        print(f"  {label_e:<40} {hi:>14.1f}% {lo:>14.1f}% {pv:>9.4f}  {sig}")
        etiology_16d_rows.append({
            "etiology_subtype": label_e,
            "high_inflammation_pct": round(hi, 1), "low_inflammation_pct": round(lo, 1),
            "p_value": round(pv, 4) if not np.isnan(pv) else "—", "significance": sig
        })

    etiology_16d_df = pd.DataFrame(etiology_16d_rows)

else:
    etiology_16b_df = pd.DataFrame()
    etiology_16c_df = pd.DataFrame()
    etiology_16d_df = pd.DataFrame()
    tumor_15a_df    = pd.DataFrame()
    tumor_15b_df    = pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════════
# 17  导出结果（v6：在v5基础上新增5个工作表）
# ══════════════════════════════════════════════════════════════════════════════

os.makedirs("output_excel", exist_ok=True)

with pd.ExcelWriter("output_excel/YJY_RA2_demographic_analysis_v8en.xlsx",
                    engine="openpyxl") as w:
    df_ra.to_excel(w, sheet_name="RA_Patient_Full_Matrix_v6", index=False)
    gender_df.to_excel(w, sheet_name="Gender_Disparity_Chi2_v5", index=False)
    age_rates.to_excel(w, sheet_name="Age_Stratified_Prevalence")
    pd.DataFrame(trend_stats).to_excel(w, sheet_name="Age_Trend_Test_v5", index=False)
    pivot_cv.to_excel(w, sheet_name="CV_Risk_Age_Gender")
    pivot_resp.to_excel(w, sheet_name="Resp_Risk_Age_Gender")
    op_subgroup_df.to_excel(w, sheet_name="Osteoporosis_Female_Age_Subgroup", index=False)
    hf_cond_df.to_excel(w, sheet_name="HF_CV_Cluster_Cond_Prob_v5", index=False)
    pd.DataFrame(control_trend_rows).to_excel(
        w, sheet_name="Incidental_Control_Trend_v5", index=False)
    if not rare_profile_df.empty:
        rare_profile_df.to_excel(w, sheet_name="Rare_High_Value_Profiles_v6", index=False)
    cat_df = pd.DataFrame([{"comorbidity": d, "category": c} for d, c in DISEASE_CATEGORY.items()])
    cat_df.to_excel(w, sheet_name="Comorbidity_Category_Mapping_v6", index=False)

    if not tumor_15a_df.empty:
        tumor_15a_df.to_excel(w, sheet_name="15A_Tumor_Subtype_x_Age", index=False)
    if not tumor_15b_df.empty:
        tumor_15b_df.to_excel(w, sheet_name="15B_Tumor_Subtype_Gender", index=False)
    if not etiology_16b_df.empty:
        etiology_16b_df.to_excel(w, sheet_name="16B_Anemia_Etiology_Cond_Prob", index=False)
    if not etiology_16c_df.empty:
        etiology_16c_df.to_excel(w, sheet_name="16C_Anemia_Etiology_Gender", index=False)
    if not etiology_16d_df.empty:
        etiology_16d_df.to_excel(w, sheet_name="16D_Anemia_Etiology_Inflam", index=False)

    anemia_cols_export = ["patient_id", "anemia_gi_related", "anemia_nutrition_related",
                          "anemia_hematologic_related", "anemia_acd"]
    avail_ae = [c for c in anemia_cols_export if c in df_ra.columns]
    if len(avail_ae) > 1:
        df_ra[avail_ae].to_excel(w, sheet_name="16E_Anemia_Subgroup_Matrix", index=False)

df_cumulative.to_excel("output_excel/df_person_cumulation_ra_v8en.xlsx")

print(f"\n✅ Export Complete: output_excel/YJY_RA2_demographic_analysis_v8en.xlsx (17 Worksheets)")