# =============================================================================
# 主题3：RA共病网络与相互影响分析 v6 (英文可视化修订版)
# 方法：
#   1. Apriori 关联规则挖掘 —— 发现哪些共病"成捆出现"
#   2. 共现矩阵 & 条件概率 —— 量化"已有A，更易出现B"
#   3. 共病网络图 —— 可视化共病间连接强度（节点按病理三区着色）
#   4. 支气管扩张专项验证
#   5. Lift 提升度专项排行图（fig6）
#   6. 低蛋白血症伴发共病条件概率图（fig7）
#   7. 病理分区模型（三区）节点标注
#   8. TUMOR_SUBMAP肿瘤子分类词典 + 肿瘤专项条件概率图（fig8）
#   9. 贫血病因亚组Lift图（fig9）
#  10. 营养消耗/肿瘤颜色桶 + DISEASE_CATEGORY同步更新
#  11. ★ 可视化图形中的疾病名称及标签全面转换为英文 (English Visualization)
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

# ── 字体 & 风格 ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.unicode_minus": False,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         300,
})

# ── 疾病及分类英文映射字典 ───────────────────────────────────────────────────
DISEASE_EN_MAP = {
    # 呼吸系统
    "支气管扩张": "Bronchiectasis",
    "间质性肺病": "ILD",
    "慢阻肺": "COPD",
    "肺部感染": "Pulmonary Infection",
    "胸膜病变": "Pleural Disease",
    "呼吸衰竭": "Respiratory Failure",
    "肺动脉高压": "Pulmonary Hypertension",
    "肺结节/肺占位": "Pulmonary Nodule/Mass",
    "肺结核": "Tuberculosis",
    "肺癌": "Lung Cancer",
    # 骨骼肌肉
    "骨质疏松": "Osteoporosis",
    "骨关节病": "Osteoarthritis",
    "寰枢椎脱位": "Atlantoaxial Subluxation",
    # 心血管
    "高血压": "Hypertension",
    "冠心病": "CAD",
    "心力衰竭": "Heart Failure",
    "心律失常": "Arrhythmia",
    "心脏瓣膜病": "Valvular Heart Disease",
    "脑血管病": "Cerebrovascular Disease",
    "动脉硬化": "Arteriosclerosis",
    "静脉血栓": "Venous Thrombosis",
    "心脏传导阻滞": "Heart Block",
    # 代谢/内分泌
    "高血脂": "Hyperlipidemia",
    "糖尿病": "Diabetes Mellitus",
    "高尿酸血症": "Hyperuricemia",
    "甲状腺疾病": "Thyroid Disease",
    "低蛋白血症/营养不良": "Hypoalbuminemia/Malnutrition",
    "电解质紊乱": "Electrolyte Disorder",
    # 感染
    "非肺感染": "Non-pulmonary Infection",
    # 风湿/免疫
    "干燥综合征": "Sjögren's Syndrome",
    "其他风湿病": "Other Rheumatic Diseases",
    "炎性肠病": "IBD",
    "鼻窦炎": "Sinusitis",
    # 消化
    "胃炎_溃疡": "Gastritis/Ulcer",
    "胆囊疾病": "Gallbladder Disease",
    "肝脏疾病": "Liver Disease",
    # 血液
    "贫血": "Anemia",
    # 肾脏
    "肾功能不全": "Renal Insufficiency",
    "肾囊肿/肾病变": "Renal Cyst/Lesion",
    # 神经
    "神经系统": "Neurological Disease",
    # 肿瘤
    "血液系统肿瘤": "Hematological Malignancy",
    "实体恶性肿瘤": "Solid Malignancy",
    # 肿瘤子类
    "呼吸系统肿瘤": "Respiratory Cancer",
    "消化系统肿瘤": "Gastrointestinal Cancer",
    "女性特有肿瘤": "Female Specific Cancer",
    "血液系统肿瘤_子": "Hematological Cancer",
    "泌尿系统肿瘤": "Urological Cancer",
    # 贫血亚组
    "消化道出血/损伤相关": "GI-related",
    "营养不良相关": "Nutritional",
    "血液病/骨髓受累相关": "Hematological",
    "慢性病贫血（ACD）": "ACD",
    # 病理分区
    "炎症区": "Inflammatory Zone",
    "代谢区": "Degenerative Zone",
    "罕见区": "Rare Zone",
    "炎症/系统受累区": "Inflammatory/Systemic Zone",
    "代谢/老龄化区": "Metabolic/Degenerative Zone",
    "罕见高价值区": "Rare High-Value Zone"
}

def translate_str(text):
    """将文本中的中文疾病/分区名称替换为英文"""
    for zh, en in DISEASE_EN_MAP.items():
        text = text.replace(zh, en)
    return text

# ── 配色 ──────────────────────────────────────────────────────────────────────
COLORS = {
    "呼吸":   "#2980B9",
    "骨骼":   "#8E44AD",
    "心血管": "#E74C3C",
    "代谢":   "#E67E22",
    "感染":   "#16A085",
    "风湿":   "#D35400",
    "消化":   "#27AE60",
    "其他":   "#7F8C8D",
    "肿瘤":   "#2C3E50",
    "营养消耗": "#F39C12",
    "炎症区": "#C0392B",
    "代谢区": "#2471A3",
    "罕见区": "#1E8449",
}

# =============================================================================
# 0. 数据加载
# =============================================================================
df_person_ra = pd.read_excel("output_excel/df_person_cumulation_ra.xlsx")
print(f"加载记录：{len(df_person_ra)} 人")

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
                        print(f"  ✅ 贫血病因亚组列已从 {_ae_path}[{_sheet_name}] 合并")
                        break
        if _anemia_etiology_loaded:
            break
    except Exception:
        pass

if not _anemia_etiology_loaded:
    print("  ℹ️  未找到贫血病因亚组宽表，图9将基于实时共病簇逻辑计算。")

# =============================================================================
# 1. ICD-10 共病提取
# =============================================================================
ICD10_MAP = {
    "类风湿关节炎": [r"类风湿[性]?关节炎", r"血清反应[阳阴]性[的]?类风湿"],
    "支气管扩张": [r"支气管扩张"],
    "间质性肺病": [r"间质性肺[炎病]", r"肺间质纤维化", r"类风湿性关节炎伴肺间质"],
    "慢阻肺": [r"慢性阻塞性肺", r"慢阻肺", r"COPD"],
    "肺部感染": [r"肺炎", r"肺部感染", r"支气管肺炎", r"大叶性肺炎"],
    "胸膜病变": [r"胸膜炎", r"胸腔积液", r"胸膜增厚", r"类风湿性胸膜"],
    "呼吸衰竭": [r"呼吸衰竭", r"呼吸功能不全"],
    "肺动脉高压": [r"肺动脉高压", r"肺高压"],
    "肺结节/肺占位": [r"肺结节", r"肺占位", r"肺占位性病变", r"肺部影像学异常", r"肺部阴影", r"肺部肿物"],
    "肺结核": [r"肺结核", r"结核性", r"结核病", r"TB"],
    "肺癌": [r"肺[腺鳞]癌", r"肺恶性肿瘤", r"非小细胞肺癌", r"小细胞肺癌"],
    "骨质疏松": [r"骨质疏松", r"骨密度降低", r"骨量减少"],
    "骨关节病": [r"骨关节[炎病]", r"退行性关节", r"骨性关节炎"],
    "寰枢椎脱位": [r"寰枢[关节]*脱位", r"颈椎受累", r"颈椎不稳"],
    "高血压": [r"高血压", r"原发性高血压", r"继发性高血压"],
    "冠心病": [r"冠[状动脉]心病", r"冠心病", r"心绞痛", r"心肌梗[塞死]"],
    "心力衰竭": [r"心力衰竭", r"心衰", r"心功能不全"],
    "心律失常": [r"心律失常", r"心房颤动", r"心房扑动", r"室性心动过速"],
    "心脏瓣膜病": [r"心脏瓣膜", r"瓣膜病", r"二尖瓣", r"主动脉瓣"],
    "脑血管病": [r"脑血管[病意外]", r"脑梗[塞死]", r"脑出血", r"卒中", r"脑卒中", r"短暂性脑缺血"],
    "动脉硬化": [r"动脉硬化", r"动脉粥样硬化", r"颈动脉斑块"],
    "静脉血栓": [r"静脉血栓", r"深静脉血栓", r"肺栓塞", r"血栓栓塞"],
    "心脏传导阻滞": [r"房室传导阻滞", r"束支传导阻滞", r"心室内传导阻滞"],
    "高血脂": [r"高脂血症", r"高血脂", r"血脂异常", r"高胆固醇", r"高甘油三酯"],
    "糖尿病": [r"糖尿病", r"2型糖尿病", r"1型糖尿病", r"糖耐量异常"],
    "高尿酸血症": [r"高尿酸血症", r"痛风", r"尿酸升高"],
    "甲状腺疾病": [r"甲状腺", r"甲亢", r"甲减", r"甲状腺功能", r"桥本", r"甲状腺炎"],
    "低蛋白血症/营养不良": [r"低蛋白血症", r"低白蛋白血症", r"营养不良", r"蛋白质营养不良", r"低营养状态", r"营养缺乏"],
    "电解质紊乱": [r"电解质紊乱", r"低钾血症", r"高钾血症", r"低钠血症", r"高钠血症", r"低钙血症", r"高钙血症", r"低镁血症", r"电解质失衡"],
    "非肺感染": [r"感染(?!性心内膜炎)", r"败血症", r"脓毒症", r"泌尿系感染", r"皮肤感染", r"软组织感染", r"肠道感染"],
    "干燥综合征": [r"干燥综合征", r"Sjogren", r"继发性干燥"],
    "其他风湿病": [r"系统性红斑狼疮", r"强直性脊柱炎", r"银屑病关节炎", r"混合性结缔组织"],
    "炎性肠病": [r"克罗恩", r"溃疡性结肠炎", r"IBD", r"炎性肠病"],
    "鼻窦炎": [r"鼻窦炎"],
    "胃炎_溃疡": [r"胃炎", r"胃溃疡", r"十二指肠溃疡", r"消化性溃疡", r"胃食管反流"],
    "胆囊疾病": [r"胆囊炎", r"胆石症", r"胆囊结石", r"胆囊息肉"],
    "肝脏疾病": [r"肝[炎硬化]", r"肝功能异常", r"脂肪肝", r"肝损", r"药物性肝"],
    "贫血": [r"贫血", r"缺铁性贫血", r"慢性病贫血", r"血红蛋白降低"],
    "肾功能不全": [r"肾功能不全", r"慢性肾病", r"肾功能衰竭", r"肾衰", r"肾小球肾炎"],
    "肾囊肿/肾病变": [r"肾囊肿", r"单纯性肾囊肿", r"后天性肾囊肿", r"肾囊性病变", r"肾占位", r"多囊肾"],
    "神经系统": [r"周围神经病", r"神经病变", r"多发性神经炎", r"腕管综合征"],
    "血液系统肿瘤": [r"淋巴瘤", r"非霍奇金淋巴瘤", r"霍奇金淋巴瘤", r"白血病", r"多发性骨髓瘤", r"骨髓增生异常综合征", r"MDS"],
    "实体恶性肿瘤": [r"恶性肿瘤", r"乳腺癌", r"结直肠癌", r"胃癌", r"肝细胞癌", r"宫颈癌", r"甲状腺癌", r"肾细胞癌", r"前列腺癌", r"膀胱癌", r"皮肤癌", r"恶性黑色素瘤", r"肿瘤转移", r"癌症"],
}

DISEASE_CATEGORY = {
    "支气管扩张": "呼吸", "间质性肺病": "呼吸", "慢阻肺": "呼吸",
    "胸膜病变": "呼吸", "呼吸衰竭": "呼吸", "肺动脉高压": "呼吸",
    "肺结节/肺占位": "呼吸", "肺结核": "感染", "肺癌": "肿瘤",
    "肺部感染": "感染", "非肺感染": "感染",
    "骨质疏松": "骨骼", "骨关节病": "骨骼", "寰枢椎脱位": "骨骼",
    "高血压": "心血管", "冠心病": "心血管", "心力衰竭": "心血管",
    "心律失常": "心血管", "心脏瓣膜病": "心血管", "脑血管病": "心血管",
    "动脉硬化": "心血管", "静脉血栓": "心血管", "高血脂": "心血管", "心脏传导阻滞": "心血管",
    "糖尿病": "代谢", "高尿酸血症": "代谢", "甲状腺疾病": "代谢", "电解质紊乱": "代谢",
    "贫血": "营养消耗", "低蛋白血症/营养不良": "营养消耗",
    "胃炎_溃疡": "消化", "胆囊疾病": "消化", "肝脏疾病": "消化", "炎性肠病": "消化", "鼻窦炎": "其他",
    "血液系统肿瘤": "肿瘤", "实体恶性肿瘤": "肿瘤", "呼吸系统肿瘤": "肿瘤", "消化系统肿瘤": "肿瘤",
    "女性特有肿瘤": "肿瘤", "血液系统肿瘤_子": "肿瘤", "泌尿系统肿瘤": "肿瘤",
    "干燥综合征": "风湿", "其他风湿病": "风湿", "肾功能不全": "其他", "肾囊肿/肾病变": "其他", "神经系统": "其他",
}

INFLAMMATION_CLUSTER = {
    "贫血", "间质性肺病", "低蛋白血症/营养不良", "寰枢椎脱位",
    "胸膜病变", "干燥综合征", "心脏瓣膜病", "肺动脉高压",
    "静脉血栓", "肾功能不全", "神经系统", "电解质紊乱", "骨质疏松",
}
DEGENERATIVE_CLUSTER = {
    "高血压", "动脉硬化", "高血脂", "糖尿病", 
    "骨关节病", "胆囊疾病", "高尿酸血症", "肾囊肿/肾病变", "甲状腺疾病",
    "胃炎_溃疡", "肝脏疾病",
}
RARE_CLUSTER = {
    "寰枢椎脱位", "炎性肠病", "心脏传导阻滞", "鼻窦炎",
    "血液系统肿瘤", "实体恶性肿瘤", "肺癌", "其他风湿病",
}

def get_zone(disease: str) -> str:
    if disease in RARE_CLUSTER:
        return "罕见区"
    if disease in INFLAMMATION_CLUSTER:
        return "炎症区"
    return "代谢区"

# =============================================================================
# 2. 共病提取 → 事务数据库
# =============================================================================
COMORBIDITIES = [d for d in ICD10_MAP if d != "类风湿关节炎"]
df_trans = df_person_ra

TUMOR_SUBMAP = {
    "呼吸系统肿瘤": [r"肺癌", r"肺恶性肿瘤", r"支气管癌", r"肺[腺鳞小大]细胞癌", r"非小细胞肺癌", r"小细胞肺癌"],
    "消化系统肿瘤": [r"胃癌", r"胃恶性肿瘤", r"结直肠癌", r"结肠癌", r"直肠癌", r"食管癌", r"食管恶性肿瘤", r"肝癌", r"肝细胞癌", r"原发性肝癌", r"胰腺癌", r"胰腺恶性肿瘤", r"胆管癌", r"胆囊癌"],
    "女性特有肿瘤": [r"乳腺癌", r"乳腺恶性肿瘤", r"宫颈癌", r"子宫颈癌", r"卵巢癌", r"卵巢恶性肿瘤", r"子宫内膜癌", r"子宫体癌", r"子宫恶性肿瘤"],
    "血液系统肿瘤_子": [r"淋巴瘤", r"非霍奇金淋巴瘤", r"霍奇金淋巴瘤", r"白血病", r"急性白血病", r"慢性白血病", r"多发性骨髓瘤", r"骨髓增生异常综合征", r"MDS"],
    "泌尿系统肿瘤": [r"肾癌", r"肾细胞癌", r"肾盂癌", r"膀胱癌", r"膀胱恶性肿瘤", r"前列腺癌", r"前列腺恶性肿瘤"],
}
cols_keep = [c for c in df_trans.columns if c in COMORBIDITIES]
df_trans = df_trans[cols_keep]

# =============================================================================
# 3. Apriori 关联规则挖掘
# =============================================================================
MIN_SUPPORT    = 0.05
MIN_CONFIDENCE = 0.20
MIN_LIFT       = 1.2
N_RA = df_person_ra.shape[0]

frequent_items = apriori(df_trans, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)
rules = association_rules(frequent_items, metric="lift", min_threshold=MIN_LIFT)
rules = rules[rules["confidence"] >= MIN_CONFIDENCE].copy()

rules["antecedents_str"] = rules["antecedents"].apply(lambda x: " + ".join(sorted(x)))
rules["consequents_str"] = rules["consequents"].apply(lambda x: " + ".join(sorted(x)))
rules = rules[rules["antecedents_str"] != rules["consequents_str"]]
rules_sorted = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

FOCUS_DISEASES = [
    "间质性肺病", "支气管扩张", "慢阻肺", "肺部感染", "胸膜病变", "肺结节/肺占位",
    "肺动脉高压", "骨质疏松", "干燥综合征", "心力衰竭", "静脉血栓", "贫血",
    "低蛋白血症/营养不良", "肾功能不全", "高血压", "冠心病", "脑血管病", "动脉硬化", "糖尿病",
]
FOCUS_DISEASES = [d for d in FOCUS_DISEASES if d in df_trans.columns]
df_focus = df_trans[FOCUS_DISEASES]

# =============================================================================
# 4. 共现矩阵 & 条件概率 & Lift 计算
# =============================================================================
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
        "共病":       d,
        "类别":       DISEASE_CATEGORY.get(d, "其他"),
        "病理分区":   zone,
        "患病率(%)":  round(prev, 1),
        "患病例数":   n,
    })

df_lift_summary = pd.DataFrame(lift_records).sort_values("患病率(%)", ascending=False)

def _rgba_to_hex(rgba):
    r, g, b, _ = rgba
    return "#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255))

def save_show(fig, fname):
    fig.savefig(fname, dpi=800, bbox_inches="tight", facecolor="white")
    print(f"✅ 已保存：{fname}")
    plt.show()
    plt.close(fig)

# =============================================================================
# 图1：关联规则气泡图 (英文修订)
# =============================================================================
print("\n─── 绘制图1：关联规则气泡图 ───")
top_rules = rules_sorted.head(25).copy()
x_vals = np.arange(len(top_rules))
y_vals = top_rules["confidence"].values
s_vals = top_rules["support"].values * 8000
c_vals = top_rules["lift"].values

fig1, ax = plt.subplots(figsize=(10, 4))
fig1.patch.set_facecolor("white")
norm = mcolors.Normalize(vmin=c_vals.min(), vmax=c_vals.max())
scat = ax.scatter(x_vals, y_vals, s=s_vals, c=c_vals,
                  cmap="RdYlGn", norm=norm, alpha=0.78,
                  edgecolors="#444", linewidths=0.6, zorder=3)

x_tick_labels = [
    f"{translate_str(r['antecedents_str'])}\n→ {translate_str(r['consequents_str'])}"
    for _, r in top_rules.iterrows()
]
ax.set_xticks(x_vals)
ax.set_xticklabels(x_tick_labels, rotation=50, ha="right", fontsize=8)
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
ax.set_title("Top 25 Association Rules Bubble Chart\nBubble Size = Support | Color = Lift (Green High, Red Low)",
             fontsize=13, fontweight="bold", loc="left", pad=10)
fig1.tight_layout()
save_show(fig1, "output_figure/RA3_AR_fig1_bubble.png")

# =============================================================================
# 图2：条件概率热图 (英文修订)
# =============================================================================
print("\n─── 绘制图2：条件概率热图 ───")
mask = np.eye(len(FOCUS_DISEASES), dtype=bool)

fig2, ax = plt.subplots(figsize=(7, 5), dpi=300)
fig2.patch.set_facecolor("white")

# 转换坐标轴标签为英文
en_focus_diseases = [DISEASE_EN_MAP.get(d, d) for d in FOCUS_DISEASES]
cond_prob_en = cond_prob.copy()
cond_prob_en.index = en_focus_diseases
cond_prob_en.columns = en_focus_diseases

sns.heatmap(
    cond_prob_en * 100, ax=ax, mask=mask,
    cmap="YlOrRd", fmt=".0f", annot=True,
    annot_kws={"size": 8.0, "weight": "bold"},
    linewidths=0.35, linecolor="#F2F0EC",
    cbar_kws={"label": "Conditional Probability (%)", "shrink": 1},
    vmin=0, vmax=65,
)
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
ax.set_xlabel("Consequent Comorbidity", fontsize=11, labelpad=8)
ax.set_ylabel("Antecedent Comorbidity", fontsize=11, labelpad=8)
ax.set_title("Conditional Probability Matrix P(Consequent | Antecedent)\n(Row = Existing Condition; Column = Additional Condition)",
             fontsize=11, fontweight="bold", loc="center", pad=10)

for spine_name in ["top", "bottom", "left", "right"]:
    ax.spines[spine_name].set_visible(True)
    ax.spines[spine_name].set_edgecolor("#888888")
    ax.spines[spine_name].set_linewidth(0.8)
fig2.tight_layout()
save_show(fig2, "output_figure/RA3_AR_fig2_cond_prob_heatmap.png")

# =============================================================================
# 图3A：基于全部共病的共现邻接网络图（英文修订）
# =============================================================================
print("\n─── 绘制图3A：共病共现邻接网络图 ───")
net_diseases = [c for c in df_trans.columns]
n_dis = len(net_diseases)

adjacency = np.zeros((n_dis, n_dis))
for i, di in enumerate(net_diseases):
    idx1 = df_trans[di]
    for j, dj in enumerate(net_diseases):
        adjacency[i, j] = (idx1 & df_trans[dj]).sum()

adj_df = pd.DataFrame(adjacency, index=net_diseases, columns=net_diseases)
row_idx, col_idx = np.diag_indices_from(adjacency)
adjacency[row_idx, col_idx] = 0

G6 = nx.from_numpy_array(adjacency)
# 映射节点名称为英文
mapping = {i: DISEASE_EN_MAP.get(net_diseases[i], net_diseases[i]) for i in range(n_dis)}
G6 = nx.relabel_nodes(G6, mapping)
zero_edges = [(u, v) for u, v, d in G6.edges(data=True) if d["weight"] == 0]
G6.remove_edges_from(zero_edges)

for d in net_diseases:
    d_en = DISEASE_EN_MAP.get(d, d)
    G6.nodes[d_en]["prevalence"] = df_trans[d].mean() * 100
    G6.nodes[d_en]["category"]   = DISEASE_CATEGORY.get(d, "其他")
    G6.nodes[d_en]["zone"]       = get_zone(d)
    G6.nodes[d_en]["n_cases"]    = int(df_trans[d].sum())

ZONE_COLORS = {"炎症区": COLORS["炎症区"], "代谢区": COLORS["代谢区"], "罕见区": COLORS["罕见区"]}
pos6 = nx.spring_layout(G6, k=40, seed=42, iterations=120)
node_sizes6   = [G6.nodes[n]["prevalence"] * 20 + 400 for n in G6.nodes]
node_colors6  = [ZONE_COLORS.get(G6.nodes[n]["zone"], "#7F8C8D") for n in G6.nodes]

all_weights6 = np.array([d["weight"] for _, _, d in G6.edges(data=True)], dtype=float)
max_w6 = all_weights6.max() if len(all_weights6) else 1.0
edge_widths6  = [w / max_w6 * 30.0 + 0.4 for w in all_weights6]
edge_alphas6  = all_weights6 / max_w6

fig6a, ax6 = plt.subplots(figsize=(9, 6), dpi=300)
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
                        font_size=8, font_weight="bold", font_color="#1A1A1A")

zone_patches = [
    mpatches.Patch(color=ZONE_COLORS[z], label=DISEASE_EN_MAP.get(z, z), alpha=0.88)
    for z in ["炎症区", "代谢区", "罕见区"]
]
leg1 = ax6.legend(handles=zone_patches, loc="upper left", fontsize=9,
                  frameon=True, framealpha=0.92, edgecolor="#DDDDDD",
                  title="Pathological Zone", title_fontsize=9)
ax6.add_artist(leg1)

ax6.set_title("RA Comorbidity Co-occurrence Network\nNode Size = Prevalence | Color = Pathological Zone | Edge Width = Co-occurrence Count",
              fontsize=12, fontweight="bold", loc="center", pad=10)

for spine_name in ["top", "bottom", "left", "right"]:
    ax6.spines[spine_name].set_visible(True)
    ax6.spines[spine_name].set_edgecolor("#888888")
    ax6.spines[spine_name].set_linewidth(0.8)

fig6a.tight_layout()
save_show(fig6a, "output_figure/RA3_AR_fig3A_comorbidity_adjacency_network.png")

# =============================================================================
# 图3B：共病有向网络图（英文修订）
# =============================================================================
print("\n─── 绘制图3B：共病网络图（有向，三区着色）───")
G = nx.DiGraph()
for d in FOCUS_DISEASES:
    d_en = DISEASE_EN_MAP.get(d, d)
    prev = df_focus[d].mean() * 100
    G.add_node(d_en, prevalence=prev,
               category=DISEASE_CATEGORY.get(d, "其他"),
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
        a_en = DISEASE_EN_MAP.get(a, a)
        b_en = DISEASE_EN_MAP.get(b, b)
        G.add_edge(a_en, b_en,
                   weight=float(cooccur.loc[a, b]),
                   lift=float(row["lift"]),
                   confidence=float(row["confidence"]))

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

fig3, ax = plt.subplots(figsize=(10, 8), dpi=300)
fig3.patch.set_facecolor("white")
ax.set_facecolor("#FAFAFA")
nx.draw_networkx_nodes(G, pos, ax=ax,
                       node_size=node_sizes, node_color=node_colors,
                       alpha=0.90, linewidths=0.8, edgecolors="white")

nx.draw_networkx_edges(G, pos, ax=ax,
                       width=edge_widths, edge_color=edge_colors,
                       alpha=0.85, arrows=True, arrowsize=15,
                       connectionstyle="arc3,rad=0.1",
                       min_source_margin=0, min_target_margin=0)

nx.draw_networkx_labels(G, pos, ax=ax, font_size=11, font_weight="bold", font_color="#1A1A1A")

legend_zone = [
    mpatches.Patch(color=ZONE_COLORS[z], label=DISEASE_EN_MAP.get(z, z), alpha=0.88)
    for z in ["炎症区", "代谢区", "罕见区"]
]
ax.legend(handles=legend_zone, loc="lower left", fontsize=9.5, ncol=1,
          frameon=True, framealpha=0.92, edgecolor="#DDDDDD",
          title="Pathological Zone", title_fontsize=9.5)

sm = plt.cm.ScalarMappable(cmap="plasma", norm=lift_norm)
sm.set_array([])
cbar3 = fig3.colorbar(sm, ax=ax, shrink=1.0, pad=0.005)
cbar3.set_label("Edge Lift", fontsize=10)
cbar3.ax.tick_params(labelsize=9)
ax.set_title("Directed RA Comorbidity Network\nNode Size = Prevalence | Color = Zone | Edge Width = Co-occurrence Frequency | Edge Color = Lift",
             fontsize=13, fontweight="bold", loc="center", pad=10)

for spine_name in ["top", "bottom", "left", "right"]:
    ax.spines[spine_name].set_visible(True)
    ax.spines[spine_name].set_edgecolor("#888888")
    ax.spines[spine_name].set_linewidth(0.8)

fig3.tight_layout()
save_show(fig3, "output_figure/RA3_AR_fig3B_network.png")

# =============================================================================
# 图4：支气管扩张专项条形图 (英文修订)
# =============================================================================
print("\n─── 绘制图4：支气管扩张专项 ───")
fig4, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
fig4.patch.set_facecolor("white")

if "支气管扩张" in df_focus.columns:
    bx_mask   = df_focus["支气管扩张"].astype(bool)
    bx_rates  = df_focus[bx_mask].mean() * 100
    all_rates = df_focus.mean() * 100
    compare = pd.DataFrame({
        "BX患者(%)":   bx_rates,
        "所有RA(%)":   all_rates,
    }).drop(index="支气管扩张", errors="ignore")
    compare["超额风险(pp)"] = compare["BX患者(%)"] - compare["所有RA(%)"]
    compare = compare.sort_values("超额风险(pp)", ascending=True)
    
    # 转换为英文索引
    compare.index = [DISEASE_EN_MAP.get(idx, idx) for idx in compare.index]
    
    y_pos = np.arange(len(compare))
    h = 0.95

    ax.barh(y_pos, compare["所有RA(%)"], h,
            color="#BDC3C7", alpha=0.65, label="All RA Patients Baseline", zorder=2)
    pos_mask = compare["超额风险(pp)"] > 0
    ax.barh(y_pos[pos_mask], compare.loc[pos_mask, "超额风险(pp)"], h,
            left=compare.loc[pos_mask, "所有RA(%)"],
            color="#E74C3C", alpha=0.82, label="Excess Risk in BX (Positive)", zorder=3)
    neg_mask = compare["超额风险(pp)"] < 0
    if neg_mask.any():
        ax.barh(y_pos[neg_mask], compare.loc[neg_mask, "超额风险(pp)"].abs(), h,
                left=compare.loc[neg_mask, "BX患者(%)"],
                color="#2980B9", alpha=0.82, label="Lower than Baseline in BX", zorder=3)

    for i, (idx, row) in enumerate(compare.iterrows()):
        bx_v  = row["BX患者(%)"]
        delta = row["超额风险(pp)"]
        color  = "#C0392B" if delta > 0 else "#1A6FA8"
        symbol = "+" if delta > 0 else ""
        ax.text(max(bx_v, row["所有RA(%)"]) + 0.8, i,
                f"{bx_v:.0f}% ({symbol}{delta:.1f}pp)",
                va="center", fontsize=8.5, color=color, fontweight="bold")

    overall_bx = df_focus["支气管扩张"].mean() * 100
    ax.axvline(overall_bx, color="#888", lw=1, ls=":",
               alpha=0.6, label=f"Overall BX Prevalence {overall_bx:.1f}%")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(compare.index, fontsize=9)
    ax.set_xlabel("Comorbidity Rate (%)", fontsize=11)
    ax.set_xlim(0, compare["BX患者(%)"].max() + 25)
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8.5, frameon=True,
              framealpha=0.9, edgecolor="#DDDDDD")
    ax.grid(axis="x", color="#EBEBEB", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    n_bx = bx_mask.sum()
    ax.set_title(f"Bronchiectasis (BX) Comorbidity Analysis\nP(X|BX) vs All RA Baseline (BX Patients n = {n_bx})",
                 fontsize=11, fontweight="bold", loc="center", pad=10)
    for spine_name in ["top", "right"]:
        ax.spines[spine_name].set_visible(True)
        ax.spines[spine_name].set_edgecolor("#888888")
        ax.spines[spine_name].set_linewidth(0.8)

fig4.tight_layout()
save_show(fig4, "output_figure/RA3_AR_fig4_bronchiectasis.png")

# =============================================================================
# 图5：关联规则指标散点图 (英文修订)
# =============================================================================
print("\n─── 绘制图5：关联规则指标散点图 ───")
fig5, ax = plt.subplots(figsize=(8.5, 6), dpi=300)
fig5.patch.set_facecolor("white")
norm5 = mcolors.Normalize(vmin=rules_sorted["lift"].min(),
                          vmax=rules_sorted["lift"].max())
sc = ax.scatter(
    rules_sorted["support"] * 100, rules_sorted["confidence"] * 100,
    c=rules_sorted["lift"], s=80, cmap="RdYlGn", norm=norm5,
    alpha=0.72, edgecolors="#444", linewidths=0.5, zorder=3,
)
for _, row in rules_sorted.head(12).iterrows():
    label = f"{translate_str(row['antecedents_str'])} → {translate_str(row['consequents_str'])}"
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
ax.set_xlabel("Support (%)", fontsize=11)
ax.set_ylabel("Confidence (%)", fontsize=11)
ax.legend(fontsize=9, frameon=True, framealpha=0.9,
          edgecolor="#DDDDDD", loc="lower right")
ax.grid(color="#EBEBEB", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
ax.set_title("Association Rules Parameter Space\nX=Support | Y=Confidence | Color=Lift | Top-Right=Strong Rules",
             fontsize=12, fontweight="bold", loc="left", pad=10)
cbar5 = plt.colorbar(sc, ax=ax, shrink=1.0, pad=0.02)
cbar5.set_label("Lift", fontsize=11)
cbar5.ax.tick_params(labelsize=9)
n_strong = ((rules_sorted["support"] >= MIN_SUPPORT) &
            (rules_sorted["confidence"] >= MIN_CONFIDENCE)).sum()
ax.text(0.98, 0.02,
        f"Total Rules: {len(rules_sorted)}\nStrong Rules: {n_strong}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="#555",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#DDDDDD", alpha=0.9))
for spine_name in ["top", "right"]:
    ax.spines[spine_name].set_visible(True)
    ax.spines[spine_name].set_edgecolor("#888888")
    ax.spines[spine_name].set_linewidth(0.8)
fig5.tight_layout()
save_show(fig5, "output_figure/RA3_AR_fig5_scatter.png")

# =============================================================================
# 图6：病理分区共病患病率排行图 (英文修订)
# =============================================================================
print("\n─── 绘制图6：病理分区共病患病率排行 ───")

zone_order  = ["Inflammatory/Systemic Zone", "Metabolic/Degenerative Zone", "Rare High-Value Zone"]
zone_map    = {
    "炎症区": "Inflammatory/Systemic Zone",
    "代谢区": "Metabolic/Degenerative Zone",
    "罕见区": "Rare High-Value Zone"
}
zone_colors_fig = {
    "Inflammatory/Systemic Zone": COLORS["炎症区"],
    "Metabolic/Degenerative Zone":   COLORS["代谢区"],
    "Rare High-Value Zone":    COLORS["罕见区"],
}

df_lift_summary["病理分区_展示"] = df_lift_summary["病理分区"].map(zone_map)

fig6, axes6 = plt.subplots(1, 3, figsize=(11, 5), dpi=300)
fig6.patch.set_facecolor("white")
fig6.suptitle("RA Pathological Partition Model: Prevalence Ranking by Zone",
              fontsize=14, fontweight="bold", y=1.01, color="#2C2C2A")

for ax6i, zone_label in zip(axes6, zone_order):
    sub = df_lift_summary[df_lift_summary["病理分区_展示"] == zone_label].copy()
    sub = sub.sort_values("患病率(%)", ascending=True)
    sub["共病_en"] = sub["共病"].map(lambda x: DISEASE_EN_MAP.get(x, x))
    color = zone_colors_fig[zone_label]

    bars = ax6i.barh(range(len(sub)), sub["患病率(%)"],
                     color=color, alpha=0.78, edgecolor="white", linewidth=0.5, 
                     height=0.98)
    for i, (_, r) in enumerate(sub.iterrows()):
        ax6i.text(r["患病率(%)"] + 0.5, i,
                  f"{r['患病率(%)']}% (n={r['患病例数']})",
                  va="center", fontsize=8, color="#444444")

    ax6i.set_yticks(range(len(sub)))
    ax6i.set_yticklabels(sub["共病_en"], fontsize=8.5)
    ax6i.set_xlabel("Prevalence (%)", fontsize=9.5)
    ax6i.set_xlim(0, sub["患病率(%)"].max() + 22)
    ax6i.set_title(f"{zone_label}\n({len(sub)} Conditions)",
                   fontsize=9.5, fontweight="bold", color=color, pad=6)
    ax6i.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax6i.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax6i.spines[sp].set_visible(True)
        ax6i.spines[sp].set_edgecolor("#CCCCCC")

plt.tight_layout()
save_show(fig6, "output_figure/RA3_AR_fig6_pathological_partition.png")

# =============================================================================
# 图7：低蛋白血症/营养不良 伴发共病条件概率专项图 (英文修订)
# =============================================================================
print("\n─── 绘制图7：低蛋白血症伴发共病专项图 ───")

TARGET = "低蛋白血症/营养不良"
if TARGET in df_focus.columns:
    hypo_mask   = df_focus[TARGET].astype(bool)
    df_hypo     = df_focus[hypo_mask]
    n_hypo      = hypo_mask.sum()

    correlate_diseases = [d for d in FOCUS_DISEASES if d != TARGET]
    hypo_rates = df_hypo[correlate_diseases].mean() * 100
    all_rates  = df_focus[correlate_diseases].mean() * 100
    lift_vals  = hypo_rates / all_rates.replace(0, np.nan)

    compare7 = pd.DataFrame({
        "低蛋白组(%)":   hypo_rates,
        "全队列基准(%)": all_rates,
        "Lift":          lift_vals,
    }).sort_values("Lift", ascending=True)

    compare7.index = [DISEASE_EN_MAP.get(idx, idx) for idx in compare7.index]

    y_pos7 = np.arange(len(compare7))
    h7 = 0.98

    fig7, ax7 = plt.subplots(figsize=(8.5, 6), dpi=300)
    fig7.patch.set_facecolor("white")

    ax7.barh(y_pos7, compare7["全队列基准(%)"], h7,
             color="#BDC3C7", alpha=0.60, label="Overall RA Baseline", zorder=2)
    delta = compare7["低蛋白组(%)"] - compare7["全队列基准(%)"]
    pos_m = delta > 0
    neg_m = delta <= 0
    ax7.barh(y_pos7[pos_m], delta[pos_m], h7,
             left=compare7.loc[pos_m, "全队列基准(%)"],
             color="#C0392B", alpha=0.82, label="Excess Risk in Hypoalbuminemia", zorder=3)
    if neg_m.any():
        ax7.barh(y_pos7[neg_m], delta[neg_m].abs(), h7,
                 left=compare7.loc[neg_m, "低蛋白组(%)"],
                 color="#2980B9", alpha=0.82, label="Lower than Baseline", zorder=3)

    for i, (idx, row) in enumerate(compare7.iterrows()):
        lift_str = f"Lift={row['Lift']:.2f}x"
        color_t  = "#C0392B" if delta.iloc[i] > 0 else "#1A6FA8"
        ax7.text(max(row["低蛋白组(%)"], row["全队列基准(%)"]) + 1.0,
                 i, lift_str, va="center", fontsize=8,
                 color=color_t, fontweight="bold")

    ax7.set_yticks(y_pos7)
    ax7.set_yticklabels(compare7.index, fontsize=9)
    ax7.set_xlabel("Comorbidity Detection Rate (%)", fontsize=11)
    ax7.set_xlim(0, compare7["低蛋白组(%)"].max() + 22)
    ax7.invert_yaxis()
    ax7.axvline(compare7["全队列基准(%)"].mean(), color="#888",
                lw=1, ls=":", alpha=0.5)
    ax7.legend(loc="lower right", fontsize=8.5, frameon=True,
               framealpha=0.9, edgecolor="#DDDDDD")
    ax7.grid(axis="x", color="#EBEBEB", linewidth=0.7, zorder=0)
    ax7.set_axisbelow(True)
    ax7.set_title(
        f"Hypoalbuminemia / Malnutrition Comorbidity Analysis\n"
        f"P(X | Hypoalbuminemia) vs Overall RA Baseline (Hypoalbuminemia Group n = {n_hypo})\n"
        f"(Annotated Values = Lift, >1.0 indicates Positive Association)",
        fontsize=10.5, fontweight="bold", loc="center", pad=10,
    )
    for spine_name in ["top", "right"]:
        ax7.spines[spine_name].set_visible(True)
        ax7.spines[spine_name].set_edgecolor("#888888")
        ax7.spines[spine_name].set_linewidth(0.8)

    fig7.tight_layout()
    save_show(fig7, "output_figure/RA3_AR_fig7_hypoprotein_lift.png")

# =============================================================================
# 图8：肿瘤子分类 × FOCUS_DISEASES 条件概率专项图 (英文修订)
# =============================================================================
print("\n─── 绘制图8：肿瘤子分类患病率专项图 ───")

_diag_col = None
for _c in ["出院诊断", "诊断文本", "diagnosis"]:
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
        _mapped = {"血液系统肿瘤_子": "血液系统肿瘤"}.get(sub_name, sub_name)
        if _mapped in df_person_ra.columns:
            tumor_sub_rates[sub_name] = df_person_ra[_mapped].mean() * 100
            tumor_sub_ns[sub_name]    = int(df_person_ra[_mapped].sum())
        else:
            tumor_sub_rates[sub_name] = 0.0
            tumor_sub_ns[sub_name]    = 0

tumor_sub_df8 = pd.DataFrame({
    "子类":     list(tumor_sub_rates.keys()),
    "患病率(%)": [round(v, 2) for v in tumor_sub_rates.values()],
    "n":         list(tumor_sub_ns.values()),
}).sort_values("患病率(%)", ascending=True)

if tumor_sub_df8["n"].sum() > 0:
    fig8, axes8 = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    fig8.patch.set_facecolor("white")
    fig8.suptitle("Specialized Analysis of Cancer Subtypes in RA Patients",
                  fontsize=13, fontweight="bold", y=1.02, color="#2C2C2A")

    # 左图
    ax8l = axes8[0]
    bar_colors8 = [COLORS.get("肿瘤", "#2C3E50")] * len(tumor_sub_df8)
    bars8 = ax8l.barh(range(len(tumor_sub_df8)), tumor_sub_df8["患病率(%)"],
                      color=bar_colors8, alpha=0.82, edgecolor="white", height=0.98)
    for i, (_, r) in enumerate(tumor_sub_df8.iterrows()):
        ax8l.text(r["患病率(%)"] + 0.05, i,
                  f"{r['患病率(%)']}% (n={r['n']})",
                  va="center", fontsize=8.5, color="#333333")
    
    en_subtypes = [DISEASE_EN_MAP.get(s, s) for s in tumor_sub_df8["子类"]]
    ax8l.set_yticks(range(len(tumor_sub_df8)))
    ax8l.set_yticklabels(en_subtypes, fontsize=9)
    ax8l.set_xlabel("Prevalence (%)", fontsize=10)
    ax8l.set_xlim(0, tumor_sub_df8["患病率(%)"].max() * 1.5 + 0.5)
    ax8l.set_title("Prevalence of Cancer Subtypes\n(Based on TUMOR_SUBMAP Dictionary)",
                   fontsize=10, fontweight="bold")
    ax8l.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax8l.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax8l.spines[sp].set_visible(False)

    # 右图
    ax8r = axes8[1]
    _any_tumor_mask = pd.Series(False, index=df_person_ra.index)
    for _tc in ["实体恶性肿瘤", "血液系统肿瘤", "肺癌"]:
        if _tc in df_person_ra.columns:
            _any_tumor_mask |= (df_person_ra[_tc] == 1)

    n_tumor_pts = _any_tumor_mask.sum()
    if n_tumor_pts >= 5:
        _compare_diseases = [
            "骨质疏松", "低蛋白血症/营养不良", "贫血",
            "肺部感染", "高血压", "肾功能不全", "间质性肺病"
        ]
        _compare_diseases = [d for d in _compare_diseases if d in df_person_ra.columns]

        tumor_pts_rates  = df_person_ra.loc[_any_tumor_mask, _compare_diseases].mean() * 100
        all_pts_rates    = df_person_ra[_compare_diseases].mean() * 100
        delta_8r         = tumor_pts_rates - all_pts_rates

        en_compare_diseases = [DISEASE_EN_MAP.get(d, d) for d in _compare_diseases]

        y_pos8r = np.arange(len(_compare_diseases))
        ax8r.barh(y_pos8r, all_pts_rates.values, 0.98,
                  color="#BDC3C7", alpha=0.6, label="Overall Baseline")
        pos_mask8 = delta_8r > 0
        neg_mask8 = delta_8r <= 0
        if pos_mask8.any():
            ax8r.barh(y_pos8r[pos_mask8.values], delta_8r[pos_mask8].values, 0.98,
                      left=all_pts_rates[pos_mask8].values,
                      color="#C0392B", alpha=0.80, label="Excess in Cancer Group")
        if neg_mask8.any():
            ax8r.barh(y_pos8r[neg_mask8.values], delta_8r[neg_mask8].abs().values, 0.98,
                      left=tumor_pts_rates[neg_mask8].values,
                      color="#2980B9", alpha=0.80, label="Lower in Cancer Group")

        for i, d in enumerate(_compare_diseases):
            rate_t = tumor_pts_rates[d]
            rate_a = all_pts_rates[d]
            lift_v = rate_t / rate_a if rate_a > 0 else float("nan")
            ax8r.text(max(rate_t, rate_a) + 1.0, i,
                      f"Lift={lift_v:.2f}x",
                      va="center", fontsize=8,
                      color="#C0392B" if lift_v > 1 else "#1A6FA8")

        ax8r.set_yticks(y_pos8r)
        ax8r.set_yticklabels(en_compare_diseases, fontsize=9)
        ax8r.set_xlabel("Comorbidity Detection Rate (%)", fontsize=10)
        ax8r.set_xlim(0, max(tumor_pts_rates.max(), all_pts_rates.max()) + 22)
        ax8r.set_title(f"Comorbidities in Cancer Patients vs Overall Baseline\n(Merged Cancer Patients, n={n_tumor_pts})",
                       fontsize=10, fontweight="bold")
        ax8r.legend(fontsize=8.5, frameon=False)
        ax8r.grid(axis="x", color="#E8E6E0", linewidth=0.5)
        ax8r.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax8r.spines[sp].set_visible(False)
    else:
        ax8r.text(0.5, 0.5, f"Insufficient Cancer Cases (n={n_tumor_pts})",
                  transform=ax8r.transAxes, ha="center", va="center", fontsize=10)
        ax8r.set_axis_off()

    plt.tight_layout()
    save_show(fig8, "output_figure/RA3_AR_fig8_tumor_subclass.png")

# =============================================================================
# 图9：贫血病因亚组 Lift 条形图 (英文修订)
# =============================================================================
print("\n─── 绘制图9：贫血病因亚组 Lift 图 ───")

_anemia_col = "贫血"
anemia_etiology_map = {
    "消化道出血/损伤相关": "贫血_消化道相关",
    "营养不良相关":         "贫血_营养相关",
    "血液病/骨髓受累相关":  "贫血_血液病相关",
    "慢性病贫血（ACD）":   "贫血_ACD",
}

if _anemia_col in df_person_ra.columns and df_person_ra[_anemia_col].sum() > 0:
    _visit_col = next((c for c in ["住院次数", "visit_count"] if c in df_person_ra.columns), None)
    _visit_median = df_person_ra[_visit_col].median() if _visit_col else 3.0

    if "贫血_消化道相关" not in df_person_ra.columns:
        _gi_col   = "胃炎_溃疡"
        _nutr_col = "低蛋白血症/营养不良"
        _heme_col = "血液系统肿瘤"
        df_person_ra["贫血_消化道相关"] = (
            (df_person_ra[_anemia_col] == 1) &
            (df_person_ra[_gi_col] == 1 if _gi_col in df_person_ra.columns else False)
        ).astype(int)
        df_person_ra["贫血_营养相关"] = (
            (df_person_ra[_anemia_col] == 1) &
            (df_person_ra[_nutr_col] == 1 if _nutr_col in df_person_ra.columns else False)
        ).astype(int)
        df_person_ra["贫血_血液病相关"] = (
            (df_person_ra[_anemia_col] == 1) &
            (df_person_ra[_heme_col] == 1 if _heme_col in df_person_ra.columns else False)
        ).astype(int)
        if _visit_col:
            df_person_ra["贫血_ACD"] = (
                (df_person_ra[_anemia_col] == 1) &
                (df_person_ra["贫血_消化道相关"] == 0) &
                (df_person_ra["贫血_营养相关"]   == 0) &
                (df_person_ra["贫血_血液病相关"] == 0) &
                (df_person_ra[_visit_col] >= _visit_median)
            ).astype(int)
        else:
            df_person_ra["贫血_ACD"] = 0

    _anemia_mask9 = df_person_ra[_anemia_col] == 1
    _n_anemia9    = int(_anemia_mask9.sum())
    _df_anemia9   = df_person_ra[_anemia_mask9]

    ae9_rows = []
    for label_e, col_e in anemia_etiology_map.items():
        if col_e not in df_person_ra.columns:
            ae9_rows.append({"病因亚组": label_e, "n": 0,
                             "P(病因|贫血)(%)": 0.0, "基础率(%)": 0.0,
                             "Lift": float("nan"), "解读": "—"})
            continue
        n_e    = int(_df_anemia9[col_e].sum())
        p_e    = n_e / _n_anemia9 * 100 if _n_anemia9 > 0 else 0.0
        base_p = df_person_ra[col_e].mean() * 100
        lift   = (p_e / base_p) if base_p > 0 else float("nan")
        interp = "⬆⬆ Strong" if lift >= 1.5 else ("⬆ Weak" if lift >= 1.2 else "≈ Baseline")
        ae9_rows.append({
            "病因亚组": label_e, "n": n_e,
            "P(病因|贫血)(%)": round(p_e, 1),
            "基础率(%)": round(base_p, 1),
            "Lift": round(lift, 3) if not np.isnan(lift) else float("nan"),
            "解读": interp
        })

    ae9_df = pd.DataFrame(ae9_rows)
    lift_vals9 = pd.to_numeric(ae9_df["Lift"], errors="coerce")
    colors9    = ["#E74C3C" if v >= 1.5 else ("#F39C12" if v >= 1.2 else "#2980B9")
                  for v in lift_vals9]

    fig9, ax9 = plt.subplots(figsize=(7.5, 2.5), dpi=300)
    fig9.patch.set_facecolor("white")
    y9 = np.arange(len(ae9_df))
    ax9.barh(y9, lift_vals9, color=colors9, alpha=0.83, edgecolor="white")
    ax9.axvline(1.0, color="#888880", lw=1.2, ls="--", alpha=0.8, label="Lift=1 (No Increase)")
    ax9.axvline(1.5, color="#E74C3C", lw=0.8, ls=":",  alpha=0.6, label="Lift=1.5 (Strong Threshold)")

    for i, row9 in ae9_df.iterrows():
        lv = lift_vals9.iloc[i]
        if not np.isnan(lv):
            ax9.text(lv + 0.04, i,
                     f"{lv:.2f}x  |  P={row9['P(病因|贫血)(%)']:.1f}%  (n={row9['n']})",
                     va="center", fontsize=8.5, color="#333333")

    en_etiology_labels = [DISEASE_EN_MAP.get(lbl, lbl) for lbl in ae9_df["病因亚组"]]
    ax9.set_yticks(y9)
    ax9.set_yticklabels(en_etiology_labels, fontsize=9)
    ax9.set_xlabel("Lift (Anemic Patients vs Overall Population)", fontsize=9.5)
    ax9.set_title(f"Anemia Etiology Subgroups Lift Analysis\n(Red: Strong ≥1.5x | Orange: Weak ≥1.2x | Blue: Baseline | Anemia n={_n_anemia9})",
                  fontsize=10, fontweight="bold", color="#2C2C2A")
    ax9.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax9.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax9.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax9.spines[sp].set_visible(False)

    plt.tight_layout()
    save_show(fig9, "output_figure/RA3_AR_fig9_anemia_etiology_lift.png")

# =============================================================================
# 7. 导出 Excel 数据表
# =============================================================================
export_cols = ["antecedents_str", "consequents_str",
               "support", "confidence", "lift",
               "antecedent support", "consequent support"]
rules_export = rules_sorted[export_cols].copy()
rules_export.columns = ["前件", "后件", "支持度", "置信度",
                        "提升度", "前件频率", "后件频率"]
for col in ["支持度", "置信度", "前件频率", "后件频率"]:
    rules_export[col] = (rules_export[col] * 100).round(2)
rules_export["提升度"] = rules_export["提升度"].round(3)

with pd.ExcelWriter("output_excel/YJY_RA3_association_rules_v7_CH2EN.xlsx",
                    engine="openpyxl") as w:
    rules_export.to_excel(w, sheet_name="关联规则明细", index=False)
    (cond_prob * 100).round(1).to_excel(w, sheet_name="条件概率矩阵(%)")
    freq_summary = (df_focus.mean() * 100).sort_values(ascending=False)\
                   .rename("检出率(%)").reset_index()
    freq_summary.columns = ["共病", "检出率(%)"]
    freq_summary["检出率(%)"] = freq_summary["检出率(%)"].round(1)
    freq_summary.to_excel(w, sheet_name="共病频率汇总", index=False)
    df_lift_summary.to_excel(w, sheet_name="病理分区汇总(v5)", index=False)
    if TARGET in df_focus.columns:
        compare7.reset_index().rename(columns={"index": "共病"})\
                .to_excel(w, sheet_name="低蛋白血症专项(v5)", index=False)
    if not tumor_sub_df8.empty:
        tumor_sub_df8.to_excel(w, sheet_name="肿瘤子分类患病率(v6)", index=False)
    if not ae9_df.empty:
        ae9_df.to_excel(w, sheet_name="贫血病因亚组Lift(v6)", index=False)

print("✅ Excel数据表导出完成：YJY_RA3_association_rules_v7.xlsx")
plt.show()