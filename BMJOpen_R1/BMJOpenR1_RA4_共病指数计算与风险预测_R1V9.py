#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RA4 共病指数计算与风险预测 —— R1V9(完整可直接运行)

与 R1V8OK 的关系:主分析(结局定义、预测变量、权重、超参数、随机种子、交叉验证)不变,
因此稿件 Table 3 与 ΔAUC 的数值不变。新增/修正:
  1. 输出 M2 系数(无惩罚极大似然 + 患者聚类稳健 SE),作为 Table S19 与 Figure S11 的唯一来源。
  2. RA-BACI 关联的敏感性分析(事后):既往住院次数的设定、高频患者、规律患者、结局定义。
  3. M2 校准稳定性(事后):排除出院次数最多的患者后重新训练;既往住院次数取 log(1+n)。
  4. 风险分层趋势增加患者聚类稳健 p 值。
  5. 高频患者核查清单(原始数据模式下含下一次住院诊断)。
  6. 词典口径对照:RA-BACI 条目患者数 vs 稿件 Supplemental Table S4。
  7. 模块12B 可用 --dict 指向描述性分析脚本,读取其中的 ICD10_MAP,避免两套口径。
  8. 不再屏蔽全部警告。

两种运行方式
  原始数据:  python 本文件.py --input data/cleaned_data.xlsx [--dict RA1脚本.py]
  仅复算:    python 本文件.py --from-results RA_baci_results_R1V8OK.xlsx
             (从已导出的“index出院事件表”重跑建模;需要原始数据的部分跳过)

依赖: pip install pandas numpy scipy scikit-learn statsmodels matplotlib openpyxl  (shap 可选)
"""
import argparse
import ast
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import brentq
from sklearn.base import clone                                    # ★ NEW
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

CFG = dict(window=30, n_splits=5, n_repeats=5, seed=42, n_boot=1000,
           first_event_only=False, outdir="output_R1V8")

# =============================================================================
# 以下逐字取自 v7（词典、提取函数、权重、风险分层、规律间隔检验）—— 请勿在此处单独修改，
# 如需调整，应与 RA1–RA3 同步修改。
# =============================================================================

ICD10_MAP = {
    "类风湿关节炎": [r"类风湿[性]?关节炎", r"血清反应[阳阴]性[的]?类风湿"],
    "血液系统肿瘤": [r"淋巴瘤", r"弥漫大B细胞淋巴瘤", r"白血病", r"骨髓瘤", r"骨髓增生"],
    "慢阻肺": [r"慢性阻塞性肺[病疾]+", r"慢阻肺", r"肺气肿", r"慢性支气管炎",
              r"慢性肺源性心脏病", r"肺大[疱泡]"],
    "糖尿病": [r"(?:2型|类固醇性|继发性)?糖尿病(?:性|伴有)?"],
    "缺铁性贫血": [r"缺铁性贫血"],
    "充血性心衰": [r"(?:慢性|急性)?心力衰竭",
                  r"心功能(?:Ⅰ|Ⅱ|Ⅲ|Ⅳ|I|II|III|IV)(?:级|级\(NYHA分级\))?", r"心功能不全"],
    "脑血管病": [r"(?:腔隙性|陈旧性)?脑梗(?:死|塞)", r"脑梗死(?:个人史|后遗症)?", r"后循环缺血",
                r"脑出血(?:个人史)?", r"(?:大脑|脑)动脉粥样硬化"],
    "冠心病": [r"冠状动脉粥样硬化性心脏病", r"冠心病", r"陈旧性心肌梗死",
              r"急性(?:非ST段抬高型)?心肌梗死", r"急性冠脉综合征"],
    "结缔组织病": [r"系统性红斑狼疮", r"结缔组织病", r"干燥综合征", r"重叠综合征",
                  r"血管炎", r"多肌炎"],
    "肾脏疾病": [r"肾功能不全", r"慢性肾脏病[1-5期]*",
                r"急性肾[功能不全损伤衰竭]+", r"肾性贫血"],
    "肝脏疾病": [r"肝硬化(?:失代偿期)?", r"肝功能不全", r"(?:血吸虫性|乙型肝炎后)?肝硬化"],
    "间质性肺病": [r"间质性肺[炎病]", r"肺间质纤维化", r"类风湿性关节炎伴肺间质", r"抗合成酶综合征"],
    "骨质疏松骨折": [r"骨质疏松伴有病理性骨折", r"(?:陈旧性)?(?:胸椎|腰椎|椎体)(?:压缩性)?骨折",
                    r"(?:陈旧性)?股骨(?:颈|粗隆间)骨折", r"(?:陈旧性)?肋骨骨折"],
    "支气管扩张": [r"支气管扩张"],
    "肺部感染": [r"肺部感染", r"社区获得性肺炎", r"细菌性肺炎", r"重症肺炎",
                r"肺真菌感染", r"^肺炎$"],
    "呼吸衰竭": [r"(?:I|Ⅰ|Ⅱ|II|型)*呼吸衰竭"],
    "肺动脉高压": [r"肺动脉高压[中度重度轻度]*"],
    "贫血_其他": [r"(?:轻度|中度|重度|慢性失血性|肾性)?贫血", r"全血细胞减少"],
    "高血压": [r"(?:原发性)?高血压[病]?"],
    "心律失常": [r"(?:阵发性)?心房颤动", r"(?:房性|室性)?期前收缩",
                r"窦性心动(?:过缓|过速)", r"束支传导阻滞"],
    "心脏瓣膜病": [r"心脏瓣膜病", r"二尖瓣反流", r"三尖瓣关闭不全"],
    "动脉硬化": [r"动脉硬化", r"动脉粥样硬化", r"颈动脉斑块"],
    "高血脂": [r"高脂血症", r"高胆固醇血症", r"高甘油三酯血症"],
    "静脉血栓": [r"静脉血栓", r"深静脉血栓", r"肺栓塞"],
    "高尿酸血症": [r"高尿酸血症", r"痛风"],
    "甲状腺疾病": [r"甲状腺", r"甲亢", r"甲减", r"桥本"],
    "低蛋白血症/营养不良": [r"低蛋白血症", r"低白蛋白血症", r"营养不良", r"蛋白质营养不良"],
    "电解质紊乱": [r"电解质紊乱", r"低钾血症", r"高钾血症", r"低钠血症", r"高钠血症", r"低钙血症"],
    "胃炎_溃疡": [r"胃炎", r"胃溃疡", r"十二指肠溃疡"],
    "胆囊疾病": [r"胆囊炎", r"胆石症", r"胆囊结石"],
    "神经系统": [r"帕金森[病综合征]+", r"痴呆", r"脑萎缩", r"周围神经病"],
    "实体恶性肿瘤": [r"(?:甲状腺|肝|胰|肺|鼻咽)恶性肿瘤", r"癌", r"肿瘤转移"],
    "肺结节/肺占位": [r"肺结节", r"肺占位", r"肺占位性病变", r"肺部阴影", r"肺部肿物"],
    "肾囊肿/肾病变": [r"肾囊肿", r"单纯性肾囊肿", r"多囊肾", r"肾囊性病变", r"肾占位"],
    "肺结核": [r"(?:陈旧性|活动性)?肺结核", r"结核个人史"],
    "胸膜病变": [r"胸腔积液", r"胸膜[肥厚炎]+", r"心包[积液炎]+"],
}

TUMOR_SUBMAP = {
    "呼吸系统肿瘤": [r"肺癌", r"肺恶性肿瘤", r"支气管癌",
                    r"肺[腺鳞小大]细胞癌", r"非小细胞肺癌", r"小细胞肺癌"],
    "消化系统肿瘤": [r"胃癌", r"胃恶性肿瘤", r"结直肠癌", r"结肠癌", r"直肠癌",
                    r"食管癌", r"食管恶性肿瘤", r"肝癌", r"肝细胞癌", r"原发性肝癌",
                    r"胰腺癌", r"胰腺恶性肿瘤", r"胆管癌", r"胆囊癌"],
    "女性特有肿瘤": [r"乳腺癌", r"乳腺恶性肿瘤", r"宫颈癌", r"子宫颈癌",
                    r"卵巢癌", r"卵巢恶性肿瘤", r"子宫内膜癌", r"子宫体癌", r"子宫恶性肿瘤"],
    "血液系统肿瘤_子": [r"淋巴瘤", r"非霍奇金淋巴瘤", r"霍奇金淋巴瘤", r"白血病",
                       r"急性白血病", r"慢性白血病", r"多发性骨髓瘤",
                       r"骨髓增生异常综合征", r"MDS"],
    "泌尿系统肿瘤": [r"肾癌", r"肾细胞癌", r"肾盂癌", r"膀胱癌", r"膀胱恶性肿瘤",
                    r"前列腺癌", r"前列腺恶性肿瘤"],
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


BACI_WEIGHTS = {
    "血液系统肿瘤":  8, "肝脏疾病": 4, "慢阻肺": 3, "糖尿病": 3,
    "缺铁性贫血": 3, "充血性心衰": 3, "脑血管病": 2, "冠心病": 2,
    "结缔组织病": 2, "肾脏疾病": 2,
    "间质性肺病": 4, "呼吸衰竭": 3, "肺动脉高压": 3,
    "骨质疏松骨折": 3, "肺部感染": 2, "支气管扩张": 2, "贫血_其他": 1,
}

BACI_PROVENANCE = [
    ("血液系统肿瘤", "Haematological malignancy", 6, 8, "对应，权重不同"),
    ("肝脏疾病", "Liver disease", 4, 4, "对应且权重一致（注意RA4词典仅含肝硬化）"),
    ("慢阻肺", "COPD", 5, 3, "对应，权重不同"),
    ("糖尿病", "Diabetes mellitus", 3, 3, "对应且权重一致"),
    ("缺铁性贫血", "Iron deficiency anaemia", 3, 3, "对应且权重一致"),
    ("冠心病", "Ischaemic heart disease", 2, 2, "对应且权重一致"),
    ("结缔组织病", "Connective tissue disease", 3, 2, "对应，权重不同"),
    ("肺动脉高压", "Pulmonary hypertension", 3, 3, "原文条目（v7 归入'扩展条目'，应更正）"),
    ("充血性心衰", "—", None, 3, "非 BACI 条目（本研究新增）"),
    ("脑血管病", "—", None, 2, "非 BACI 条目（本研究新增）"),
    ("肾脏疾病", "—", None, 2, "非 BACI 条目（本研究新增）"),
    ("间质性肺病", "—", None, 4, "RA 扩展条目"),
    ("呼吸衰竭", "—", None, 3, "RA 扩展条目"),
    ("骨质疏松骨折", "—", None, 3, "RA 扩展条目"),
    ("肺部感染", "—", None, 2, "RA 扩展条目"),
    ("支气管扩张", "—", None, 2, "RA 扩展条目（BACI 以支气管扩张为研究人群而非条目）"),
    ("贫血_其他", "—", None, 1, "RA 扩展条目"),
    ("（RA-BACI 未纳入）", "Metastatic malignancy", 12, None, "原文条目，本研究未纳入"),
    ("（RA-BACI 未纳入）", "Cognitive impairment", 5, None, "原文条目，本研究未纳入"),
    ("（RA-BACI 未纳入）", "Inflammatory bowel disease", 4, None, "原文条目，本研究未纳入"),
    ("（RA-BACI 未纳入）", "Asthma", 3, None, "原文条目，本研究未纳入"),
    ("（RA-BACI 未纳入）", "Peripheral vascular disease", 2, None, "原文条目，本研究未纳入"),
]
PUB_WEIGHTS = dict(BACI_WEIGHTS)
PUB_WEIGHTS.update({"血液系统肿瘤": 6, "慢阻肺": 5, "结缔组织病": 3})

ORIG_ITEMS = {k: v for k, v in BACI_WEIGHTS.items()
              if k in ["血液系统肿瘤", "肝脏疾病", "慢阻肺", "糖尿病",
                       "缺铁性贫血", "充血性心衰", "脑血管病", "冠心病",
                       "结缔组织病", "肾脏疾病"]}
EXT_ITEMS  = {k: v for k, v in BACI_WEIGHTS.items() if k not in ORIG_ITEMS}
COMORBIDITY_COLS = list(BACI_WEIGHTS.keys())


def _age_weight_vec(age_series: pd.Series) -> pd.Series:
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


def risk_level(score: float) -> str:
    score = float(score)
    if score <= 0:    return "低危"
    elif score <= 5:  return "中危"
    elif score <= 10: return "高危"
    else:             return "极高危"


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


RA_PATTERN = r"类风湿[性]?关节炎|血清反应[阳阴]性[的]?类风湿"


# ----------------------------------------------------------------------------
# 1. 数据与逐次住院共病标志
# ----------------------------------------------------------------------------
def load_admissions(path: str) -> pd.DataFrame:
    """★ NEW: 增加文件存在性、列完整性检查，防止 pd.read_excel 抛出生硬的 IOError。"""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"输入数据文件不存在：{path}\n"
            f"请使用 --input 指定正确路径，或确认当前工作目录：{os.getcwd()}"
        )
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    missing = [c for c in ["住院号", "入院时间", "出院时间", "出院诊断", "年龄", "性别"]
               if c not in df.columns]
    if missing:
        raise KeyError(f"输入数据缺少必需列：{missing}\n实际列：{list(df.columns)}")
    df["入院时间"] = pd.to_datetime(df["入院时间"], errors="coerce")
    df["出院时间"] = pd.to_datetime(df["出院时间"], errors="coerce")
    return df


def add_admission_flags(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["住院号", "入院时间", "出院时间"]).reset_index(drop=True)
    print("  正在逐行提取共病（与 v7 相同的词典，请稍候）...")
    recs = d["出院诊断"].apply(extract_diseases)
    flags = pd.DataFrame({k: recs.apply(lambda s, _k=k: int(_k in s)) for k in ICD10_MAP}, index=d.index)
    return pd.concat([d, flags], axis=1)


# ----------------------------------------------------------------------------
# 2. 全病程患者级表（沿用 v7，仅用于描述性分析）
# ----------------------------------------------------------------------------
def build_patient_level(d: pd.DataFrame) -> pd.DataFrame:
    cum = d.groupby("住院号")[list(ICD10_MAP)].max().reset_index()
    first = (d[d["类风湿关节炎"] == 1].sort_values("入院时间").drop_duplicates("住院号", keep="first")
             [["住院号", "年龄", "性别", "住址", "入院时间", "出院时间", "科室"]]
             .rename(columns={"年龄": "基准年龄", "入院时间": "RA首诊日期"}))
    df_ra = cum.merge(first, on="住院号", how="inner")
    df_ra = df_ra[df_ra["类风湿关节炎"] == 1].copy().reset_index(drop=True)
    df_ra = df_ra.join(d.groupby("住院号").size().rename("住院次数"), on="住院号")
    age_w = _age_weight_vec(df_ra["基准年龄"])
    baci_c = _weighted_sum(df_ra, ORIG_ITEMS)
    ext_c = _weighted_sum(df_ra, EXT_ITEMS)
    df_ra["年龄权重"] = age_w.values
    df_ra["共病权重合计"] = _weighted_sum(df_ra, BACI_WEIGHTS).values
    df_ra["BACI原始"] = (baci_c + age_w).values.astype(float)
    df_ra["RA_BACI"] = (baci_c + ext_c + age_w).values.astype(float)
    df_ra["BACI风险分层"] = [risk_level(s) for s in df_ra["BACI原始"]]
    df_ra["RA_BACI风险分层"] = [risk_level(s) for s in df_ra["RA_BACI"]]
    df_ra["住院天数"] = (df_ra["出院时间"] - df_ra["RA首诊日期"]).dt.days.clip(lower=0)
    return df_ra


# ----------------------------------------------------------------------------
# 3. 逐次住院的 30 天再入院结局（v7 三步过滤的逐次版本）
# ----------------------------------------------------------------------------
def add_outcome(d: pd.DataFrame, window: int) -> pd.DataFrame:
    d = d.copy()
    g = d.groupby("住院号", sort=False)
    d["next_admit"] = g["入院时间"].shift(-1)
    d["next_dx"] = g["出院诊断"].shift(-1)
    d["gap"] = (d["next_admit"] - d["出院时间"]).dt.days
    cand = d["gap"].between(0, window)
    next_ra = d["next_dx"].fillna("").str.contains(RA_PATTERN, regex=True)
    pi = d[d["gap"].notna()].groupby("住院号")["gap"]
    regular = {pid for pid, grp in pi if is_regular_interval(grp)}
    d["is_regular_pt"] = d["住院号"].isin(regular)
    d["y"] = (cand & next_ra & ~d["is_regular_pt"]).astype(int)
    d["y_noreg"] = (cand & next_ra).astype(int)
    d["y_any"] = cand.astype(int)
    print(f"  [outcome] 候选(30天内任意再入院)={int(cand.sum())}  规律患者={len(regular)}  "
          f"主结局事件={int(d['y'].sum())} 次")
    return d


# ----------------------------------------------------------------------------
# 4. index 出院事件表（预测时间点 = index 出院；预测变量仅用当时及之前信息）
# ----------------------------------------------------------------------------
def build_index_table(d: pd.DataFrame, df_ra: pd.DataFrame, cfg: dict):
    window = cfg["window"]
    base_age = df_ra[["住院号", "基准年龄"]]
    x = d[d["住院号"].isin(set(df_ra["住院号"]))].copy()
    flow = [("RA cohort: all admissions", len(x), x["住院号"].nunique(), int(x["y"].sum()))]

    g = x.groupby("住院号", sort=False)
    comp_cols = COMORBIDITY_COLS
    cum = pd.DataFrame({f"cum_{k}": g[k].cummax() for k in comp_cols + ["类风湿关节炎"]}, index=x.index)
    x = pd.concat([x, cum], axis=1)
    x["n_prior_hosp"] = g.cumcount()
    x["los_index"] = (x["出院时间"] - x["入院时间"]).dt.days.clip(lower=0)
    x["age_index"] = x["年龄"]
    x["sex_male"] = (x["性别"].astype(str) == "男").astype(int)
    x = x.merge(base_age, on="住院号", how="left")

    x = x[x["cum_类风湿关节炎"] == 1].copy()
    flow.append(("Index discharges at/after first RA-coded admission", len(x), x["住院号"].nunique(), int(x["y"].sum())))

    bad = x["gap"] < 0
    flow.append(("Excluded: next admission overlaps index stay (invalid dates)", int(bad.sum()), None, None))
    x = x[~bad].copy()

    data_end = d["出院时间"].max()
    incomplete = (x["出院时间"] + pd.Timedelta(days=window) > data_end) & (x["y"] == 0)
    flow.append((f"Excluded: <{window} d follow-up and no event", int(incomplete.sum()), None, None))
    x = x[~incomplete].copy()

    if cfg["first_event_only"]:
        ce = x.groupby("住院号", sort=False)["y"].cumsum()
        keep = (ce - x["y"]) == 0
        flow.append(("Excluded: episodes after patient's first event", int((~keep).sum()), None, None))
        x = x[keep].copy()

    flags = pd.DataFrame({k: x[f"cum_{k}"] for k in comp_cols}, index=x.index)
    age_w = _age_weight_vec(x["基准年龄"])
    x["RA_BACI_t"] = (_weighted_sum(flags, BACI_WEIGHTS) + age_w).astype(float)
    x["BACI原始_t"] = (_weighted_sum(flags, ORIG_ITEMS) + age_w).astype(float)
    x["RA_BACI_pub_t"] = (_weighted_sum(flags, PUB_WEIGHTS) + age_w).astype(float)
    x["risk_tier"] = [risk_level(s) for s in x["RA_BACI_t"]]

    flow.append(("Eligible index discharges (analysis units)", len(x), x["住院号"].nunique(), int(x["y"].sum())))
    flow.append(("Patients with >=1 event", int(x.loc[x["y"] == 1, "住院号"].nunique()), None, None))
    flow_df = pd.DataFrame(flow, columns=["step", "n", "n_patients", "n_events"])
    return x.reset_index(drop=True), flow_df


def audit_no_leakage(ep: pd.DataFrame, d: pd.DataFrame, n=300, seed=1):
    s = ep.sample(min(n, len(ep)), random_state=seed)
    sub = d[d["住院号"].isin(set(s["住院号"]))]
    by = {pid: grp.reset_index(drop=True) for pid, grp in sub.groupby("住院号", sort=False)}
    bad = 0
    for _, r in s.iterrows():
        grp = by[r["住院号"]]
        k = int(r["n_prior_hosp"])
        if k >= len(grp) or grp.loc[k, "入院时间"] != r["入院时间"]:
            bad += 1; continue
        hist = grp.iloc[:k + 1]
        for name in COMORBIDITY_COLS:
            if int(hist[name].max()) != int(r[f"cum_{name}"]):
                bad += 1; break
    if bad:
        raise AssertionError(f"泄漏审计失败：{bad}/{len(s)} 条抽样记录与时间点不一致")
    print(f"  [audit] 泄漏审计通过：抽样 {len(s)} 个 index 出院，预测变量均仅来自出院当时及之前的住院。")


# ----------------------------------------------------------------------------
# 5. 模型、交叉验证、指标
# ----------------------------------------------------------------------------
def make_model(key: str, seed: int):
    """工厂函数：每次调用返回一个新的、未训练的模型实例。"""
    if key == "LR":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000, C=0.5, random_state=seed))
    if key == "RF":
        return RandomForestClassifier(n_estimators=200, max_depth=5,
                                      random_state=seed, n_jobs=-1)
    if key == "GB":
        return GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                          learning_rate=0.05, random_state=seed)
    raise ValueError(key)


def model_specs():
    util = ["age_index", "sex_male", "los_index", "n_prior_hosp"]
    comps = [f"cum_{k}" for k in COMORBIDITY_COLS]
    return [("M0 baseline (age, sex, LOS)", ["age_index", "sex_male", "los_index"], ["LR"]),
            ("M1 RA-BACI total score", ["RA_BACI_t"], ["LR"]),
            ("M2 RA-BACI + age/sex/LOS/prior hosp", ["RA_BACI_t"] + util, ["LR"]),
            ("M3 components + age/sex/LOS/prior hosp", comps + util, ["LR", "RF", "GB"]),
            ("M1b RA-BACI score with published BACI points (sensitivity)", ["RA_BACI_pub_t"], ["LR"])]


def oof_predictions(ep, cols, key, cfg):
    """★ NEW: 外层建 base 模型（携带 repeat 专属 seed）；内层 fold 用 clone() 独立训练；
    并新增单类结局与事件数不足的前置校验。"""
    X = ep[cols].to_numpy(dtype=float)
    y = ep["y"].to_numpy()
    grp = ep["住院号"].to_numpy()

    # 单类结局保护：无论 LR/RF/GB，只要结局只有一类就无法计算 AUC
    if len(np.unique(y)) < 2:
        raise ValueError(f"结局 y 只有单一类别（值：{np.unique(y)}），无法计算 AUC。")
    if int(y.sum()) < cfg["n_splits"]:
        raise ValueError(f"事件数（{int(y.sum())}）少于交叉验证折数（{cfg['n_splits']}），无法分层分组。")

    out = np.full((cfg["n_repeats"], len(ep)), np.nan)
    for r in range(cfg["n_repeats"]):
        seed = cfg["seed"] + r
        base_model = make_model(key, seed)                    # 每个 repeat 一次建基（保持 seed 多样性）
        cv = StratifiedGroupKFold(n_splits=cfg["n_splits"], shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, grp):
            if y[tr].sum() == 0 or y[te].sum() == 0:
                continue
            m = clone(base_model).fit(X[tr], y[tr])           # 每个 fold 独立 clone，杜绝状态污染
            out[r, te] = m.predict_proba(X[te])[:, 1]
    return out


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_stats(y, p):
    lp = _logit(p)
    slope = LogisticRegression(C=1e6, max_iter=2000).fit(lp.reshape(-1, 1), y).coef_[0, 0]
    try:
        citl = brentq(lambda a: np.sum(y - 1 / (1 + np.exp(-(a + lp)))), -10, 10)
    except ValueError:
        citl = np.nan
    return citl, slope


def thr_metrics(y, p, thr):
    pred = p >= thr
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    f = lambda a, b: a / b if b else np.nan  # noqa: E731
    return f(tp, tp + fn), f(tn, tn + fp), f(tp, tp + fp), f(tn, tn + fn)


def _cluster_idx(pid, n_boot, seed):
    codes, uniq = pd.factorize(pid)
    by = [np.where(codes == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([by[i] for i in pick])


def boot_ci(y, p, pid, n_boot, seed, fn=roc_auc_score):
    v = [fn(y[i], p[i]) for i in _cluster_idx(pid, n_boot, seed) if 0 < y[i].sum() < len(i)]
    return tuple(np.percentile(v, [2.5, 97.5])) if v else (np.nan, np.nan)


def paired_delta_auc(y, pa, pb, pid, n_boot, seed):
    base = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    v = []
    for i in _cluster_idx(pid, n_boot, seed):
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    lo, hi = np.percentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)
    return base, lo, hi


def evaluate(ep, oof, label, cfg):
    y = ep["y"].to_numpy(); pid = ep["住院号"].to_numpy()
    aucs = [roc_auc_score(y[~np.isnan(oof[r])], oof[r][~np.isnan(oof[r])]) for r in range(oof.shape[0])]
    p = np.nanmean(oof, axis=0); ok = ~np.isnan(p)
    y_, p_, pid_ = y[ok], p[ok], pid[ok]
    lo, hi = boot_ci(y_, p_, pid_, cfg["n_boot"], cfg["seed"])
    citl, slope = calibration_stats(y_, p_)
    fpr, tpr, thr = roc_curve(y_, p_)
    row = {"model": label, "n_obs": int(ok.sum()), "n_events": int(y_.sum()), "event_rate": y_.mean(),
           "AUC_pooled": roc_auc_score(y_, p_), "AUC_CI_lo": lo, "AUC_CI_hi": hi,
           "AUC_mean_over_repeats": np.mean(aucs), "AUC_SD_over_repeats": np.std(aucs),
           "PR_AUC": average_precision_score(y_, p_), "Brier": brier_score_loss(y_, p_),
           "calib_intercept": citl, "calib_slope": slope}
    for nm, t in [("Youden(exploratory)", thr[np.argmax(tpr - fpr)]),
                  ("P80", np.percentile(p_, 80)), ("P90", np.percentile(p_, 90))]:
        s, sp, pv, nv = thr_metrics(y_, p_, t)
        row.update({f"{nm}_thr": t, f"{nm}_sens": s, f"{nm}_spec": sp, f"{nm}_PPV": pv, f"{nm}_NPV": nv})
    return row, (y_, p_, pid_, ok)


# ----------------------------------------------------------------------------
# 6. 风险分层（index 时间点的 RA-BACI）
# ----------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, c - h), min(1.0, c + h)


def tier_table(ep):
    order = ["低危", "中危", "高危", "极高危"]; rows = []
    for lv in order:
        s = ep[ep["risk_tier"] == lv]
        n, k = len(s), int(s["y"].sum())
        lo, hi = wilson(k, n)
        rows.append({"tier": lv, "n_episodes": n, "n_patients": s["住院号"].nunique(), "events": k,
                     "rate": k / n if n else np.nan, "CI_lo": lo, "CI_hi": hi})
    t = pd.DataFrame(rows)
    tt = t[t["n_episodes"] > 0]
    sc = np.arange(len(tt), dtype=float); n = tt["n_episodes"].to_numpy(float); x = tt["events"].to_numpy(float)
    N, X = n.sum(), x.sum(); p = X / N
    var = p * (1 - p) * (np.sum(n * sc ** 2) - np.sum(n * sc) ** 2 / N)
    z = np.sum(sc * (x - n * p)) / np.sqrt(var) if var > 0 else np.nan
    t.attrs["trend_p"] = 2 * (1 - stats.norm.cdf(abs(z))) if var > 0 else np.nan
    return t


# ----------------------------------------------------------------------------
# 7. v7 式做法复现（诊断用）：证明 住院次数/全病程共病 对 AUC 的贡献
# ----------------------------------------------------------------------------
def legacy_check(df_ra: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    ev = d.groupby("住院号")["y"].any().astype(int).rename("再入院事件")
    z = df_ra.join(ev, on="住院号"); z["再入院事件"] = z["再入院事件"].fillna(0).astype(int)
    y = z["再入院事件"].to_numpy()
    # ★ NEW: 单类结局直接早返回（否则 cross_val_score 报生硬错误）
    if len(np.unique(y)) < 2:
        print(f"  [legacy] 结局只有单一类别（{np.unique(y)}），跳过 v7 复现诊断。")
        return pd.DataFrame(columns=["setting", "model", "AUC_mean", "AUC_sd"])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    feats = COMORBIDITY_COLS + ["基准年龄", "住院次数"]
    rows = []

    def run(cols, tag, scale_first=True):
        X = z[cols].fillna(0).to_numpy(float)
        if scale_first:
            X = StandardScaler().fit_transform(X)
        for nm, mdl in [("LR", LogisticRegression(max_iter=1000, C=0.5, random_state=42)),
                        ("RF", RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1)),
                        ("GB", GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42))]:
            # ★ NEW: 显式 clone，风格与 oof_predictions 一致
            s = cross_val_score(clone(mdl), X, y, cv=cv, scoring="roc_auc")
            rows.append({"setting": tag, "model": nm, "AUC_mean": s.mean(), "AUC_sd": s.std()})

    run(feats, "v7-style: patient-level, components + baseline age + TOTAL admissions")
    run(COMORBIDITY_COLS + ["基准年龄"], "same, but total admissions removed")
    rows.append({"setting": "TOTAL admissions alone (rank AUC, no model)", "model": "-",
                 "AUC_mean": roc_auc_score(y, z["住院次数"]), "AUC_sd": np.nan})
    X_raw = z[feats].fillna(0).to_numpy(float)
    s = cross_val_score(LogisticRegression(max_iter=1000, C=0.5, random_state=42),
                        X_raw, y, cv=cv, scoring="roc_auc")
    rows.append({"setting": "v7 Fig4-style LR on UNSCALED X (compare with scaled LR above)", "model": "LR",
                 "AUC_mean": s.mean(), "AUC_sd": s.std()})
    n_min = int(z.loc[y == 1, "住院次数"].min()) if y.sum() else np.nan
    print(f"  [legacy] 事件患者的最少住院次数 = {n_min}（事件定义要求存在下一次住院，故必然 ≥2）；"
          f"无事件患者中仅 1 次住院者占 {np.mean(z.loc[y == 0, '住院次数'] == 1) * 100:.1f}%")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 8. 模块12B 修正：P(X|贫血)/P(X)、RR、OR（v7 中 Lift 恒等于 1/P(贫血)）
# ----------------------------------------------------------------------------
def anemia_etiology_fixed(df_ra: pd.DataFrame) -> pd.DataFrame:
    A = df_ra["贫血_其他"] == 1
    rows = []
    for label, col in [("消化道相关（胃炎/溃疡）", "胃炎_溃疡"),
                       ("营养相关（低蛋白血症/营养不良）", "低蛋白血症/营养不良"),
                       ("血液系统肿瘤相关", "血液系统肿瘤")]:
        X = df_ra[col] == 1
        a, b, c, e = int((A & X).sum()), int((A & ~X).sum()), int((~A & X).sum()), int((~A & ~X).sum())
        p_a = a / (a + b) if a + b else np.nan; p_n = c / (c + e) if c + e else np.nan
        orr, pv = stats.fisher_exact([[a, b], [c, e]])
        rows.append({"病因亚组": label, "n(贫血∩X)": a, "P(X|贫血)%": 100 * p_a, "P(X|无贫血)%": 100 * p_n,
                     "P(X)% 全队列": 100 * X.mean(),
                     "Lift=P(X|贫血)/P(X)": p_a / X.mean() if X.mean() > 0 else np.nan,
                     "RR": p_a / p_n if p_n else np.nan, "OR": orr, "Fisher p": pv})
    resid = (A & (df_ra["胃炎_溃疡"] == 0) & (df_ra["低蛋白血症/营养不良"] == 0) & (df_ra["血液系统肿瘤"] == 0))
    rows.append({"病因亚组": "无上述伴随诊断的贫血（残余类，原'ACD'；仅报告计数，不做Lift）",
                 "n(贫血∩X)": int(resid.sum()), "P(X|贫血)%": 100 * resid.sum() / max(A.sum(), 1)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 9. 图
# ----------------------------------------------------------------------------
def _short_label(label: str) -> str:
    head = label.split(" ")[0]
    m = re.search(r"\[(\w+)\]", label)
    return f"{head}-{m.group(1)}" if head == "M3" and m else head


def figures(store, tiers, outdir):
    os.makedirs(outdir, exist_ok=True)                          # ★ NEW: 目录保护

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for label, (y, p, *_r) in store.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, lw=1.3, label=f"{_short_label(label)} (AUC {roc_auc_score(y, p):.2f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title="ROC (patient-grouped repeated CV)")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].grid(color="#E8E6E0", linewidth=0.7, zorder=0)
    for sp in ["top", "right"]:
        ax[0].spines[sp].set_visible(True)
    lim = 0.0
    for label, (y, p, *_r) in store.items():
        q = pd.qcut(p, 5, duplicates="drop")
        dd = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).mean()
        ax[1].plot(dd["p"], dd["y"], marker="o", ms=3, lw=1, label=_short_label(label))
        lim = max(lim, dd["p"].max(), dd["y"].max())
    lim = max(0.05, lim * 1.15)
    ax[1].plot([0, lim], [0, lim], "k--", lw=0.8)
    ax[1].set(xlim=(0, lim), ylim=(0, lim), xlabel="Mean predicted risk (quintiles)",
              ylabel="Observed event rate", title="Calibration")
    ax[1].legend(fontsize=7, loc="upper left")
    ax[1].grid(color="#E8E6E0", linewidth=0.7, zorder=0)
    for sp in ["top", "right"]:
        ax[1].spines[sp].set_visible(True)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_roc_calibration_OK.png"), dpi=300); plt.close(fig)

    en = {"低危": "Low", "中危": "Medium", "高危": "High", "极高危": "Very high"}
    t = tiers[tiers["n_episodes"] > 0]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(range(len(t)), t["rate"], color=["#27AE60", "#F39C12", "#E74C3C", "#8E44AD"][:len(t)], alpha=0.85)
    ax.errorbar(range(len(t)), t["rate"], yerr=[t["rate"] - t["CI_lo"], t["CI_hi"] - t["rate"]],
                fmt="none", ecolor="k", capsize=4)
    top = float(t["CI_hi"].max())
    for i, r in enumerate(t.itertuples()):
        ax.text(i, r.CI_hi + 0.01 * top, f"{r.rate * 100:.1f}%\n({r.events}/{r.n_episodes})",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, top * 1.35)
    ax.set_xticks(range(len(t))); ax.set_xticklabels([en[x] for x in t["tier"]])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_ylabel("30-day readmission rate per index discharge")
    ax.set_title(f"RA-BACI at index discharge; trend p={tiers.attrs.get('trend_p', np.nan):.2g}", fontsize=10)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(True)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_tiers_readmission_OK.png"), dpi=300); plt.close(fig)


def importance_table(ep):
    """★ NEW: 单类结局早期报错 + 一致使用 clone 隔离（虽然此处只训练一次）。"""
    cols = [f"cum_{k}" for k in COMORBIDITY_COLS] + ["age_index", "sex_male", "los_index", "n_prior_hosp"]
    X = ep[cols].to_numpy(float); y = ep["y"].to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("特征重要性计算需要结局变量有两种类别。")
    gb = clone(make_model("GB", CFG["seed"])).fit(X, y)         # 仅用于解释，不用于报告性能
    try:
        import shap
        sv = shap.TreeExplainer(gb).shap_values(X); sv = sv[1] if isinstance(sv, list) else sv
        imp, how = np.abs(sv).mean(axis=0), "mean|SHAP|"
    except Exception:
        imp, how = gb.feature_importances_, "GB impurity importance (shap not available)"
    t = pd.DataFrame({"feature": cols, "importance": imp, "method": how})
    t["BACI权重"] = [BACI_WEIGHTS.get(c.replace("cum_", ""), 0) for c in cols]
    return t.sort_values("importance", ascending=False).reset_index(drop=True)



# ----------------------------------------------------------------------------
# 9B. R1V9 新增分析(M2 系数、敏感性、稳定性、核查)
# ----------------------------------------------------------------------------
M2_TERMS = [("RA_BACI_t", "RA-BACI score at discharge", "per point"),
            ("los_index", "Index length of stay", "per day"),
            ("n_prior_hosp", "Prior hospitalisations", "per admission"),
            ("age_index", "Age at index", "per year"),
            ("sex_male", "Male sex", "male vs female")]
M2_COLS = [t[0] for t in M2_TERMS]

# 稿件 Supplemental Table S4 中的患者数 (N=1315),仅用于口径核对
MANUSCRIPT_S4 = {
    "血液系统肿瘤": 10, "肝脏疾病": 436, "慢阻肺": 42, "糖尿病": 291, "充血性心衰": 171,
    "脑血管病": 176, "冠心病": 63, "肾脏疾病": 80, "间质性肺病": 75, "呼吸衰竭": 43,
    "肺动脉高压": 20, "肺部感染": 405, "支气管扩张": 96, "贫血_其他": 403,
}


def _cluster_logit(data, cols, outcome="y"):
    X = sm.add_constant(data[cols].astype(float))
    fit = sm.Logit(data[outcome], X).fit(disp=0, maxiter=200, cov_type="cluster",
                                         cov_kwds={"groups": data["住院号"]})
    if not fit.mle_retvals["converged"]:
        raise RuntimeError(f"logistic 回归未收敛: {cols} / {outcome}")
    return fit


def top_patient(ep):
    return ep["住院号"].value_counts().index[0]


def m2_coefficients(ep):
    fit = _cluster_logit(ep, M2_COLS)
    ci = fit.conf_int()
    rows = []
    for col, label, unit in M2_TERMS:
        sd = ep[col].std(ddof=0)
        b, lo, hi = fit.params[col], ci.loc[col, 0], ci.loc[col, 1]
        rows.append({"feature": col, "predictor": label, "unit": unit, "std_beta": b * sd,
                     "OR": np.exp(b), "CI_lo": np.exp(lo), "CI_hi": np.exp(hi),
                     "OR_perSD": np.exp(b * sd), "SD_lo": np.exp(lo * sd),
                     "SD_hi": np.exp(hi * sd), "p": fit.pvalues[col]})
    return pd.DataFrame(rows)


def raba_ci_sensitivity(ep):
    d = ep.copy()
    d["log_prior"] = np.log1p(d["n_prior_hosp"])
    logged = [c if c != "n_prior_hosp" else "log_prior" for c in M2_COLS]
    without = [c for c in M2_COLS if c != "n_prior_hosp"]
    specs = [("Primary model (M2)", d, M2_COLS, "y"),
             ("Prior admissions log(1+n)", d, logged, "y"),
             ("Without prior admissions", d, without, "y"),
             ("Excluding highest-frequency patient", d[d["住院号"] != top_patient(d)], M2_COLS, "y")]
    if "is_regular_pt" in d.columns:
        specs.append(("Excluding regular-pattern patients", d[~d["is_regular_pt"].astype(bool)],
                      M2_COLS, "y"))
    specs += [("Outcome: no regular-pattern exclusion", d, M2_COLS, "y_noreg"),
              ("Outcome: any 30-day readmission", d, M2_COLS, "y_any")]
    rows = []
    for name, data, cols, outcome in specs:
        fit = _cluster_logit(data, cols, outcome)
        lo, hi = fit.conf_int().loc["RA_BACI_t"]
        rows.append({"analysis": name, "n": len(data), "events": int(data[outcome].sum()),
                     "OR": np.exp(fit.params["RA_BACI_t"]), "CI_lo": np.exp(lo),
                     "CI_hi": np.exp(hi), "p": fit.pvalues["RA_BACI_t"]})
    return pd.DataFrame(rows)


def m2_stability(ep, cfg):
    d = ep.copy()
    d["log_prior"] = np.log1p(d["n_prior_hosp"])
    m2 = ["RA_BACI_t", "age_index", "sex_male", "los_index", "n_prior_hosp"]
    logged = m2[:-1] + ["log_prior"]
    excl = d[d["住院号"] != top_patient(d)].reset_index(drop=True)
    specs = [("M0", excl, ["age_index", "sex_male", "los_index"], "refit without top patient"),
             ("M1", excl, ["RA_BACI_t"], "refit without top patient"),
             ("M2", excl, m2, "refit without top patient"),
             ("M2", d, logged, "log(1+prior admissions), all patients")]
    rows = []
    for model, data, cols, name in specs:
        row, _ = evaluate(data, oof_predictions(data, cols, "LR", cfg), model, cfg)
        rows.append({"model": model, "analysis": name, **{k: row[k] for k in (
            "n_obs", "n_events", "AUC_pooled", "AUC_CI_lo", "AUC_CI_hi", "Brier",
            "calib_intercept", "calib_slope")}})
    return pd.DataFrame(rows)


def clustered_trend_p(ep):
    score = ep["risk_tier"].map({"低危": 0, "中危": 1, "高危": 2, "极高危": 3})
    d = ep[["y", "住院号"]].assign(tier=score)
    return float(_cluster_logit(d, ["tier"]).pvalues["tier"])


def high_frequency_audit(ep, d=None, n_top=5):
    """出院次数最多的患者;原始数据模式下附出院诊断与下一次住院诊断,供病历核查。"""
    ids = ep["住院号"].value_counts().head(n_top).index
    cols = ["住院号", "入院时间", "出院时间", "n_prior_hosp", "RA_BACI_t", "y", "y_noreg", "y_any"]
    out = ep.loc[ep["住院号"].isin(ids), cols].copy()
    if d is not None:
        extra = d[["住院号", "入院时间", "出院诊断", "next_admit", "gap", "next_dx"]]
        out = out.merge(extra.drop_duplicates(["住院号", "入院时间"]),
                        on=["住院号", "入院时间"], how="left")
    return out.sort_values(["住院号", "入院时间"])


def dictionary_check(patient_flags, n_patients):
    rows = []
    for item in COMORBIDITY_COLS:
        if item not in patient_flags:
            continue
        n = int(patient_flags[item].sum())
        ref = MANUSCRIPT_S4.get(item)
        rows.append({"RA-BACI条目": item, "权重": BACI_WEIGHTS[item], "本脚本患者数": n,
                     "本脚本分母": n_patients, "稿件S4患者数(N=1315)": ref,
                     "差值": None if ref is None else n - ref,
                     "正则": " | ".join(ICD10_MAP[item])})
    return pd.DataFrame(rows)


def load_shared_dictionary(path):
    """只解析、不执行:从另一脚本中读取 ICD10_MAP 字面量。"""
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in tree.body:
        targets = getattr(node, "targets", [getattr(node, "target", None)])
        if any(getattr(t, "id", None) == "ICD10_MAP" for t in targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"{path} 中未找到可解析的 ICD10_MAP 字典")


def anemia_with_dictionary(d, df_ra, mapping):
    """用指定词典重算模块12B 所需的四个标志(全病程)。"""
    wanted = {"贫血_其他": ("贫血_其他", "贫血"), "胃炎_溃疡": ("胃炎_溃疡",),
              "低蛋白血症/营养不良": ("低蛋白血症/营养不良",), "血液系统肿瘤": ("血液系统肿瘤",)}
    flags = pd.DataFrame(index=d.index)
    for target, names in wanted.items():
        key = next((k for k in names if k in mapping), None)
        if key is None:
            raise KeyError(f"共享词典缺少类别: {names}")
        rx = re.compile("|".join(f"(?:{p})" for p in mapping[key]), re.IGNORECASE)
        flags[target] = d["出院诊断"].map(lambda s: int(isinstance(s, str) and any(
            rx.search(t.strip()) for t in re.split(r"[,，；;\n]", s) if t.strip())))
    flags["住院号"] = d["住院号"]
    cum = flags.groupby("住院号").max()
    return anemia_etiology_fixed(cum.loc[cum.index.isin(df_ra["住院号"])].reset_index())


def forest_figures(coef, sen, outdir):
    def base(n, height):
        fig = plt.figure(figsize=(9.5, height))
        ax = fig.add_axes([0.33, 0.18, 0.36, 0.72])
        ax.axvline(1, color="#666666", ls="--", lw=1)
        ax.set_ylim(n - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        return fig, ax

    def fmt_p(p):
        return "p<0.001" if p < 0.001 else f"p={p:.3f}"

    def row_text(ax, i, o, lo, hi, p):
        ax.text(1.05, i, f"{o:.2f} ({lo:.2f} to {hi:.2f}), {fmt_p(p)}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9, clip_on=False)

    fig, ax = base(len(coef), 3.4)
    for i, r in coef.iterrows():
        ax.plot([r.SD_lo, r.SD_hi], [i, i], color="#0072B2", lw=2)
        ax.plot(r.OR_perSD, i, "s", color="#0072B2", ms=7)
        row_text(ax, i, r.OR, r.CI_lo, r.CI_hi, r.p)
    ax.set_xscale("log")
    lo, hi = min(0.7, coef.SD_lo.min() * 0.95), max(2.0, coef.SD_hi.max() * 1.05)
    ax.set_xlim(lo, hi)
    ticks = [t for t in (0.5, 0.7, 1, 1.4, 2, 2.8, 4) if lo <= t <= hi]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(range(len(coef)), [f"{r.predictor} ({r.unit})" for r in coef.itertuples()], fontsize=9)
    ax.set_xlabel("Adjusted OR per 1 SD (95% CI), log scale", fontsize=9)
    ax.text(1.05, -0.8, "Adjusted OR per unit (95% CI)", transform=ax.get_yaxis_transform(),
            fontsize=9, fontweight="bold", clip_on=False)
    fig.savefig(os.path.join(outdir, "FigS11_M2_forest.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = base(len(sen), 0.45 * len(sen) + 0.9)
    for i, r in sen.iterrows():
        c = "#D55E00" if i == 0 else "#444444"
        ax.plot([r.CI_lo, r.CI_hi], [i, i], color=c, lw=2)
        ax.plot(r.OR, i, "s", color=c, ms=7)
        row_text(ax, i, r.OR, r.CI_lo, r.CI_hi, r.p)
    ax.set_xlim(min(0.9, sen.CI_lo.min() - 0.02), sen.CI_hi.max() + 0.02)
    ax.set_yticks(range(len(sen)), sen.analysis, fontsize=9)
    ax.set_xlabel("Adjusted OR per RA-BACI point (95% CI)", fontsize=9)
    fig.savefig(os.path.join(outdir, "Fig_RABACI_sensitivity.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_from_results(path):
    """从已导出的结果工作簿恢复 index 事件表(不含任何原始诊断文本)。"""
    ep = pd.read_excel(path, sheet_name="index出院事件表")
    flags = pd.DataFrame({k: ep[f"cum_{k}"] for k in COMORBIDITY_COLS})
    age_w = ep["RA_BACI_t"] - _weighted_sum(flags, BACI_WEIGHTS)
    if not age_w.isin([0, 1, 2, 3, 4]).all():
        raise ValueError("RA_BACI_t 与条目权重不一致,请确认结果文件与本脚本版本匹配。")
    ep["RA_BACI_pub_t"] = _weighted_sum(flags, PUB_WEIGHTS) + age_w
    ep["BACI原始_t"] = _weighted_sum(flags, ORIG_ITEMS) + age_w
    return ep


# ----------------------------------------------------------------------------
# 10. 主流程
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/cleaned_data_去除箭头标记_97523.xlsx")
    ap.add_argument("--outdir", default=CFG["outdir"])
    ap.add_argument("--from-results", help="从已导出的结果 xlsx 复算建模部分(无需原始数据)")
    ap.add_argument("--dict", help="含 ICD10_MAP 的描述性分析脚本(.py),用于模块12B")
    ap.add_argument("--first-event-only", action="store_true")
    ap.add_argument("--n-boot", type=int, default=CFG["n_boot"])
    ap.add_argument("--n-repeats", type=int, default=CFG["n_repeats"])
    a = ap.parse_args()

    # ★ NEW: 输入路径显式检查（load_admissions 也会再检查一次，但此处在主流程第一时间给出友好提示）
    if not a.from_results and not os.path.exists(a.input):
        print(f"[FATAL] 输入数据不存在：{a.input}")
        print(f"        请用 --input 指定正确路径，或确认当前工作目录：{os.getcwd()}")
        sys.exit(2)

    CFG.update(outdir=a.outdir, first_event_only=a.first_event_only,
               n_boot=a.n_boot, n_repeats=a.n_repeats)
    os.makedirs(CFG["outdir"], exist_ok=True)

    d = df_ra = flow = None
    if a.from_results:
        print("=" * 60); print(f"复算模式: {a.from_results}")
        ep = load_from_results(a.from_results)
        flow = pd.read_excel(a.from_results, sheet_name="预测流程表")
        print(flow.to_string(index=False))
    else:
        print("=" * 60); print("1. 数据与逐次住院共病标志")
        df = load_admissions(a.input)
        print(f"  原始记录数：{len(df):,}  唯一住院号：{df['住院号'].nunique():,}")
        d = add_admission_flags(df)

        print("\n2. 全病程患者级表（描述性，沿用 v7）")
        df_ra = build_patient_level(d)
        print(f"  RA 患者：{len(df_ra):,}；全病程 RA-BACI 均值 {df_ra['RA_BACI'].mean():.2f}")

        print("\n3. 逐次住院的 30 天再入院结局")
        d = add_outcome(d, CFG["window"])

        print("\n4. index 出院事件表（预测专用）")
        ep, flow = build_index_table(d, df_ra, CFG)
        audit_no_leakage(ep, d)
        print(flow.to_string(index=False))

    # ★ NEW: index 表为空/事件数不足时，主流程快速失败，避免后续深层嵌套异常
    if ep.empty:
        print("[FATAL] index 出院事件表为空，无法继续。")
        sys.exit(3)
    if int(ep["y"].sum()) < CFG["n_splits"]:
        print(f"[FATAL] 事件数（{int(ep['y'].sum())}）< 折数（{CFG['n_splits']}），无法分层分组。")
        sys.exit(3)

    n_ev = int(ep["y"].sum()); n_feat = len(COMORBIDITY_COLS) + 4
    print(f"  [EPV] 事件数={n_ev}；M3 候选变量={n_feat}；EPV≈{n_ev / n_feat:.1f}"
          f"{'（<10：M3 过拟合风险高，正文需如实讨论）' if n_ev / n_feat < 10 else ''}")

    print("\n5. 模型对比（患者分组重复交叉验证）")
    perf, store, oof_by = [], {}, {}
    for title, cols, algos in model_specs():
        for algo in algos:
            label = f"{title} [{algo}]"
            oof = oof_predictions(ep, cols, algo, CFG)
            row, packed = evaluate(ep, oof, label, CFG)
            perf.append(row); store[label] = packed; oof_by[label] = np.nanmean(oof, axis=0)
            print(f"  {label}: AUC={row['AUC_pooled']:.3f} ({row['AUC_CI_lo']:.3f}-{row['AUC_CI_hi']:.3f}) "
                  f"PR-AUC={row['PR_AUC']:.3f} Brier={row['Brier']:.4f} slope={row['calib_slope']:.2f}")
    perf = pd.DataFrame(perf)

    labels = list(store)
    def pick(prefix):
        return next(l for l in labels if l.startswith(prefix))
    y_all = ep["y"].to_numpy(); pid_all = ep["住院号"].to_numpy()
    ok = ~np.isnan(oof_by[labels[0]])
    delta = []
    for a_pref, b_pref in [("M1", "M0"), ("M2", "M0"), ("M2", "M1"),
                           ("M3 components + age/sex/LOS/prior hosp [GB]", "M2")]:
        la, lb = pick(a_pref), pick(b_pref)
        dd, lo, hi = paired_delta_auc(y_all[ok], oof_by[la][ok], oof_by[lb][ok],
                                      pid_all[ok], CFG["n_boot"], CFG["seed"])
        delta.append({"A": la, "B": lb, "delta_AUC(A-B)": dd, "CI_lo": lo, "CI_hi": hi})
        print(f"  ΔAUC {a_pref.split(' ')[0]} - {b_pref.split(' ')[0]} = {dd:+.3f} ({lo:+.3f}, {hi:+.3f})")
    delta = pd.DataFrame(delta)

    print("\n6. 风险分层（index 时间点的 RA-BACI）")
    tiers = tier_table(ep)
    print(tiers.to_string(index=False))
    print(f"  Cochran–Armitage 趋势 p = {tiers.attrs['trend_p']:.4g}（episode 水平，未调整患者内相关）")

    print("\n7. v7 式做法复现（诊断）")
    if a.from_results:
        legacy = pd.read_excel(a.from_results, sheet_name="v7式复现诊断")
        print("  复算模式:沿用输入文件中的结果。")
    else:
        legacy = legacy_check(df_ra, d)
    if not legacy.empty:
        print(legacy.to_string(index=False))

    print("\n8. 敏感性：不剔除规律组 / 任意 30 天再入院（M2 的 AUC）")
    sens = []
    for col, nm in [("y_noreg", "outcome without regular-pattern exclusion"),
                    ("y_any", "any 30-day readmission")]:
        e2 = ep.copy(); e2["y"] = e2[col]
        if e2["y"].sum() >= CFG["n_splits"]:
            oof = oof_predictions(e2, model_specs()[2][1], "LR", CFG)
            r, _ = evaluate(e2, oof, f"M2 [LR] | {nm}", CFG); sens.append(r)
            print(f"  {nm}: events={r['n_events']}, AUC={r['AUC_pooled']:.3f} "
                  f"({r['AUC_CI_lo']:.3f}-{r['AUC_CI_hi']:.3f})")
    sens = pd.DataFrame(sens)

    print("\n9. 模块12B（修正版）")
    if a.from_results:
        anem = pd.read_excel(a.from_results, sheet_name="12B修正版")
        print("  复算模式:沿用输入文件中的结果(本脚本词典口径)。")
    elif a.dict:
        anem = anemia_with_dictionary(d, df_ra, load_shared_dictionary(a.dict))
    else:
        anem = anemia_etiology_fixed(df_ra)
        print("  [注意] 未提供 --dict:贫血/胃炎口径为本脚本词典,可能与稿件描述性表格不一致。")
    print(anem.round(3).to_string(index=False))

    print("\n10. M2 系数、敏感性与稳定性(后两项为事后分析)")
    coef = m2_coefficients(ep)
    sen = raba_ci_sensitivity(ep)
    stab = m2_stability(ep, CFG)
    trend_cl = clustered_trend_p(ep)
    tiers["trend_p_episode"] = tiers.attrs["trend_p"]
    tiers["trend_p_cluster_robust"] = trend_cl
    audit = high_frequency_audit(ep, d)
    if a.from_results:
        flags = ep.groupby("住院号")[[f"cum_{k}" for k in COMORBIDITY_COLS]].max()
        flags.columns = COMORBIDITY_COLS
        dic = dictionary_check(flags, len(flags))
    else:
        dic = dictionary_check(df_ra, len(df_ra))
    for title, table in (("M2 系数", coef), ("RA-BACI 敏感性", sen), ("M2 稳定性", stab),
                         ("词典口径对照", dic.drop(columns="正则"))):
        print(f"\n  --- {title} ---")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n  分层趋势 p(患者聚类稳健)= {trend_cl:.4g}")
    forest_figures(coef, sen, CFG["outdir"])

    imp = importance_table(ep)
    print("\n  特征重要性前五：", ", ".join(imp["feature"].head(5)))
    figures(store, tiers, CFG["outdir"])

    out = os.path.join(CFG["outdir"], "RA_baci_results_R1V9.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        flow.to_excel(w, sheet_name="预测流程表", index=False)
        perf.to_excel(w, sheet_name="模型性能", index=False)
        delta.to_excel(w, sheet_name="ΔAUC", index=False)
        tiers.to_excel(w, sheet_name="风险分层再入院率", index=False)
        legacy.to_excel(w, sheet_name="v7式复现诊断", index=False)
        sens.to_excel(w, sheet_name="结局定义敏感性", index=False)
        imp.to_excel(w, sheet_name="特征重要性", index=False)
        
        # 图 7 / 校准图所需：各模型 5×5 重复交叉验证的平均 OOF 预测概率
        oof_df = ep[["住院号", "入院时间", "y"]].copy()
        for lab, v in oof_by.items():
            oof_df[lab.split(" [")[0].split(" ")[0] + ("-" + lab.split("[")[-1].rstrip("]") if lab.startswith("M3") else "")] = v
        oof_df.to_excel(w, sheet_name="OOF预测", index=False)
        
        pd.DataFrame(BACI_PROVENANCE,
                     columns=["RA-BACI条目", "已发表BACI条目(McDonnell 2016)",
                              "已发表点数", "RA-BACI点数", "状态"]
                     ).to_excel(w, sheet_name="BACI条目对照", index=False)
        # 图 S11 / S14 所需：全病程（描述性）RA-BACI 与住院天数，仅用于描述，不得用于预测
        df_ra[["住院号", "基准年龄", "住院次数", "住院天数", "BACI原始", "RA_BACI", "RA_BACI风险分层"]].to_excel(w, sheet_name="全病程RA_BACI(描述)", index=False)
        pd.DataFrame(BACI_PROVENANCE, columns=["RA-BACI条目", "已发表BACI条目(McDonnell 2016)", "已发表点数", "RA-BACI点数", "状态"]).to_excel(w, sheet_name="BACI条目对照", index=False)
        
        anem.to_excel(w, sheet_name="12B修正版", index=False)
        keep = ["住院号", "入院时间", "出院时间", "age_index", "sex_male",
                "los_index", "n_prior_hosp", "RA_BACI_t", "risk_tier",
                "y", "y_noreg", "y_any"] + [f"cum_{k}" for k in COMORBIDITY_COLS]
        keep += [c for c in ("is_regular_pt", "RA_BACI_pub_t", "基准年龄") if c in ep.columns]
        ep[keep].to_excel(w, sheet_name="index出院事件表", index=False)
        for name, table in (("M2系数", coef), ("RA_BACI敏感性", sen), ("M2稳定性", stab),
                            ("高频患者核查", audit), ("词典口径对照", dic)):
            table.to_excel(w, sheet_name=name, index=False)
            
            
    print(f"\n完成。结果已导出：{out}")
    print("提示：评分卡中的个体风险请使用分层观察率或校准后的 OOF 概率，"
          "不要再使用全样本内拟合的 GB 概率（P5）。")


if __name__ == "__main__":
    sys.exit(main())