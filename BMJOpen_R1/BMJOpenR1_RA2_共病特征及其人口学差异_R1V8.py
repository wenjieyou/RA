#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RA2_v8_revised.py —— 共病特征与人口学差异（BMJ Open 大修版 v8，完整可直接运行）

相对 RA2-v7 的修订：
  1) 性别差异：52 项共病逐项检验（期望频数<5 用 Fisher，否则 χ²），OR 附 Woolf 95%CI，并做 BH-FDR；
     性别特异项（前列腺增生/妇科良性病变）只报告患病率，不计算 OR（v7 出现 OR=0.00/nan）。
  2) 年龄趋势：v7 仅对 6 个年龄组的患病率做 Spearman（n=6，ρ=1.0 即 p=0），属于生态学描述。
     v8 保留该描述，并新增【患者水平】Logit（每增加 10 岁的 OR，95%CI，BH-FDR）。
  3) 骨质疏松"绝经分层"：数据没有绝经状态，改称"年龄<50 / ≥50 岁（绝经状态的年龄代理）"，并报告 OR 与 Fisher 检验。
  4) 共病数随年龄：ANOVA + 患者水平 Spearman。
  5) 词典、同步窗口、肿瘤口径全部来自 ra_shared_R1v8.py，与 RA1/RA3 一致。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import RA_shared_R1V8 as S

SEX_SPECIFIC = {"前列腺增生", "妇科良性病变"}
AGE_BINS = [-np.inf, 39, 49, 59, 69, 79, np.inf]
AGE_LABELS = ["≤39", "40~49", "50~59", "60~69", "70~79", "≥80"]


def sex_differences(coh: pd.DataFrame) -> pd.DataFrame:
    F, M = coh["性别_男"] == 0, coh["性别_男"] == 1
    rows = []
    for k in [k for k in S.ICD10_MAP if k != "类风湿关节炎"]:
        y = coh[k] == 1
        a, b = int((y & F).sum()), int((~y & F).sum())
        c, e = int((y & M).sum()), int((~y & M).sum())
        rec = {"共病": k, "类别": S.DISEASE_CATEGORY.get(k, ""), "女性n": a, "女性%": 100 * a / max(a + b, 1),
               "男性n": c, "男性%": 100 * c / max(c + e, 1)}
        if k in SEX_SPECIFIC:
            rec.update({"OR(女/男)": np.nan, "CI下": np.nan, "CI上": np.nan, "p": np.nan, "检验": "性别特异项，不检验"})
        else:
            o, lo, hi = S.or_ci(a, b, c, e)
            p, meth = S.two_group_test(a, b, c, e)
            rec.update({"OR(女/男)": o, "CI下": lo, "CI上": hi, "p": p, "检验": meth})
        rows.append(rec)
    t = pd.DataFrame(rows)
    t["q_BH"] = S.bh_fdr(t["p"])
    t["显著(q<0.05)"] = np.where(t["q_BH"] < 0.05, "是", np.where(t["p"].isna(), "—", "否"))
    return t.sort_values("p").reset_index(drop=True)


def age_trends(coh: pd.DataFrame) -> pd.DataFrame:
    coh = coh.copy()
    coh["age_band"] = pd.cut(coh["基准年龄"], AGE_BINS, labels=AGE_LABELS)
    rows = []
    for k in [k for k in S.ICD10_MAP if k != "类风湿关节炎"]:
        y = coh[k].astype(int)
        if y.sum() < 10:
            continue
        band = coh.groupby("age_band", observed=True)[k].mean() * 100
        rho, p_band = stats.spearmanr(np.arange(len(band)), band.values) if len(band) >= 3 else (np.nan, np.nan)
        X = pd.DataFrame({"age10": coh["基准年龄"] / 10.0, "male": coh["性别_男"]})
        try:
            m = sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=200)
            lo, hi = np.exp(m.conf_int().loc["age10"])
            orr, p = np.exp(m.params["age10"]), m.pvalues["age10"]
        except Exception:
            orr = lo = hi = p = np.nan
        rows.append({"共病": k, "总患病率%": 100 * y.mean(), **{f"{l}%": band.get(l, np.nan) for l in AGE_LABELS},
                     "Spearman ρ(6个年龄组,描述性)": rho, "p(6点)": p_band,
                     "OR/每增10岁(患者水平,校正性别)": orr, "CI下": lo, "CI上": hi, "p(患者水平)": p})
    t = pd.DataFrame(rows)
    t["q_BH(患者水平)"] = S.bh_fdr(t["p(患者水平)"])
    return t.sort_values("p(患者水平)").reset_index(drop=True)


def osteoporosis_age50_proxy(coh: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, mask in [("<50岁", coh["基准年龄"] < 50), ("≥50岁", coh["基准年龄"] >= 50)] + \
            [(f"{lo}–{lo + 9}岁", (coh["基准年龄"] >= lo) & (coh["基准年龄"] < lo + 10)) for lo in (50, 60, 70)]:
        s = coh[mask]
        F, M = s["性别_男"] == 0, s["性别_男"] == 1
        y = s["骨质疏松"] == 1
        a, b, c, e = int((y & F).sum()), int((~y & F).sum()), int((y & M).sum()), int((~y & M).sum())
        o, lo_, hi_ = S.or_ci(a, b, c, e)
        p, meth = S.two_group_test(a, b, c, e)
        rows.append({"年龄组(绝经状态的年龄代理)": label, "女性n": a + b, "女性骨质疏松%": 100 * a / max(a + b, 1),
                     "男性n": c + e, "男性骨质疏松%": 100 * c / max(c + e, 1), "OR(女/男)": o,
                     "CI下": lo_, "CI上": hi_, "p": p, "检验": meth})
    return pd.DataFrame(rows)


def comorbidity_burden_by_age(coh: pd.DataFrame):
    keys = [k for k in S.ICD10_MAP if k != "类风湿关节炎"]
    coh = coh.copy()
    coh["n_comorb"] = coh[keys].sum(axis=1)
    coh["age_band"] = pd.cut(coh["基准年龄"], AGE_BINS, labels=AGE_LABELS)
    g = coh.groupby("age_band", observed=True)["n_comorb"].agg(["count", "mean", "median", "std"]).reset_index()
    groups = [x["n_comorb"].values for _, x in coh.groupby("age_band", observed=True)]
    F, p = stats.f_oneway(*groups)
    rho, p_rho = stats.spearmanr(coh["基准年龄"], coh["n_comorb"])
    # 注：共病数同样受住院次数影响（记录机会），故再给出校正住院次数的线性回归系数
    X = pd.DataFrame({"age10": coh["基准年龄"] / 10, "male": coh["性别_男"], "adm": np.log1p(coh["住院次数"])})
    m = sm.OLS(coh["n_comorb"], sm.add_constant(X)).fit()
    summ = pd.DataFrame([{"ANOVA F": F, "ANOVA p": p, "Spearman ρ(患者水平)": rho, "p": p_rho,
                          "每增10岁共病数增加(校正性别/log住院次数)": m.params["age10"],
                          "CI下": m.conf_int().loc["age10", 0], "CI上": m.conf_int().loc["age10", 1]}])
    return g, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/cleaned_data_去除箭头标记_97523.xlsx")    
    ap.add_argument("--outdir", default="output_R1V8")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    print("=" * 66); print("1. 数据与 RA 队列")
    df = S.load_admissions(a.input)
    d = S.flag_admissions(df)
    coh = S.build_ra_cohort(d)
    print(f"  RA 患者 {len(coh):,}；女 {int((coh['性别_男'] == 0).sum())}；男 {int(coh['性别_男'].sum())}")

    print("\n2. 性别差异（BH-FDR）")
    sx = sex_differences(coh)
    print(f"  检验 {int(sx['p'].notna().sum())} 项；原始 p<0.05：{int((sx['p'] < 0.05).sum())}；q<0.05：{int((sx['q_BH'] < 0.05).sum())}")
    print(sx[["共病", "女性%", "男性%", "OR(女/男)", "CI下", "CI上", "p", "q_BH"]].head(8).round(3).to_string(index=False))

    print("\n3. 年龄趋势（患者水平 Logit + 6 点 Spearman 描述）")
    at = age_trends(coh)
    print(f"  患者水平 q<0.05 的共病：{int((at['q_BH(患者水平)'] < 0.05).sum())} / {len(at)}")
    print(at[["共病", "Spearman ρ(6个年龄组,描述性)", "OR/每增10岁(患者水平,校正性别)", "CI下", "CI上", "q_BH(患者水平)"]].head(6).round(3).to_string(index=False))

    print("\n4. 骨质疏松（年龄≥50 作为绝经状态的代理）")
    osp = osteoporosis_age50_proxy(coh); print(osp.round(3).to_string(index=False))

    print("\n5. 共病数随年龄")
    g, summ = comorbidity_burden_by_age(coh); print(g.round(2).to_string(index=False)); print(summ.round(3).to_string(index=False))

    out = os.path.join(a.outdir, "RA2_R1V8_results.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        sx.to_excel(w, sheet_name="性别差异_FDR", index=False)
        at.to_excel(w, sheet_name="年龄趋势_患者水平", index=False)
        osp.to_excel(w, sheet_name="骨质疏松_年龄50代理", index=False)
        g.to_excel(w, sheet_name="共病数×年龄组", index=False)
        summ.to_excel(w, sheet_name="共病数×年龄_检验", index=False)
    print(f"\n完成：{out}")


if __name__ == "__main__":
    sys.exit(main())
