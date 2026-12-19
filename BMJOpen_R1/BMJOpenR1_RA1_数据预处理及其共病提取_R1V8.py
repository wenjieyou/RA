#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RA1_v8_revised.py —— 数据预处理与共病提取（BMJ Open 大修版 v8，完整可直接运行）

沿用 RA1-v7 的病例识别、词典、全病程累计、基准年龄、再入院三步过滤；修订并替换 v7 中以下模块：

  【13A 同步诊断率】 v7 的分母是"全院有该共病的所有患者"（如高血压 30,404），分子只有 RA 患者，
        所以同步率被稀释到 1.6%；RA3 序列分析（分母=RA 队列）给出的是 85.1%。
        v8：分母=RA 队列内患该共病者；全文唯一定义 |首次出现日期−RA 首诊日期| ≤ 30 天，
        同时给出"同一次 RA 首诊住院内记录"的比例（说明同步多为首次接触时的既往诊断）。
  【13B 病情响应度】 住院次数是医疗利用代理，与"被记录到的诊断数"存在机械关联。
        v8：Logit(患病 ~ 住院次数 + 基准年龄 + 性别 + RA后观察年数)，BH-FDR；并报告 v7 口径（无观察年数）作对照。
  【13C 分区】 v7 规则"同步率≥50% OR 响应显著"导致 44/52 项落入同一区。
        v8：改为"医疗利用相关 / 无医疗利用相关 / 预设罕见"并单列同步率，不再暗示机制。
  【14】低蛋白血症 Lift：v7 正确（P(X|低蛋白)/P(X)），v8 补 RR/OR/CI 与 FDR。
  【15/16 肿瘤】 v7 有三种口径（89/43/92）。v8 统一：any_malignancy=ICD10_MAP 实体∪血液（主分析），
        部位用 TUMOR_SUBMAP + "其他/未分类实体瘤"，使亚类之和对得上；窄口径(43)仅作敏感性。
  【17 贫血病因】 v7 的 Lift 对四个亚组全为 1/P(贫血)=3.26（亚组定义为"贫血∩X"，恒等式）；
        且"高/低炎症"以 住院次数≥1(中位数) 划分，低组为空（NaN）。
        v8：P(X|贫血) vs P(X|无贫血)，RR/OR/Fisher/FDR；负担分组改用"除贫血病因项外的共病数"中位数。

"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import RA_shared_R1V8 as S


def sync_table(d: pd.DataFrame, coh: pd.DataFrame) -> pd.DataFrame:
    """RA 队列内：各共病首次出现日期相对 RA 首诊日期的同步率。"""
    ra_ids = set(coh["住院号"])
    x = d[d["住院号"].isin(ra_ids)].merge(coh[["住院号", "RA首诊日期"]], on="住院号")
    rows = []
    for dis in [k for k in S.ICD10_MAP if k != "类风湿关节炎"]:
        s = x[x[dis] == 1]
        if s.empty:
            continue
        first = s.sort_values("入院时间").drop_duplicates("住院号", keep="first").copy()
        first["delta"] = (first["入院时间"] - first["RA首诊日期"]).dt.days
        n = len(first)
        sync = int((first["delta"].abs() <= S.SYNC_DAYS).sum())
        same_adm = int((first["delta"] == 0).sum())
        rows.append({"共病": dis, "RA队列患病人数": n, f"同步(|Δt|≤{S.SYNC_DAYS}d)人数": sync,
                     "同步率%": 100 * sync / n, "同一RA首诊住院内记录%": 100 * same_adm / n,
                     "共病先于RA%": 100 * (first["delta"] < -S.SYNC_DAYS).mean(),
                     "RA先于共病%": 100 * (first["delta"] > S.SYNC_DAYS).mean()})
    return pd.DataFrame(rows).sort_values("同步率%", ascending=False).reset_index(drop=True)


def utilisation_association(coh: pd.DataFrame) -> pd.DataFrame:
    """住院次数（医疗利用）与各共病记录的关联：v7 口径 与 v8 口径（加 RA 后观察年数）+ BH-FDR。"""
    rows = []
    q99 = coh["住院次数"].quantile(0.99)
    base = pd.DataFrame({"adm": coh["住院次数"].clip(upper=q99), "age": coh["基准年龄"], "male": coh["性别_男"],
                         "fu": coh["RA后观察年数"]})
    for dis in [k for k in S.ICD10_MAP if k != "类风湿关节炎"]:
        y = coh[dis].astype(int)
        if y.sum() < 20 or y.mean() < 0.02:
            continue
        rec = {"共病": dis, "患病人数": int(y.sum())}
        for tag, cols in [("v7口径", ["adm", "age", "male"]), ("v8口径", ["adm", "age", "male", "fu"])]:
            try:
                m = sm.Logit(y, sm.add_constant(base[cols])).fit(disp=0, maxiter=200)
                lo, hi = np.exp(m.conf_int().loc["adm"])
                rec.update({f"OR/每多1次住院({tag})": np.exp(m.params["adm"]), f"CI下({tag})": lo, f"CI上({tag})": hi,
                            f"p({tag})": m.pvalues["adm"]})
            except Exception:
                rec.update({f"OR/每多1次住院({tag})": np.nan, f"CI下({tag})": np.nan, f"CI上({tag})": np.nan, f"p({tag})": np.nan})
        rows.append(rec)
    t = pd.DataFrame(rows)
    for tag in ["v7口径", "v8口径"]:
        t[f"q_BH({tag})"] = S.bh_fdr(t[f"p({tag})"])
    return t


def zones(coh, sync_df, util_df) -> pd.DataFrame:
    rare = {"寰枢椎脱位", "炎性肠病", "心脏传导阻滞", "鼻窦炎", "血液系统肿瘤"}
    sm_ = dict(zip(sync_df["共病"], sync_df["同步率%"]))
    qm = dict(zip(util_df["共病"], util_df["q_BH(v8口径)"]))
    rows = []
    for dis in [k for k in S.ICD10_MAP if k != "类风湿关节炎"]:
        if dis in rare:
            z = "预设罕见高价值"
        elif dis in qm:
            z = "医疗利用相关(q<0.05)" if qm[dis] < 0.05 else "无医疗利用相关"
        else:
            z = "未检验(患病<2%或<20人)"
        rows.append({"共病": dis, "患病率%": 100 * coh[dis].mean(), "n": int(coh[dis].sum()),
                     "同步率%": sm_.get(dis, np.nan), "q_BH(利用)": qm.get(dis, np.nan), "分区(描述性)": z})
    return pd.DataFrame(rows)


def hypoalbuminaemia_lift(coh: pd.DataFrame) -> pd.DataFrame:
    A = coh["低蛋白血症/营养不良"] == 1
    rows = []
    for dis in ["肺部感染", "实体恶性肿瘤", "贫血", "肾功能不全", "非肺感染", "心力衰竭", "间质性肺病", "支气管扩张",
                "血液系统肿瘤", "电解质紊乱"]:
        if dis not in coh:
            continue
        X = coh[dis] == 1
        a, b, c, e = int((A & X).sum()), int((A & ~X).sum()), int((~A & X).sum()), int((~A & ~X).sum())
        rr, lo, hi = S.rr_ci(a, b, c, e)
        p, meth = S.two_group_test(a, b, c, e)
        rows.append({"伴发病": dis, "P(X|低蛋白)%": 100 * a / max(a + b, 1), "P(X|无低蛋白)%": 100 * c / max(c + e, 1),
                     "P(X)%全队列": 100 * X.mean(), "Lift=P(X|A)/P(X)": (a / max(a + b, 1)) / X.mean() if X.mean() else np.nan,
                     "RR": rr, "RR_CI下": lo, "RR_CI上": hi, "p": p, "检验": meth})
    t = pd.DataFrame(rows)
    t["q_BH"] = S.bh_fdr(t["p"])
    return t


def tumour_module(coh: pd.DataFrame, d: pd.DataFrame):
    """统一肿瘤口径：主分析=any_malignancy（ICD10_MAP 实体∪血液）。"""
    n = len(coh)
    sites = [f"T_{k}" for k in S.TUMOR_SUBMAP] + ["T_其他/未分类实体瘤"]
    site_tab = pd.DataFrame({"部位亚类": [s[2:] for s in sites], "人数": [int(coh[s].sum()) for s in sites]})
    site_tab["占队列%"] = 100 * site_tab["人数"] / n
    summary = {"any_malignancy(主口径)": int(coh["any_malignancy"].sum()),
               "窄口径(TUMOR_SUBMAP命中; v7的'43')": int(coh["any_malignancy_narrow"].sum()),
               "实体恶性肿瘤": int(coh["实体恶性肿瘤"].sum()), "血液系统肿瘤": int(coh["血液系统肿瘤"].sum())}
    # 时序：肿瘤首诊 vs RA 首诊
    ra_ids = set(coh.loc[coh["any_malignancy"] == 1, "住院号"])
    x = d[d["住院号"].isin(ra_ids) & ((d["实体恶性肿瘤"] == 1) | (d["血液系统肿瘤"] == 1))]
    x = x.sort_values("入院时间").drop_duplicates("住院号", keep="first").merge(coh[["住院号", "RA首诊日期"]], on="住院号")
    x["delta"] = (x["入院时间"] - x["RA首诊日期"]).dt.days
    seq = pd.DataFrame({"类别": ["同步(|Δt|≤30d)", "RA先(>30d)", "肿瘤先(<-30d)"],
                        "人数": [int((x["delta"].abs() <= S.SYNC_DAYS).sum()), int((x["delta"] > S.SYNC_DAYS).sum()),
                                 int((x["delta"] < -S.SYNC_DAYS).sum())]})
    seq["占比%"] = 100 * seq["人数"] / max(seq["人数"].sum(), 1)
    # Logit：主口径 与 窄口径
    lg = []
    for tag, col in [("主口径 any_malignancy", "any_malignancy"), ("窄口径 TUMOR_SUBMAP", "any_malignancy_narrow")]:
        y = coh[col].astype(int)
        X = pd.DataFrame({"年龄(每岁)": coh["基准年龄"], "男性": coh["性别_男"],
                          "住院次数(医疗利用)": coh["住院次数"].clip(upper=coh["住院次数"].quantile(0.99)),
                          "RA后观察年数": coh["RA后观察年数"]})
        try:
            m = sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=200)
            ci = np.exp(m.conf_int())
            for v in X.columns:
                lg.append({"口径": tag, "N肿瘤": int(y.sum()), "变量": v, "OR": np.exp(m.params[v]),
                           "CI下": ci.loc[v, 0], "CI上": ci.loc[v, 1], "p": m.pvalues[v],
                           "PseudoR2": m.prsquared})
        except Exception as e:
            lg.append({"口径": tag, "N肿瘤": int(y.sum()), "变量": f"拟合失败:{type(e).__name__}"})
    return pd.DataFrame([summary]).T.rename(columns={0: "人数"}), site_tab, seq, pd.DataFrame(lg)


def anaemia_module(coh: pd.DataFrame):
    """贫血病因亚组（修正 Lift 恒等式）。贫血口径：ICD10_MAP['贫血']（RA1/RA2 同口径，403 人）。"""
    A = coh["贫血"] == 1
    defs = [("消化道出血/损伤相关", "胃炎_溃疡"), ("营养不良相关", "低蛋白血症/营养不良"), ("血液病/骨髓受累相关", "血液系统肿瘤")]
    rows = []
    for label, col in defs:
        X = coh[col] == 1
        a, b, c, e = int((A & X).sum()), int((A & ~X).sum()), int((~A & X).sum()), int((~A & ~X).sum())
        rr, lo, hi = S.rr_ci(a, b, c, e)
        orr, olo, ohi = S.or_ci(a, b, c, e)
        p, meth = S.two_group_test(a, b, c, e)
        rows.append({"病因亚组(X)": label, "n(贫血∩X)": a, "P(X|贫血)%": 100 * a / max(a + b, 1),
                     "P(X|无贫血)%": 100 * c / max(c + e, 1), "P(X)%全队列": 100 * X.mean(),
                     "Lift=P(X|贫血)/P(X)": (a / max(a + b, 1)) / X.mean() if X.mean() else np.nan,
                     "RR": rr, "RR_CI下": lo, "RR_CI上": hi, "OR": orr, "OR_CI下": olo, "OR_CI上": ohi, "p": p, "检验": meth})
    t = pd.DataFrame(rows)
    t["q_BH"] = S.bh_fdr(t["p"])
    resid = A & (coh["胃炎_溃疡"] == 0) & (coh["低蛋白血症/营养不良"] == 0) & (coh["血液系统肿瘤"] == 0)
    # 负担分组：除上述病因项和贫血本身外的共病数，中位数分高/低（v7 用 住院次数≥1 作中位数，低组为空）
    excl = {"贫血", "胃炎_溃疡", "低蛋白血症/营养不良", "血液系统肿瘤", "类风湿关节炎"}
    burden = coh[[k for k in S.ICD10_MAP if k not in excl]].sum(axis=1)
    med = burden[A].median()
    hi_b = burden > med
    burd = []
    for label, col in defs:
        X = coh[col] == 1
        a, b = int((A & X & hi_b).sum()), int((A & ~X & hi_b).sum())
        c, e = int((A & X & ~hi_b).sum()), int((A & ~X & ~hi_b).sum())
        p, meth = S.two_group_test(a, b, c, e)
        burd.append({"病因亚组(X)": label, "高负担组患病率%(贫血内)": 100 * a / max(a + b, 1),
                     "低负担组患病率%(贫血内)": 100 * c / max(c + e, 1), "p": p, "检验": meth})
    burd = pd.DataFrame(burd)
    burd["q_BH"] = S.bh_fdr(burd["p"])
    note = pd.DataFrame([{"贫血人数": int(A.sum()), "占队列%": 100 * A.mean(), "残余类(无上述伴随诊断)": int(resid.sum()),
                          "负担中位数(贫血内)": float(med)}])
    return t, burd, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/cleaned_data_去除箭头标记_97523.xlsx")    
    ap.add_argument("--outdir", default="output_R1V8")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    print("=" * 66); print("1. 数据与病例识别")
    df = S.load_admissions(a.input)    
    print(f"  记录 {len(df):,}；住院号 {df['住院号'].nunique():,}")
    d = S.flag_admissions(df)
    coh = S.build_ra_cohort(d)
    n_ra_adm = int(d["类风湿关节炎"].sum())
    print(f"  RA 标志住院 {n_ra_adm:,} 次；RA 患者 {len(coh):,} 人（女 {100 * (1 - coh['性别_男'].mean()):.1f}%，"
          f"基准年龄均值 {coh['基准年龄'].mean():.1f}）")

    print("\n2. 共病患病率（Wilson 95%CI）")
    prev = []
    for k in S.ICD10_MAP:
        if k == "类风湿关节炎":
            continue
        n = int(coh[k].sum()); lo, hi = S.wilson(n, len(coh))
        prev.append({"共病": k, "类别": S.DISEASE_CATEGORY.get(k, ""), "n": n, "患病率%": 100 * n / len(coh),
                     "CI下%": 100 * lo, "CI上%": 100 * hi})
    prev = pd.DataFrame(prev).sort_values("患病率%", ascending=False).reset_index(drop=True)
    print(prev.head(8).round(1).to_string(index=False))

    print("\n3. 再入院结局流程（'非计划'为代理定义：下次诊断含RA 且 非规律间隔）")
    d, flow = S.add_readmission_outcome(d)
    ev_pat = d.loc[d["y"] == 1, "住院号"].nunique()
    print(f"  {flow}；事件患者 {ev_pat}")
    flow_df = pd.DataFrame([flow])

    print("\n4. 【13A】同步率（分母=RA 队列）")
    sync_df = sync_table(d, coh)
    print(sync_df.head(6).round(1).to_string(index=False))

    print("\n5. 【13B】医疗利用关联（v7 口径 与 加观察年数口径；BH-FDR）")
    util_df = utilisation_association(coh)
    n_sig7 = int((util_df["q_BH(v7口径)"] < 0.05).sum()); n_sig8 = int((util_df["q_BH(v8口径)"] < 0.05).sum())
    print(f"  检验 {len(util_df)} 项；q<0.05：v7 口径 {n_sig7} 项，v8 口径 {n_sig8} 项")

    print("\n6. 【13C】描述性分区")
    zone_df = zones(coh, sync_df, util_df)
    print(zone_df["分区(描述性)"].value_counts().to_string())

    print("\n7. 【14】低蛋白血症伴发（含 RR/CI/FDR）")
    lift14 = hypoalbuminaemia_lift(coh)
    print(lift14.head(5).round(2).to_string(index=False))

    print("\n8. 【15/16】肿瘤（统一口径）")
    tsum, tsite, tseq, tlogit = tumour_module(coh, d)
    print(tsum.to_string()); print(tseq.round(1).to_string(index=False))

    print("\n9. 【17】贫血病因（修正版）")
    an_t, an_b, an_note = anaemia_module(coh)
    print(an_t[["病因亚组(X)", "n(贫血∩X)", "P(X|贫血)%", "P(X|无贫血)%", "Lift=P(X|贫血)/P(X)", "RR", "p"]].round(2).to_string(index=False))

    out = os.path.join(a.outdir, "RA1_R1V8_results.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        pd.DataFrame({"指标": ["RA标志住院次数", "RA患者数", "女性%", "基准年龄均值", "基准年龄中位数"],
                      "值": [n_ra_adm, len(coh), 100 * (1 - coh["性别_男"].mean()), coh["基准年龄"].mean(),
                             coh["基准年龄"].median()]}).to_excel(w, sheet_name="队列概况", index=False)
        prev.to_excel(w, sheet_name="共病患病率_CI", index=False)
        flow_df.to_excel(w, sheet_name="再入院流程计数", index=False)
        sync_df.to_excel(w, sheet_name="13A同步率_RA队列", index=False)
        util_df.to_excel(w, sheet_name="13B医疗利用关联_FDR", index=False)
        zone_df.to_excel(w, sheet_name="13C描述性分区", index=False)
        lift14.to_excel(w, sheet_name="14低蛋白血症", index=False)
        tsum.to_excel(w, sheet_name="16肿瘤口径汇总")
        tsite.to_excel(w, sheet_name="16肿瘤部位亚类", index=False)
        tseq.to_excel(w, sheet_name="16肿瘤时序", index=False)
        tlogit.to_excel(w, sheet_name="16肿瘤Logit", index=False)
        an_t.to_excel(w, sheet_name="17贫血病因_修正", index=False)
        an_b.to_excel(w, sheet_name="17贫血病因×负担", index=False)
        an_note.to_excel(w, sheet_name="17备注", index=False)
        coh.drop(columns=[c for c in ["科室"] if c in coh]).to_excel(w, sheet_name="RA患者宽表", index=False)
    print(f"\n完成：{out}")


if __name__ == "__main__":
    sys.exit(main())
