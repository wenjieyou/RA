#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RA3_v8_revised.py —— RA 共病序列分析 + 共病网络（BMJ Open 大修版 v8，完整可直接运行）

相对 RA3-v7 的修订（针对审稿意见 R1-8/9/10/11 及次要意见）：
  A. 词典：v7 的 RA3 内嵌的是旧版 43 类词典（12–13 项正则与 RA1-v7 不同），本文件改用 ra_shared_v8（=RA1-v7，53 类）。
  B. "同步"全文只有一个定义：|首次出现日期 − RA 首诊日期| ≤ 30 天，并同时给出"同一次 RA 首诊住院内记录"的比例。
  C. 序列分析的左删失（回溯期）敏感性：数据库观察窗口之前的诊断看不到，"共病先于 RA"必然被低估、"同步"被高估。
     除全队列外，另报告：①有回溯期者（RA 首诊前至少有 1 次住院）；②≥2 次住院者；③RA 后观察≥1 年者。
     结论措辞应为"首次被记录的先后"，而非发病先后。
  D. 网络：v7 只用全院人群（n=70,962）。v8 同时做 RA 队列本身的敏感性网络，并比较两者：
     边级条件概率/Lift 的 Spearman 相关、Top-K 边重合度（Jaccard）、RA 内 Lift 的 bootstrap 95%CI 是否排除全院值。
     输出用语为"共现(co-occurrence)"，不使用"cascade/trajectory"。
  F. 新增：导出 '状态转移矩阵(%)' / '(计数)' 两个工作表（补充图 S7 的数据），用 RA_figures_v8.py 画图。
  E. v7 RA3 网络的图9（贫血病因 Lift）把 RA 队列内的亚组人数(148/200/7/137)除以全院贫血人数(15,042)，
     且 Lift 恒等于 1/P(贫血)=4.718，应删除；肿瘤子类图8 在全院只匹配到血液系统（其余=0），同样应删除或重做。

"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import RA_shared_R1V8 as S

try:
    from mlxtend.frequent_patterns import apriori, association_rules
except Exception:  # pragma: no cover
    apriori = association_rules = None

# 网络节点：排除 RA 本身、偶然共病对照组、预设罕见项（患病率极低、不适合支持度阈值）、肿瘤标记物
NETWORK_EXCLUDE = {"类风湿关节炎", "前列腺增生", "肝脏良性占位", "泌尿系结石", "脊柱退行性病变", "妇科良性病变",
                   "寰枢椎脱位", "炎性肠病", "心脏传导阻滞", "鼻窦炎", "肿瘤标记物异常"}
MIN_SUPPORT, MIN_CONF, MIN_LIFT, MAX_LEN = 0.05, 0.20, 1.2, 3       # 同 RA3-v7


# ---------------------------------------------------------------------------
# A. 序列分析
# ---------------------------------------------------------------------------
def first_occurrence_table(d: pd.DataFrame, coh: pd.DataFrame) -> pd.DataFrame:
    ra_ids = set(coh["住院号"])
    x = d[d["住院号"].isin(ra_ids)].merge(coh[["住院号", "RA首诊日期", "回溯天数", "住院次数", "RA后观察年数"]], on="住院号")
    rows = []
    for dis in [k for k in S.ICD10_MAP if k != "类风湿关节炎"]:
        s = x[x[dis] == 1]
        if s.empty:
            continue
        f = s.sort_values("入院时间").drop_duplicates("住院号", keep="first").copy()
        f["共病"] = dis
        f["delta"] = (f["入院时间"] - f["RA首诊日期"]).dt.days
        rows.append(f[["住院号", "共病", "delta", "回溯天数", "住院次数", "RA后观察年数"]])
    ev = pd.concat(rows, ignore_index=True)
    ev["顺序"] = np.where(ev["delta"].abs() <= S.SYNC_DAYS, "同步",
                        np.where(ev["delta"] > 0, "RA先", "共病先"))
    ev["同一RA首诊住院"] = (ev["delta"] == 0)
    return ev


def sequence_summary(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dis, g in ev.groupby("共病"):
        n = len(g)
        rec = {"共病": dis, "总例": n}
        for lab in ["RA先", "共病先", "同步"]:
            k = int((g["顺序"] == lab).sum()); lo, hi = S.wilson(k, n)
            rec.update({f"{lab}n": k, f"{lab}%": 100 * k / n, f"{lab}_CI下%": 100 * lo, f"{lab}_CI上%": 100 * hi})
        rec["同一RA首诊住院内记录%"] = 100 * g["同一RA首诊住院"].mean()
        rec["RA先中位间隔(年)"] = g.loc[g["顺序"] == "RA先", "delta"].median() / 365.25 if (g["顺序"] == "RA先").any() else np.nan
        rec["共病先中位间隔(年)"] = -g.loc[g["顺序"] == "共病先", "delta"].median() / 365.25 if (g["顺序"] == "共病先").any() else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("总例", ascending=False).reset_index(drop=True)


def sequence_sensitivity(ev: pd.DataFrame) -> pd.DataFrame:
    subsets = {"全队列(主分析)": ev,
               "有回溯期(RA首诊前至少有1次住院)": ev[ev["回溯天数"] > 0],
               "≥2次住院": ev[ev["住院次数"] >= 2],
               "RA后观察≥1年": ev[ev["RA后观察年数"] >= 1]}
    rows = []
    for name, g in subsets.items():
        n = len(g)
        rec = {"子集": name, "共病-患者对数": n, "患者数": g["住院号"].nunique()}
        for lab in ["RA先", "共病先", "同步"]:
            rec[f"{lab}%"] = 100 * (g["顺序"] == lab).mean() if n else np.nan
        rec["同一RA首诊住院内记录%"] = 100 * g["同一RA首诊住院"].mean() if n else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# B. 网络：全院 vs RA 队列
# ---------------------------------------------------------------------------
def person_matrix(d: pd.DataFrame, ids=None) -> pd.DataFrame:
    cols = [k for k in S.ICD10_MAP if k not in NETWORK_EXCLUDE]
    m = d.groupby("住院号")[cols].max().astype(bool)
    if ids is not None:
        m = m.loc[m.index.isin(ids)]
    return m


def mine_rules(m: pd.DataFrame, min_support=MIN_SUPPORT) -> pd.DataFrame:
    if apriori is None:
        raise RuntimeError("请先 pip install mlxtend")
    fi = apriori(m, min_support=min_support, use_colnames=True, max_len=MAX_LEN)
    if fi.empty:
        return pd.DataFrame()
    r = association_rules(fi, metric="lift", min_threshold=MIN_LIFT)
    r = r[r["confidence"] >= MIN_CONF].copy()
    r["前件"] = r["antecedents"].map(lambda x: " + ".join(sorted(x)))
    r["后件"] = r["consequents"].map(lambda x: " + ".join(sorted(x)))
    return r.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)[
        ["前件", "后件", "support", "confidence", "lift"]]


def pair_table(m: pd.DataFrame, min_n=20) -> pd.DataFrame:
    """所有有序对 A→B：条件概率 P(B|A) 与 Lift。"""
    X = m.to_numpy(dtype=np.int32)
    n = len(m)
    cnt = X.sum(0)
    co = X.T @ X
    cols = list(m.columns)
    rows = []
    for i, j in itertools.permutations(range(len(cols)), 2):
        if cnt[i] < min_n or cnt[j] == 0:
            continue
        p_ba = co[i, j] / cnt[i]
        rows.append({"A": cols[i], "B": cols[j], "nA": int(cnt[i]), "nAB": int(co[i, j]),
                     "P(B|A)": p_ba, "lift": p_ba / (cnt[j] / n)})
    return pd.DataFrame(rows)


def bootstrap_pair_lift_ci(m: pd.DataFrame, pairs: pd.DataFrame, n_boot=500, seed=7):
    rng = np.random.default_rng(seed)
    X = m.to_numpy(dtype=np.int32); n = len(X)
    idx = {c: i for i, c in enumerate(m.columns)}
    ai = np.array([idx[a] for a in pairs["A"]]); bi = np.array([idx[b] for b in pairs["B"]])
    lifts = np.empty((n_boot, len(pairs)))
    for t in range(n_boot):
        s = X[rng.integers(0, n, n)]
        cnt = s.sum(0).astype(float)
        co = s.T @ s
        with np.errstate(divide="ignore", invalid="ignore"):
            lifts[t] = (co[ai, bi] / cnt[ai]) / (cnt[bi] / n)
    return np.nanpercentile(lifts, 2.5, axis=0), np.nanpercentile(lifts, 97.5, axis=0)


def compare_networks(m_hosp: pd.DataFrame, m_ra: pd.DataFrame, n_boot: int, topk=(20, 30)):
    ph = pair_table(m_hosp, min_n=20).rename(columns={"nA": "nA_hosp", "nAB": "nAB_hosp", "P(B|A)": "P(B|A)_hosp", "lift": "lift_hosp"})
    pr = pair_table(m_ra, min_n=20).rename(columns={"nA": "nA_RA", "nAB": "nAB_RA", "P(B|A)": "P(B|A)_RA", "lift": "lift_RA"})
    cmp_ = ph.merge(pr, on=["A", "B"], how="inner")
    lo, hi = bootstrap_pair_lift_ci(m_ra, cmp_[["A", "B"]], n_boot=n_boot)
    cmp_["lift_RA_CI下"], cmp_["lift_RA_CI上"] = lo, hi
    cmp_["RA相对全院"] = np.where(cmp_["lift_hosp"] < cmp_["lift_RA_CI下"], "RA内更强(放大)",
                              np.where(cmp_["lift_hosp"] > cmp_["lift_RA_CI上"], "RA内更弱(减弱)", "无显著差异"))
    metrics = {"可比有序对数": len(cmp_),
               "Spearman ρ(条件概率 全院 vs RA)": stats.spearmanr(cmp_["P(B|A)_hosp"], cmp_["P(B|A)_RA"])[0],
               "Spearman ρ(Lift 全院 vs RA)": stats.spearmanr(cmp_["lift_hosp"], cmp_["lift_RA"])[0]}
    for k in topk:
        th = set(map(tuple, cmp_.nlargest(k, "lift_hosp")[["A", "B"]].values))
        tr = set(map(tuple, cmp_.nlargest(k, "lift_RA")[["A", "B"]].values))
        metrics[f"Top{k}边 Jaccard(全院 vs RA, 按Lift)"] = len(th & tr) / len(th | tr)
    metrics["RA内显著放大的对数"] = int((cmp_["RA相对全院"] == "RA内更强(放大)").sum())
    metrics["RA内显著减弱的对数"] = int((cmp_["RA相对全院"] == "RA内更弱(减弱)").sum())
    return cmp_.sort_values("lift_hosp", ascending=False).reset_index(drop=True), pd.DataFrame([metrics]).T.rename(columns={0: "值"})


# 状态转移矩阵（与 RA3-v7 序列分析"步骤5"相同的定义；供补充图 S7 使用）
TRANS_FOCUS = ["支气管扩张", "间质性肺病", "慢阻肺", "肺部感染", "肺结节/肺占位", "呼吸衰竭", "骨质疏松", "干燥综合征", "高血压", "高血脂",
               "动脉硬化", "冠心病", "心律失常", "心力衰竭", "脑血管病", "糖尿病", "低蛋白血症/营养不良", "电解质紊乱",
               "血液系统肿瘤", "实体恶性肿瘤", "贫血", "肾功能不全"]


def transition_matrix(d: pd.DataFrame, coh: pd.DataFrame, focus=TRANS_FOCUS):
    """RA 队列内，按各共病"首次记录日期"排序，统计 A 严格早于 B 的患者对数，再按行归一化（行=先出现的 A）。
    注意：①同一天（多为同一次住院）记录的共病不计入（日期必须严格先后）；②归一化的分母是 A 之后所有后续诊断数，
    因此它是"后续诊断的构成比"，不是严格意义的条件概率；③受左删失影响，只反映记录先后。"""
    x = d[d["住院号"].isin(set(coh["住院号"]))]
    focus = [f for f in focus if f in x.columns]
    first = pd.DataFrame({dis: x[x[dis] == 1].groupby("住院号")["入院时间"].min() for dis in focus})
    cnt = pd.DataFrame(0.0, index=focus, columns=focus)
    for _, row in first.iterrows():
        present = sorted([(dis, t) for dis, t in row.items() if pd.notna(t)], key=lambda z: z[1])
        for i, (a_, ta) in enumerate(present):
            for b_, tb in present[i + 1:]:
                if tb > ta:
                    cnt.loc[a_, b_] += 1
    prob = cnt.div(cnt.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    return cnt, prob


KM_CONDS = ["间质性肺病", "支气管扩张", "肺结节/肺占位", "骨质疏松", "冠心病", "心力衰竭", "低蛋白血症/营养不良"]


def survival_table(d: pd.DataFrame, coh: pd.DataFrame, conds=KM_CONDS) -> pd.DataFrame:
    """补充图 S4（RA 首诊后首次记录某共病的累计发生率）所需的"全体风险集"生存数据。
    风险集：在 RA 首诊后 ±SYNC_DAYS 天内及之前尚未记录该共病的 RA 患者；
    事件：之后首次记录该共病；删失：末次出院（观察终点）。
    v7 的曲线只纳入了"发生了该事件"的患者（无删失），累计发生率因此必然趋向 100%，并非 Kaplan–Meier。"""
    x = d[d["住院号"].isin(set(coh["住院号"]))]
    base = coh.set_index("住院号")[["RA首诊日期", "末次出院"]]
    rows = []
    for dis in conds:
        if dis not in x.columns:
            continue
        first = x[x[dis] == 1].groupby("住院号")["入院时间"].min()
        b = base.join(first.rename("first"), how="left")
        at_risk = b["first"].isna() | (b["first"] > b["RA首诊日期"] + pd.Timedelta(days=S.SYNC_DAYS))
        b = b[at_risk].copy()
        ev = b["first"].notna()
        end = np.where(ev, b["first"], b["末次出院"])
        t = (pd.to_datetime(end) - b["RA首诊日期"]).dt.days / 365.25
        rows.append(pd.DataFrame({"住院号": b.index, "共病": dis, "time_years": t.clip(lower=0).values, "event": ev.astype(int).values}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["住院号", "共病", "time_years", "event"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/cleaned_data_去除箭头标记_97523.xlsx")    
    ap.add_argument("--outdir", default="output_R1V8")
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    print("=" * 66); print("1. 数据（统一词典 ra_shared_v8）")
    df = S.load_admissions(a.input)
    d = S.flag_admissions(df)
    coh = S.build_ra_cohort(d)
    print(f"  全院 {df['住院号'].nunique():,} 人；RA {len(coh):,} 人")

    print("\n2. 序列分析（|Δt|≤30 天 = 同步；首次被记录的先后）")
    ev = first_occurrence_table(d, coh)
    seq = sequence_summary(ev)
    sens = sequence_sensitivity(ev)
    tcnt, tprob = transition_matrix(d, coh)
    surv = survival_table(d, coh)
    pairs_total = len(ev)
    overall = {"共病-患者对数": pairs_total, "共病先于RA%": 100 * (ev["顺序"] == "共病先").mean(),
               "RA先于共病%": 100 * (ev["顺序"] == "RA先").mean(), "同步%": 100 * (ev["顺序"] == "同步").mean()}
    print("  总体（对级）：", {k: round(v, 1) for k, v in overall.items()})
    print(sens.round(1).to_string(index=False))

    print("\n3. 网络：全院参考网络 与 RA 队列敏感性网络")
    if apriori is None:
        raise SystemExit("缺少 mlxtend：pip install mlxtend")
    m_all = person_matrix(d)
    m_ra = person_matrix(d, ids=set(coh["住院号"]))
    print(f"  节点 {m_all.shape[1]} 个；全院 {len(m_all):,} 人；RA {len(m_ra):,} 人")
    r_all = mine_rules(m_all)
    r_ra = mine_rules(m_ra)
    print(f"  全院：{len(r_all)} 条规则；RA 队列：{len(r_ra)} 条规则")
    cmp_, metrics = compare_networks(m_all, m_ra, a.n_boot)
    print(metrics.round(3).to_string())

    out = os.path.join(a.outdir, "RA3_R1V8_results.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        pd.DataFrame([overall]).to_excel(w, sheet_name="序列_总体", index=False)
        seq.to_excel(w, sheet_name="序列_逐共病_CI", index=False)
        sens.to_excel(w, sheet_name="序列_左删失敏感性", index=False)
        tprob.round(3).to_excel(w, sheet_name="状态转移矩阵(%)")
        tcnt.to_excel(w, sheet_name="状态转移矩阵(计数)")
        surv.to_excel(w, sheet_name="生存数据_RA后首次记录", index=False)
        r_all.to_excel(w, sheet_name="规则_全院", index=False)
        r_ra.to_excel(w, sheet_name="规则_RA队列", index=False)
        cmp_.to_excel(w, sheet_name="边级比较_全院vsRA", index=False)
        metrics.to_excel(w, sheet_name="网络一致性指标")
    print(f"\n完成：{out}")


if __name__ == "__main__":
    sys.exit(main())
