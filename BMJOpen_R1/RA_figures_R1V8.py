#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RA_figures_v8.py —— 修订稿正文与补充材料中【全部图】的 Python 实现（数据全部来自 v8 结果 Excel）
=================================================================================
输入：RA1_v8_results.xlsx、RA2_v8_results.xlsx、RA3_v8_results.xlsx、RA_baci_results_v8.xlsx
输出：--outdir 下的 PNG（文件名见下表）。没有原始住院数据也能运行。

  图                      函数                       主要数据来源（工作表）
  ----------------------  -------------------------  ---------------------------------------------------------
  Fig 1  队列流程图        fig1_flow                  RA1 队列概况（2,005 / 1,315）；97,523 / 70,962 为原始数据常量
  Fig 2  患病率谱          fig2_prevalence            RA1 共病患病率_CI
  Fig 3  年龄分层患病率    fig3_age                   RA2 年龄趋势_患者水平
  Fig 4  首次记录顺序/间隔 fig4_sequence              RA3 序列_逐共病_CI
  Fig 5  有向网络          fig5_directed              RA3 规则_全院 + 边级比较_全院vsRA；RA1 13C描述性分区
  Fig 6  风险分层          fig6_tiers                 RA4 风险分层再入院率 + index出院事件表
  Fig 7  ROC 与校准        fig7_roc_calibration       RA4 OOF预测（需用更新后的 RA4 脚本重跑一次）
  S1     共现网络          figS1_adjacency            RA3 边级比较_全院vsRA；RA1 13C描述性分区
  S2     分类患病率排行    figS2_partition           RA1 13C描述性分区
  S3     低蛋白血症伴发    figS3_hypoalbuminaemia     RA3 边级比较_全院vsRA（全院人群）
  S4     RA 后首次记录 KM  figS4_km                   RA3 生存数据_RA后首次记录（需重跑 RA3）
  S5     支气管扩张伴发    figS5_bronchiectasis       RA3 边级比较_全院vsRA（全院人群）
  S6     条件概率热图      figS6_condprob             RA3 边级比较_全院vsRA
  S7     状态转移热图      figS7_transition           RA3 状态转移矩阵(%)（需重跑 RA3）
  S8     低蛋白血症 Lift   figS8_lift_RA              RA1 14低蛋白血症（RA 队列）
  S9     RA-BACI 权重表    figS9_weights              RA4 BACI条目对照 + index出院事件表
  S10    SHAP 排序         figS10_shap                RA4 特征重要性
  S11    住院天数×分层     figS11_los                 RA4 全病程RA_BACI(描述)（需重跑 RA4）
  S12    分层×再入院       figS12_tiers (=fig6)       RA4 风险分层再入院率
  S14    肿瘤患者 RA-BACI  figS14_tumour              RA1 RA患者宽表 + RA4 全病程RA_BACI(描述)（需重跑 RA4）
  S15    预测流程图        figS15_flow                RA4 预测流程表
  （S13 已撤回，无图）

与 v7 图的差别（均为有意修订）：见各函数 docstring；节点/分层颜色统一为 RA1_v8 的描述性分类；
英文标签使用英式拼写；解释性措辞（如 "Supports Lung-First Hypothesis"）已删除。

用法：
  python RA_figures_v8.py --ra1 RA1_v8_results.xlsx --ra2 RA2_v8_results.xlsx --ra3 RA3_v8_results.xlsx \\
                          --ra4 RA_baci_results_v8.xlsx --outdir figures_v8 [--only fig2,fig4,figS9]
缺少工作表的图会被跳过并给出提示（不会中断其他图）。
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

N_HOSP = 70962                      # 全院人群
N_ADM_ALL = 97523                   # 全部住院记录
COL = {"util": "#C0392B", "none": "#2471A3", "rare": "#1E8449", "untested": "#7F8C8D"}
CLASS_LABEL = {"util": "Utilisation-associated", "none": "Not associated",
               "rare": "Prespecified rare", "untested": "Not tested (<20 patients)"}
SEQ_COL = {"comorb": "#4393C3", "sync": "#F4A93B", "ra": "#E8685A"}

EN = {"高血压": "Hypertension", "肺结节/肺占位": "Pulmonary Nodule/Mass", "甲状腺疾病": "Thyroid Disease", "动脉硬化": "Arteriosclerosis",
      "肝脏疾病": "Liver Disease", "肺部感染": "Pulmonary Infection", "贫血": "Anaemia", "非肺感染": "Non-pulmonary Infection",
      "电解质紊乱": "Electrolyte Disorder", "低蛋白血症/营养不良": "Hypoalbuminaemia/Malnutrition", "胃炎_溃疡": "Gastritis/Ulcer",
      "骨质疏松": "Osteoporosis", "糖尿病": "Diabetes Mellitus", "胆囊疾病": "Gallbladder Disease", "肝脏良性占位": "Benign Liver Lesion",
      "肾囊肿/肾病变": "Renal Cyst/Lesion", "肺气肿": "Emphysema", "脊柱退行性病变": "Spinal Degeneration", "高血脂": "Hyperlipidaemia",
      "前列腺增生": "Prostatic Hyperplasia", "脑血管病": "Cerebrovascular Disease", "心力衰竭": "Heart Failure", "泌尿系结石": "Urinary Stones",
      "高尿酸血症": "Hyperuricaemia", "心脏瓣膜病": "Valvular Heart Disease", "神经系统": "Neurological Disease", "胸膜病变": "Pleural Disease",
      "妇科良性病变": "Benign Gynaecological Lesion", "静脉血栓": "Venous Thrombosis", "支气管扩张": "Bronchiectasis",
      "肿瘤标记物异常": "Abnormal Tumour Markers", "实体恶性肿瘤": "Solid Malignancy", "骨关节病": "Osteoarthritis",
      "肾功能不全": "Renal Insufficiency", "心理/睡眠障碍": "Psychological/Sleep Disorders", "间质性肺病": "ILD", "心律失常": "Arrhythmia",
      "冠心病": "CHD", "干燥综合征": "Sjögren's Syndrome", "高同型半胱氨酸血症": "Hyperhomocysteinaemia", "凝血功能异常": "Coagulation Abnormality",
      "慢性支气管炎": "Chronic Bronchitis", "呼吸衰竭": "Respiratory Failure", "慢阻肺": "COPD", "心脏传导阻滞": "Heart Block",
      "肺结核": "Tuberculosis", "其他风湿病": "Other Rheumatic Diseases", "鼻窦炎": "Sinusitis", "肺动脉高压": "Pulmonary Hypertension",
      "血液系统肿瘤": "Haematological Malignancy", "寰枢椎脱位": "Atlantoaxial Subluxation", "炎性肠病": "IBD",
      # RA-BACI 专用词典（RA4）中的名称
      "充血性心衰": "Congestive Heart Failure", "结缔组织病": "Connective Tissue Disease", "缺铁性贫血": "Iron-deficiency Anaemia",
      "肾脏疾病": "Renal Disease", "骨质疏松骨折": "Osteoporotic Fracture", "贫血_其他": "Other Anaemia"}
en = lambda s: EN.get(s, s)

# RA3-v7 的 FOCUS_DISEASES（图 5、热图所用 19 个焦点共病；顺序同 v7）
FOCUS = ["间质性肺病", "支气管扩张", "慢阻肺", "肺部感染", "胸膜病变", "肺结节/肺占位", "肺动脉高压", "骨质疏松", "干燥综合征",
         "心力衰竭", "静脉血栓", "贫血", "低蛋白血症/营养不良", "肾功能不全", "高血压", "冠心病", "脑血管病", "动脉硬化", "糖尿病"]
TIER_EN = {"低危": "Low", "中危": "Medium", "高危": "High", "极高危": "Very high"}
TIER_COL = ["#27AE60", "#F39C12", "#E74C3C", "#8E44AD"]

PATHS = {}


def sheet(key, name, required=True):
    """读取工作表；缺失时返回 None（required=False）或抛出可读错误。"""
    p = PATHS.get(key)
    if not p or not os.path.exists(p):
        if required:
            raise FileNotFoundError(f"{key} 文件不存在：{p}")
        return None
    try:
        return pd.read_excel(p, sheet_name=name)
    except ValueError:
        raise KeyError(f"{os.path.basename(p)} 中没有工作表 '{name}'（请用更新后的脚本重跑对应模块）")


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, c - h), min(1.0, c + h)



# ---- 以下函数沿用上一版（数据准备、图5、S1、S2、S6、S7）----
def _rgba_to_hex(rgba):
    r, g, b, _ = rgba
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def save(fig, path, dpi=300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved", path)


# -----------------------------------------------------------------------------
# 数据准备
# -----------------------------------------------------------------------------
def load_classes(ra1_path):
    z = pd.read_excel(ra1_path, sheet_name="13C描述性分区")
    m = {"医疗利用相关(q<0.05)": "util", "无医疗利用相关": "none", "预设罕见高价值": "rare"}
    z["cls"] = z["分区(描述性)"].map(lambda v: m.get(v, "untested"))
    return z


def build_counts(edges: pd.DataFrame):
    """由边级表还原：节点人数 n[i] 与对称共现人数 cooc[i,j]（全院人群）。
    n_A 直接给出；仅作为 B 出现的节点用 n_B = N·P(B|A)/lift 还原。"""
    nodes = sorted(set(edges["A"]) | set(edges["B"]))
    n = {}
    for a, g in edges.groupby("A"):
        n[a] = float(g["nA_hosp"].iloc[0])
    for b, g in edges.groupby("B"):
        if b not in n:
            n[b] = float(np.median(N_HOSP * g["P(B|A)_hosp"] / g["lift_hosp"]))
    cooc = pd.DataFrame(0.0, index=nodes, columns=nodes)
    for _, r in edges.iterrows():
        cooc.loc[r["A"], r["B"]] = max(cooc.loc[r["A"], r["B"]], r["nAB_hosp"])
        cooc.loc[r["B"], r["A"]] = max(cooc.loc[r["B"], r["A"]], r["nAB_hosp"])
    return nodes, pd.Series(n), cooc



def _layout_with_isolates(G, seed=42):
    """相连节点用 Kamada–Kawai 布局（间距均匀），孤立节点放在外圈。
    v7 直接用 spring_layout(k=7, seed=42, iterations=100)；在 networkx≥3 下 k=7 会让相连节点挤在中心、
    孤立点被推到边缘，边和箭头几乎不可见，因此改用此布局。"""
    conn = [x for x in G.nodes if G.degree(x) > 0]
    iso = sorted([x for x in G.nodes if G.degree(x) == 0], key=lambda x: -G.nodes[x]["prevalence"])
    pos = nx.kamada_kawai_layout(G.subgraph(conn).to_undirected())
    pos = {k: np.array(v) * 2.1 for k, v in pos.items()}   # 放大相连部分，减少大节点互相遮挡
    for i, x in enumerate(iso):
        ang = 2 * np.pi * (i + 0.5) / max(len(iso), 1) + np.pi / 7
        pos[x] = np.array([3.3 * np.cos(ang), 2.7 * np.sin(ang)])
    return pos

# -----------------------------------------------------------------------------
# 图 5：有向网络
# -----------------------------------------------------------------------------
def fig5_directed(rules, cooc, n, cls, outdir):
    G = nx.DiGraph()
    for d in [x for x in FOCUS if x in n.index]:
        G.add_node(d, prevalence=100 * n[d] / N_HOSP, cls=cls.get(d, "untested"))
    r1 = rules[(~rules["前件"].str.contains(r"\+")) & (~rules["后件"].str.contains(r"\+")) & (rules["support"] >= 0.03)]
    for _, r in r1.iterrows():
        a, b = r["前件"], r["后件"]
        if a in G.nodes and b in G.nodes:
            G.add_edge(a, b, weight=float(cooc.loc[a, b]), lift=float(r["lift"]), confidence=float(r["confidence"]))
    print(f"  fig5: nodes {G.number_of_nodes()}, edges {G.number_of_edges()}")
    pos = _layout_with_isolates(G)
    node_sizes = [G.nodes[x]["prevalence"] * 50 + 350 for x in G.nodes]   # 50+350；缩小可减少重叠
    node_colors = [COL[G.nodes[x]["cls"]] for x in G.nodes]
    edges = list(G.edges())
    weights = [G[u][v]["weight"] for u, v in edges]
    lifts = [G[u][v]["lift"] for u, v in edges]
    max_w = max(weights)
    edge_widths = [w / max_w * 4.0 + 0.5 for w in weights]
    lift_norm = mcolors.Normalize(vmin=1.0, vmax=max(lifts))
    edge_colors = [_rgba_to_hex(plt.cm.plasma(lift_norm(l))) for l in lifts]

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("#FAFAFA")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes, node_color=node_colors, alpha=0.90, linewidths=0.8, edgecolors="white")
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths, edge_color=edge_colors, alpha=0.85, arrows=True, arrowsize=15,
                           connectionstyle="arc3,rad=0.1", min_source_margin=8, min_target_margin=8)
    nx.draw_networkx_labels(G, pos, labels={x: en(x) for x in G.nodes}, ax=ax, font_size=9, font_weight="bold", font_color="#1A1A1A")
    present = [k for k in ["util", "none", "rare", "untested"] if k in {G.nodes[x]["cls"] for x in G.nodes}]
    ax.legend(handles=[mpatches.Patch(color=COL[k], label=CLASS_LABEL[k], alpha=0.88) for k in present], loc="lower left", fontsize=9.5,
              frameon=True, framealpha=0.92, edgecolor="#DDDDDD", title="Classification", title_fontsize=10)
    sm = plt.cm.ScalarMappable(cmap="plasma", norm=lift_norm); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, shrink=1.0, pad=0.01)
    cb.set_label("Edge lift", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    ax.set_title("Directed RA comorbidity network", fontsize=11, fontweight="bold", loc="left", pad=8)
    
    str = 'Node size = Prevalence | Color = Classification | Edge width = Co-occurrence frequency | Edge color = Lift'
    ax.text(0, 3.11, str, ha="center", va="center", fontsize=10)
    
    for s in ["top", "bottom", "left", "right"]:
        ax.spines[s].set_visible(True); ax.spines[s].set_edgecolor("#888888"); ax.spines[s].set_linewidth(0.8)
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8); ax.set_ylim(min(ys) - 0.55, max(ys) + 0.55)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    save(fig, os.path.join(outdir, "fig5_network_directed.png"), dpi=300)


# -----------------------------------------------------------------------------
# 图 S1：共现邻接网络
# -----------------------------------------------------------------------------
def figS1_adjacency(nodes, cooc, n, cls, outdir):
    A = cooc.values.copy(); np.fill_diagonal(A, 0)
    G = nx.from_numpy_array(A)
    G = nx.relabel_nodes(G, {i: nodes[i] for i in range(len(nodes))})
    G.remove_edges_from([(u, v) for u, v, d in G.edges(data=True) if d["weight"] == 0])
    for x in nodes:
        G.nodes[x]["prevalence"] = 100 * n[x] / N_HOSP
        G.nodes[x]["cls"] = cls.get(x, "untested")
    print(f"  figS1: nodes {G.number_of_nodes()}, edges {G.number_of_edges()}")
    pos = nx.spring_layout(G, k=40, seed=42, iterations=120)
    node_sizes = [G.nodes[x]["prevalence"] * 20 + 400 for x in G.nodes]
    node_colors = [COL[G.nodes[x]["cls"]] for x in G.nodes]
    w = np.array([d["weight"] for _, _, d in G.edges(data=True)], dtype=float)
    mw = w.max()
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("#FAFAFA")
    for (u, v, d), ew, ea in zip(list(G.edges(data=True)), w / mw * 30.0 + 0.4, w / mw):
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[(u, v)], width=ew, edge_color="#808080", alpha=float(ea))
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes, node_color=node_colors, alpha=0.88, linewidths=1.0, edgecolors="white")
    nx.draw_networkx_labels(G, pos, labels={x: en(x) for x in G.nodes}, ax=ax, font_size=7, font_weight="bold", font_color="#1A1A1A")
    present = [k for k in ["util", "none", "rare", "untested"] if k in {G.nodes[x]["cls"] for x in G.nodes}]
    ax.legend(handles=[mpatches.Patch(color=COL[k], label=CLASS_LABEL[k], alpha=0.88) for k in present], loc="upper left", fontsize=9,
              frameon=True, framealpha=0.92, edgecolor="#DDDDDD", title="Classification", title_fontsize=9)
    ax.set_title("RA comorbidity co-occurrence network",
                 fontsize=11, fontweight="bold", loc="left", pad=8)    
    str = 'Node size = Prevalence | Color = Classification | Edge width = Co-occurrence count'
    ax.text(0.1, 1.0, str, ha="center", va="center", fontsize=10)   
    
    for s in ["top", "bottom", "left", "right"]:
        ax.spines[s].set_visible(True); ax.spines[s].set_edgecolor("#888888"); ax.spines[s].set_linewidth(0.8)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    save(fig, os.path.join(outdir, "figS1_cooccurrence_network.png"), dpi=300)


# -----------------------------------------------------------------------------
# 图 S2：按分类分栏的患病率排行（RA 队列）
# -----------------------------------------------------------------------------
def figS2_partition(z, outdir):
    groups = [("Utilisation-associated", ["util"], COL["util"]),
              ("Not associated", ["none"], COL["none"]),
              ("Prespecified rare / not tested", ["rare", "untested"], COL["rare"])]
    nrows = max(len(z[z["cls"].isin(g[1])]) for g in groups)
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle("RA Descriptive Classification: Prevalence Ranking by Group (RA cohort, n = 1,315)", fontsize=15, fontweight="bold", y=1.01, color="#2C2C2A")
    for ax, (label, keys, color) in zip(axes, groups):
        sub = z[z["cls"].isin(keys)].sort_values("患病率%", ascending=True)
        if sub.empty:
            ax.axis("off"); ax.set_title(f"{label}\n(0 Conditions)", fontsize=10, fontweight="bold", color=color); continue
        ax.barh(range(len(sub)), sub["患病率%"], color=color, alpha=0.78, edgecolor="white", linewidth=0.5, height=0.98)
        for i, (_, r) in enumerate(sub.iterrows()):
            ax.text(r["患病率%"] + 0.5, i, f"{r['患病率%']:.1f}%  (n={int(r['n'])})", va="center", fontsize=8, color="#444444")
        ax.set_yticks(range(len(sub))); ax.set_yticklabels([en(x) for x in sub["共病"]], fontsize=8.5)
        ax.set_xlabel("Prevalence (%)", fontsize=9.5)
        ax.set_xlim(0, sub["患病率%"].max() + 22)        
        ax.set_title(f"{label}\n({len(sub)} Conditions)", fontsize=9.5, fontweight="bold", color=color, pad=6)
        ax.grid(axis="x", color="#E8E6E0", linewidth=0.5); ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(True); ax.spines[sp].set_edgecolor("#CCCCCC")
    fig.tight_layout()
    save(fig, os.path.join(outdir, "figS2_classification_prevalence.png"), dpi=300)


# -----------------------------------------------------------------------------
# 图 S6：条件概率热图
# -----------------------------------------------------------------------------
def figS6_condprob(cooc, n, outdir):
    FOCUS_ = [x for x in FOCUS if x in n.index]
    cp = pd.DataFrame(0.0, index=FOCUS_, columns=FOCUS_)
    for a in FOCUS_:
        for b in FOCUS_:
            if a != b:
                cp.loc[a, b] = cooc.loc[a, b] / n[a]
    mask = np.eye(len(FOCUS_), dtype=bool)
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=300)
    fig.patch.set_facecolor("white")
    sns.heatmap((cp * 100).rename(index=en, columns=en), ax=ax, mask=mask, cmap="YlOrRd", fmt=".0f", annot=True,
                annot_kws={"size": 8.0, "weight": "bold"}, linewidths=0.35, linecolor="#F2F0EC",
                cbar_kws={"label": "Conditional Probability (%)", "shrink": 1.00}, vmin=0, vmax=65)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    ax.set_xlabel("Consequent Comorbidity", fontsize=10.5, labelpad=6, fontweight='bold')
    ax.set_ylabel("Antecedent Comorbidity", fontsize=10.5, labelpad=6, fontweight='bold')
    ax.set_title("Conditional Probability Matrix P(Consequent | Antecedent)\n(Row = Existing Condition; Column = Additional Condition)",
                 fontsize=11, fontweight="bold", pad=8)
    for s in ["top", "bottom", "left", "right"]:
        ax.spines[s].set_visible(True); ax.spines[s].set_edgecolor("#888888"); ax.spines[s].set_linewidth(0.8)
    fig.tight_layout()
    save(fig, os.path.join(outdir, "figS6_conditional_probability_heatmap.png"), dpi=300)
    return cp


# -----------------------------------------------------------------------------
# 图 S7：转移概率热图
# -----------------------------------------------------------------------------
def figS7_transition(ra3_path, outdir):
    try:
        tp = pd.read_excel(ra3_path, sheet_name="状态转移矩阵(%)", index_col=0)
    except Exception:
        print("  figS7: 工作表 '状态转移矩阵(%)' 不存在——请先用更新后的 RA3_v8_revised.py 重新运行，再重跑本脚本。")
        return
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    fig.patch.set_facecolor("white")
    # fig.suptitle("RA Comorbidity Sequence Analysis: State Transition Probability Matrix", 
    #              fontsize=13, y=0.99, color="#2C2C2A")
    ax.set_title("Conditional probability: P(B Subsequent | A Pre-existing) \n(Row = Existing A, Column = Subsequent B)",
                 fontsize=11, fontweight="bold", loc='left', pad=8)
    sns.heatmap(tp.rename(index=en, columns=en), ax=ax, cmap="YlOrRd", annot=True, fmt=".1f", 
                annot_kws={"size": 8.0, "weight": "bold"}, linewidths=0.35,
                linecolor="#F0EEEA", cbar_kws={"label": "Transition probability (%)", "shrink": 1.00}, vmin=0, vmax=25)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    ax.set_xlabel("Subsequent comorbidity B", fontsize=10.5, fontweight='bold', labelpad=5)
    ax.set_ylabel("Pre-existing comorbidity A", fontsize=10.5, fontweight='bold', labelpad=5)
    for sp in ["top", "bottom", "left", "right"]:
        ax.spines[sp].set_visible(True); ax.spines[sp].set_edgecolor("#888888")
    fig.tight_layout()
    save(fig, os.path.join(outdir, "figS7_transition_heatmap.png"), dpi=300)




# =============================================================================
# 以下为新增/改写的图函数
# =============================================================================
def fig1_flow(outdir):
    """Fig 1：队列识别流程（沿用原图的方框+空心箭头样式）。数字：RA1 队列概况 + 原始数据常量。"""
    ov = sheet("ra1", "队列概况")
    n_ra_adm = int(ov.loc[ov["指标"] == "RA标志住院次数", "值"].iloc[0]); n_ra = int(ov.loc[ov["指标"] == "RA患者数", "值"].iloc[0])
    plt.rcParams["font.family"] = "serif"; plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    fig, ax = plt.subplots(figsize=(4.6, 6.4), dpi=150); ax.set_xlim(0, 10); ax.set_ylim(0, 14); ax.axis("off")
    boxes = [(11.0, f"Inpatient admissions at Fuqing City Hospital\n2012-2026\nN={N_ADM_ALL:,} admissions\n({N_HOSP:,} unique patients)"),
             (7.4, f"Admissions flagged by rule-based text matching of\nRA-related diagnostic strings\nin discharge diagnosis fields\nN={n_ra_adm:,} RA-coded admissions"),
             (4.2, "Linked by patient_id to unique individuals\n(cumulative whole-course comorbidity rule applied\nacross all admissions per patient)"),
             (1.5, f"Final RA cohort\nN={n_ra:,} unique patients")]
    for y, t in boxes:
        h = 2.4 if "Final" not in t else 1.8
        ax.add_patch(plt.Rectangle((0.6, y - 0.3), 8.8, h, fill=False, lw=1.0, ec="black"))
        ax.text(5, y - 0.3 + h / 2, t, ha="center", va="center", fontsize=8)
    for y0 in (10.7, 7.1, 3.9):
        ax.annotate("", xy=(5, y0 - 0.9), xytext=(5, y0), arrowprops=dict(arrowstyle="simple", fc="white", ec="black", lw=1))
    save(fig, os.path.join(outdir, "fig1_flow_cohort.png"), dpi=200)
    plt.rcParams["font.family"] = "sans-serif"


def fig2_prevalence(outdir):
    """Fig 2：15 个代表性共病的患病率（RA 队列，Wilson 95%CI）。
    注意：这是"代表性"选择，不是"最常见的 15 项"（最常见 15 项还包括非肺感染 30.6%、胆囊疾病 20.5% 等）。"""
    t = sheet("ra1", "共病患病率_CI").set_index("共病")
    sel = ["高血压", "肺结节/肺占位", "甲状腺疾病", "动脉硬化", "肝脏疾病", "肺部感染", "贫血", "非肺感染", "电解质紊乱", "低蛋白血症/营养不良",
           "胃炎_溃疡", "骨质疏松", "糖尿病", "胆囊疾病", "肝脏良性占位", "肾囊肿/肾病变", "肺气肿", "脊柱退行性病变", "高血脂", "前列腺增生", 
           "脑血管病", "心力衰竭", "泌尿系结石", "高尿酸血症", "心脏瓣膜病", "神经系统", "胸膜病变", "妇科良性病变", "静脉血栓", "支气管扩张",
           "肿瘤标记物异常", "实体恶性肿瘤", "骨关节病", "肾功能不全", "心理/睡眠障碍", "间质性肺病", "心律失常", "冠心病", "干燥综合征",
           "高同型半胱氨酸血症", "凝血功能异常", "慢性支气管炎", "呼吸衰竭", "慢阻肺", "心脏传导阻滞", "肺结核", "其他风湿病", "鼻窦炎", "肺动脉高压",
           "血液系统肿瘤", "寰枢椎脱位", "炎性肠病"]
    d = t.loc[sel].sort_values("患病率%", ascending=True).tail(n=25)
    cols = ["#1F3864" if v >= 30 else "#4472C4" if v >= 20 else "#8FAADC" for v in d["患病率%"]]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.barh(range(len(d)), d["患病率%"], color=cols, edgecolor="white", height=0.98)
    ax.errorbar(d["患病率%"], range(len(d)), xerr=[d["患病率%"] - d["CI下%"], d["CI上%"] - d["患病率%"]], fmt="none", ecolor="#555555", elinewidth=0.8, capsize=2)
    for i, (v, hi) in enumerate(zip(d["患病率%"], d["CI上%"])):
        ax.text(hi + 0.6, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([en(x) for x in d.index], fontsize=9.5)
    ax.set_xlim(0, 52)
    ax.set_xlabel("Prevalence (%)", fontsize=11)
    ax.set_title("Comorbidity prevalence in RA patients (n=1,315)\nselected comorbidities; bars = prevalence, whiskers = 95% Wilson CI", fontsize=11, fontweight="bold")
    for s_ in ["top", "right", "bottom", "left"]:
        ax.spines[s_].set_visible(True); ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "fig2_prevalence.png"), dpi=300)


def fig3_age(outdir):
    """Fig 3：四种代表性共病的年龄组患病率；图例同时给出 6 点 Spearman ρ（描述性）与患者水平 OR/10 岁。"""
    a = sheet("ra2", "年龄趋势_患者水平").set_index("共病")
    bands = ["≤39%", "40~49%", "50~59%", "60~69%", "70~79%", "≥80%"]
    items = [("高血压", "#C0392B", "o"), ("肺部感染", "#1F3864", "s"), ("电解质紊乱", "#2E75B6", "^"), ("骨质疏松", "#548235", "D")]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    for k, c, m in items:
        r = a.loc[k]
        ax.plot(range(6), [r[b] for b in bands], color=c, marker=m, lw=2.2, ms=7,
                label=f"{en(k)} (ρ={r['Spearman ρ(6个年龄组,描述性)']:.2f}; OR {r['OR/每增10岁(患者水平,校正性别)']:.2f} per 10 y)")
    ax.set_xticks(range(6)); ax.set_xticklabels(["≤39", "40-49", "50-59", "60-69", "70-79", "≥80"])
    ax.set_xlabel("Age group at first RA-coded admission (years)", fontsize=10.5); ax.set_ylabel("Prevalence (%)", fontsize=10.5)
    ax.set_ylim(0, 70); ax.grid(True, color="#BBBBBB", lw=0.6)
    ax.legend(loc="upper left", fontsize=9.5, frameon=True)
    ax.set_title("Age-stratified prevalence of representative comorbidities\n(ρ = descriptive Spearman across six bands; OR = patient-level, adjusted for sex)", fontsize=10.5, fontweight="bold")
    for s_ in ["top", "right", "bottom", "left"]:
        ax.spines[s_].set_visible(True); ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "fig3_age_prevalence.png"), dpi=300)


def fig4_sequence(outdir, min_n=20):
    """Fig 4：首次记录顺序（堆叠条形）与中位间隔（哑铃图）。仅显示总例数≥min_n 的共病；
    蓝=共病先于 RA（>30 天），橙=同步（±30 天），红=RA 先于共病（>30 天）。
    这是"首次被记录的先后"，不是发病先后（记录窗口左删失），故图例不再使用 'onset' 或 'lung-first' 之类措辞。"""
    q = sheet("ra3", "序列_逐共病_CI")
    q = q[q["总例"] >= min_n].sort_values(["共病先%", "总例"], ascending=[False, False]).reset_index(drop=True).tail(53)
    n = len(q); labs = [en(x) for x in q["共病"]]
    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    y = np.arange(n)[::-1]
    for key, colc, colname in [("comorb", SEQ_COL["comorb"], "共病先%"), ("sync", SEQ_COL["sync"], "同步%"), ("ra", SEQ_COL["ra"], "RA先%")]:
        pass
    left = np.zeros(n)
    for colname, colc, lab in [("共病先%", SEQ_COL["comorb"], "Comorbidity first recorded (>30 days before RA)"),
                               ("同步%", SEQ_COL["sync"], "Synchronous (±30 days)"),
                               ("RA先%", SEQ_COL["ra"], "RA first recorded (>30 days before comorbidity)")]:
        ax.barh(y, q[colname], left=left, color=colc, edgecolor="white", linewidth=0.5, height=0.95, label=lab)
        for yi, l0, v in zip(y, left, q[colname]):
            if v >= 5:
                ax.text(l0 + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8.5, fontweight="bold")
        left = left + q[colname].values
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, n + 1.5)
    ax.axvline(50, color="#888888", lw=0.8, ls="--")
    ax.set_xlabel("Proportion of patients with the comorbidity (%)", fontsize=10)
    ax.set_title(f"(A) Order of first recording relative to the first RA-coded admission (comorbidities with ≥{min_n} patients)", 
                 fontsize=12.5, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=8.5, frameon=True)
    for s_ in ["top", "right", "bottom", "left"]:
        ax.spines[s_].set_visible(True); ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "fig4a_sequence_stack.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    for yi, (_, r) in zip(y, q.iterrows()):
        a, b = r["共病先中位间隔(年)"], r["RA先中位间隔(年)"]
        xs = [v for v in (-a if pd.notna(a) else None, b if pd.notna(b) else None) if v is not None]
        if len(xs) == 2:
            ax.plot(xs, [yi, yi], color="#CCCCCC", lw=1.6, zorder=1)
        if pd.notna(a):
            ax.scatter(-a, yi, s=100, color=SEQ_COL["comorb"], zorder=3)
            ax.text(-a - 0.14, yi, f"{a:.1f}Yr", ha="right", va="center", fontsize=8.5, 
                    fontweight='bold', color=SEQ_COL["comorb"])
        if pd.notna(b):
            ax.scatter(b, yi, s=100, color=SEQ_COL["ra"], zorder=3)
            ax.text(b + 0.14, yi, f"{b:.1f}Yr", ha="left", va="center", fontsize=8.5, 
                    fontweight="bold", color=SEQ_COL["ra"])
    ax.axvline(0, color="#555555", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=10)
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-0.7, n + 1)
    ax.set_xlabel("Median interval from the first RA-coded admission (years; left = comorbidity recorded first, right = RA first)", fontsize=9.5)
    ax.set_title("(B) Median intervals between first recordings", 
                 fontsize=12.5, fontweight="bold", loc="left", pad=8)
    ax.text(0.20, 0.98, "← Comorbidity first", transform=ax.transAxes, color=SEQ_COL["comorb"], 
            fontsize=12, ha="center", style="italic")
    ax.text(0.75, 0.98, "RA first →", transform=ax.transAxes, color=SEQ_COL["ra"], 
            fontsize=12, ha="center", style="italic")
    for s_ in ["top", "right", "bottom", "left"]:
        ax.spines[s_].set_visible(True); ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "fig4b_median_intervals.png"), dpi=300)


def fig6_tiers(outdir, name="fig6_tiers_readmission.png", border_style: str = "grey"):
    """Fig 6 / S12：RA-BACI 分层（index 出院时点）的 30 天再入院率（A）与 index 住院天数（B）。"""
    t = sheet("ra4", "风险分层再入院率"); ep = sheet("ra4", "index出院事件表")
    labs = [TIER_EN[v] for v in t["tier"]]
    g = ep.groupby("risk_tier")["los_index"].agg(["mean", "std", "count"]).reindex(t["tier"])
    x = np.arange(len(t))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3))
    a.bar(x, t["rate"] * 100, color=TIER_COL, alpha=.85, width=.52)
    a.errorbar(x, t["rate"] * 100, yerr=[(t["rate"] - t["CI_lo"]) * 100, (t["CI_hi"] - t["rate"]) * 100], fmt="none", ecolor="k", capsize=4, lw=1.2)
    for i, r in t.iterrows():
        a.text(i, r["CI_hi"] * 100 + 0.2, f"{r['rate'] * 100:.1f}%\n({int(r['events'])}/{int(r['n_episodes'])})", ha="center", va="bottom", fontsize=8.5)
    a.set_ylim(0, max(9, t["CI_hi"].max() * 100 * 1.38))
    a.set_xticks(x)
    a.set_xticklabels(labs, fontsize=10.5)
    a.set_ylabel("30-day readmission rate (%)\nper index discharge, 95% CI", fontsize=8)
    a.set_title("(A) Readmission", fontsize=11, fontweight="bold", loc="left", pad=8)
    b.bar(x, g["mean"], color=TIER_COL, alpha=.85, width=.52)
    se = g["std"] / np.sqrt(g["count"])
    b.errorbar(x, g["mean"], yerr=1.96 * se, fmt="none", ecolor="k", capsize=4, lw=1.2)
    for i, v in enumerate(g["mean"].values):
        b.text(i, v + 1.96 * se.values[i] + 0.2, f"{v:.1f}", ha="center", fontsize=8)
    b.set_ylim(0, 13); b.set_xticks(x)
    b.set_xticklabels(labs, fontsize=8)
    b.set_ylabel("Mean index length of stay (days)", fontsize=10.5)
    b.set_title("(B) Length of stay", fontsize=11, fontweight="bold", loc="left", pad=8)
    for ax_ in (a, b):
        ax_.tick_params(labelsize=8); ax_.set_xlabel("RA-BACI tier at index discharge", fontsize=8)
        
    fig.tight_layout(); save(fig, os.path.join(outdir, name), dpi=300)


def figS12_tiers(outdir):
    fig6_tiers(outdir, "figS12_tiers_readmission.png")


def fig7_roc_calibration(outdir):
    """Fig 7：ROC（图例含 AUC）与校准（五分位）。数据：RA4 'OOF预测'（各模型重复交叉验证的平均 OOF 概率）。"""
    from sklearn.metrics import roc_auc_score, roc_curve
    o = sheet("ra4", "OOF预测")
    models = [c for c in o.columns if c not in ("住院号", "入院时间", "y")]
    y = o["y"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); lim = 0.0
    for m in models:
        p = o[m].to_numpy(); ok = ~np.isnan(p)
        fpr, tpr, _ = roc_curve(y[ok], p[ok])
        ax[0].plot(fpr, tpr, lw=1.3, label=f"{m} (AUC {roc_auc_score(y[ok], p[ok]):.2f})")
        q = pd.qcut(p[ok], 5, duplicates="drop")
        dd = pd.DataFrame({"y": y[ok], "p": p[ok], "q": q}).groupby("q", observed=True).mean()
        ax[1].plot(dd["p"], dd["y"], marker="o", ms=3, lw=1, label=m)
        lim = max(lim, dd["p"].max(), dd["y"].max())
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set_xlabel("1 - Specificity", fontsize=10.5, fontweight="bold", labelpad=8)
    ax[0].set_ylabel("Sensitivity", fontsize=10.5, fontweight="bold")
    ax[0].set_title("(A) ROC (patient-grouped repeated CV)",
                fontsize=11, fontweight="bold", loc="left", pad=8)
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].grid(True, color="#E5E5E5")
    
    lim = max(0.05, lim * 1.15)
    ax[1].plot([0, lim], [0, lim], "k--", lw=0.8)    
    ax[1].set_xlabel("Mean predicted risk (quintiles)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax[1].set_ylabel("Observed event rate", fontsize=10.5, fontweight="bold")
    ax[1].set_title("(B) Calibration",
                fontsize=11, fontweight="bold", loc="left", pad=8)    
    ax[1].legend(fontsize=7, loc="upper left")
    ax[1].grid(True, color="#E5E5E5")
    fig.tight_layout(); save(fig, os.path.join(outdir, "fig7_roc_calibration.png"), dpi=300)


def _hosp_lookup(edges, A):
    """全院人群：条件 A 的人数、各 B 的 P(B|A)、基线 P(B) = P(B|A)/lift。"""
    e = edges[edges["A"] == A].set_index("B")
    nA = float(edges.loc[edges["A"] == A, "nA_hosp"].iloc[0])
    return nA, e["P(B|A)_hosp"], e["P(B|A)_hosp"] / e["lift_hosp"], e["lift_hosp"]


def figS3_hypoalbuminaemia(outdir):
    """S3：低蛋白血症/营养不良组（全院人群）中各共病的 P(X|A) 与全院基线。
    v7 的图例写成 'Overall RA Baseline'，实际是全院基线，这里更正。"""
    edges = sheet("ra3", "边级比较_全院vsRA")
    nA, pba, base, lift = _hosp_lookup(edges, "低蛋白血症/营养不良")
    items = ["冠心病", "高血压", "动脉硬化", "肺结节/肺占位", "糖尿病", "骨质疏松", "脑血管病", "干燥综合征", "支气管扩张", "肺部感染", "慢阻肺", "心力衰竭",
             "肺动脉高压", "贫血", "胸膜病变", "肾功能不全", "静脉血栓", "间质性肺病"]
    items = [i for i in items if i in pba.index]
    order = sorted(items, key=lambda k: lift[k], reverse=True)   # 与 v7 一致：lift 最低的在最上方
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    for i, k in enumerate(order):
        b0, v = 100 * base[k], 100 * pba[k]
        ax.barh(i, b0, color="#D5D8DB", edgecolor="white", height=0.98)
        ax.barh(i, max(v - b0, 0), left=b0, color="#C0392B", alpha=0.85, edgecolor="white", height=0.98)
        ax.text(max(v, b0) + 1, i, f"Lift={lift[k]:.2f}x", va="center", fontsize=8.5, color="#C0392B", fontweight="bold")
    ax.axvline(100 * nA / N_HOSP, color="#999999", lw=0.9, ls=":")
    ax.set_yticks(range(len(order))); ax.set_yticklabels([en(k) for k in order], fontsize=9.5); ax.set_xlim(0, 82)
    ax.set_xlabel("Comorbidity detection rate (%)", fontsize=10.5, fontweight='bold')
    ax.set_title(f"Hypoalbuminaemia / Malnutrition comorbidity analysis (whole-hospital population)\nP(X | Hypoalbuminaemia) vs Overall whole-hospital baseline (Hypoalbuminaemia group n = {int(nA):,})\n(Annotated values = lift; >1.0 indicates positive association)", 
                 fontsize=11, fontweight="bold", loc='left')
    ax.legend(handles=[mpatches.Patch(color="#D5D8DB", label="Overall whole-hospital baseline"), mpatches.Patch(color="#C0392B", alpha=0.85, label="Excess in hypoalbuminaemia group")], loc="lower right", fontsize=9)
    for s_ in ["top", "right", "bottom", "left"]:
        ax.spines[s_].set_visible(True); ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "figS3_hypoalbuminaemia_hospital.png"), dpi=300)


def figS5_bronchiectasis(outdir):
    """S5：支气管扩张组（全院人群）各共病 P(X|BX) 与全院基线；红=高于基线，蓝=低于基线。图例放在空白区，避免遮挡。"""
    edges = sheet("ra3", "边级比较_全院vsRA")
    nA, pba, base, lift = _hosp_lookup(edges, "支气管扩张")
    items = ["糖尿病", "高血压", "贫血", "骨质疏松", "冠心病", "动脉硬化", "肾功能不全", "干燥综合征", "脑血管病", "间质性肺病", "静脉血栓", "肺动脉高压",
             "肺结节/肺占位", "心力衰竭", "肺部感染", "胸膜病变", "低蛋白血症/营养不良", "慢阻肺"]
    items = [i for i in items if i in pba.index]
    diff = {k: 100 * (pba[k] - base[k]) for k in items}
    order = sorted(items, key=lambda k: diff[k], reverse=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.5), dpi=300)
    for i, k in enumerate(order):
        b0, v = 100 * base[k], 100 * pba[k]
        ax.barh(i, b0, color="#D5D8DB", edgecolor="white", height=0.98)
        c = "#E8685A" if v >= b0 else "#2471A3"
        ax.barh(i, abs(v - b0), left=min(v, b0), color=c, alpha=0.95, edgecolor="white", height=0.98)
        ax.text(max(v, b0) + 1, i, f"{v:.0f}% ({diff[k]:+.1f}pp)", va="center", fontsize=8, color=c, fontweight="bold")
    ax.axvline(100 * nA / N_HOSP, color="#999999", lw=0.9, ls=":")
    ax.set_yticks(range(len(order))); ax.set_yticklabels([en(k) for k in order], fontsize=9); ax.set_xlim(0, 72)
    ax.set_xlabel("Comorbidity rate (%)", fontsize=10.5, fontweight='bold')
    ax.set_title(f"Bronchiectasis (BX) comorbidity analysis (whole-hospital population)\nP(X | BX) vs Overall whole-hospital baseline (BX patients n = {int(nA):,})",
                 fontsize=10.5, fontweight="bold", loc='left')
    ax.legend(handles=[mpatches.Patch(color="#D5D8DB", label="Whole-hospital baseline"), 
                       mpatches.Patch(color="#E8685A", alpha=0.95, label="Higher than baseline in BX"),
                       mpatches.Patch(color="#2471A3", alpha=0.95, label="Lower than baseline in BX"),
                       plt.Line2D([0], [0], color="#999999", ls=":", label=f"Overall BX prevalence {100 * nA / N_HOSP:.1f}%")], 
              loc="center right", fontsize=8.5)
    for s_ in ["bottom", "left"]:
        ax.spines[s_].set_visible(True); ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "figS5_bronchiectasis_hospital.png"), dpi=300)


def figS8_lift_RA(outdir):
    """S8：RA 队列内低蛋白血症/营养不良组各伴发病的 Lift = P(X|A)/P(X)（数据：RA1 '14低蛋白血症'；v7 的 'v5' 版本已淘汰）。红=FDR q<0.05。"""
    t = sheet("ra1", "14低蛋白血症").set_index("伴发病")
    items = ["肾功能不全", "贫血", "电解质紊乱", "肺部感染", "非肺感染", "实体恶性肿瘤"]
    d = t.loc[[i for i in items if i in t.index]].sort_values("Lift=P(X|A)/P(X)")
    fig, ax = plt.subplots(figsize=(7.5, 3.5), dpi=300)
    cols = ["#E8685A" if q < 0.05 else "#4A90C4" for q in d["q_BH"]]
    ax.barh(range(len(d)), d["Lift=P(X|A)/P(X)"], color=cols, edgecolor="white", 
            height=0.98, alpha=0.9)
    for i, (v, lo, hi) in enumerate(zip(d["Lift=P(X|A)/P(X)"], d["RR_CI下"], d["RR_CI上"])):
        ax.text(v + 0.04, i, f"{v:.2f}x", va="center", fontsize=9.5, fontweight='bold', color="#444444")
    ax.axvline(1.0, color="#888888", ls="--", lw=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([en(k) for k in d.index], fontsize=9.5)
    ax.set_xlabel("Lift = P(X | hypoalbuminaemia) / P(X)  (RA cohort, n = 1,315)", 
                  fontsize=10.5, fontweight='bold')
    ax.set_title("Hypoalbuminaemia/Malnutrition co-occurring comorbidity Lift (RA cohort)", 
                 fontsize=11, fontweight='bold', loc='left')
    ax.legend(handles=[mpatches.Patch(color="#E8685A", label="FDR q<0.05"), 
                       mpatches.Patch(color="#4A90C4", label="q ≥ 0.05"), 
                       plt.Line2D([0], [0], color="#888888", ls="--", label="Lift = 1")], 
              loc="lower right", fontsize=8)
    fig.tight_layout(); save(fig, os.path.join(outdir, "figS8_lift_RA_cohort.png"), dpi=300)


def figS9_weights(outdir):
    """S9：RA-BACI 条目权重表。蓝=与已发表 BACI 条目对应；灰=BACI 中没有（本研究新增）；橙=RA 导向条目；
    空心菱形=已发表 BACI 点数；左侧灰字=患病率（取自 index 出院事件表的患者级累计标志，近似全病程）。
    v7 把心衰/脑血管病/肾病标成'原始 BACI'、把肺动脉高压标成'扩展项'，均已更正。"""
    prov = sheet("ra4", "BACI条目对照"); ep = sheet("ra4", "index出院事件表")
    prov = prov[prov["RA-BACI点数"].notna() & ~prov["RA-BACI条目"].astype(str).str.startswith("（")].copy()
    pat = ep.groupby("住院号")[[c for c in ep.columns if c.startswith("cum_")]].max()
    prev = {k.replace("cum_", ""): 100 * pat[k].mean() for k in pat.columns}
    def kind(st):
        return "pub" if st.startswith("对应") or st.startswith("原文条目") else ("add" if st.startswith("非 BACI") else "ra")
    prov["kind"] = prov["状态"].map(kind)
    prov = prov.sort_values(["RA-BACI点数"], ascending=False).reset_index(drop=True)
    cmap = {"pub": "#2E75B6", "add": "#8C8C8C", "ra": "#E8922F"}
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    y = np.arange(len(prov))[::-1]
    ax.barh(y, prov["RA-BACI点数"], color=[cmap[k] for k in prov["kind"]], edgecolor="white", height=0.98, alpha=0.92)
    for yi, (_, r) in zip(y, prov.iterrows()):
        xl = max(r["RA-BACI点数"], r["已发表点数"] if pd.notna(r["已发表点数"]) else 0) + 0.25
        ax.text(xl, yi, f"{int(r['RA-BACI点数'])}", va="center", fontweight="bold", color=cmap[r["kind"]], fontsize=10)
        if pd.notna(r["已发表点数"]):
            ax.scatter(r["已发表点数"], yi, marker="D", s=46, facecolor="white", edgecolor="#111111", zorder=3, linewidth=1.2)
        ax.text(-0.15, yi, f"{prev.get(r['RA-BACI条目'], float('nan')):.0f}%", ha="right", va="center", color="#7F8C8D", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([en(k) for k in prov["RA-BACI条目"]], fontsize=9.5)
    ax.set_xlim(-1.9, 10)
    ax.set_xlabel("RA-BACI points", fontsize=10.5, fontweight='bold')
    ax.axvline(0, color="#CCCCCC", lw=0.8)
    ax.text(6.4, y[len(y) // 2 + 1], "Age term (not in BACI):\n50-59 y +1\n60-69 y +2\n70-79 y +3\n≥80 y +4", fontsize=8.5, 
            bbox=dict(boxstyle="round", fc="#F1F3F5", ec="#CCCCCC"))
    ax.legend(handles=[mpatches.Patch(color=cmap["pub"], label="Matches a published BACI item"), 
                       mpatches.Patch(color=cmap["add"], label="Not a BACI item (added)"),
                       mpatches.Patch(color=cmap["ra"], label="RA-oriented item"), 
                       plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor="#111111", label="Published BACI points")],
              loc="lower right", fontsize=8)
    ax.set_title("RA-BACI comorbidity weight table (grey figures on the left = prevalence)", 
                 fontsize=11, fontweight="bold", loc="left")
    for s_ in ["top", "right", "bottom", "left"]:
        ax.spines[s_].set_visible(True); ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "figS9_RA_BACI_weights.png"), dpi=300)


def figS10_shap(outdir):
    """S10：GB 模型（全部 index 出院上拟合，仅描述）的平均 |SHAP|；红=共病成分（标注 RA-BACI 权重），深蓝=利用/人口学变量。"""
    imp = sheet("ra4", "特征重要性")
    en_f = {"los_index": "Index length of stay", "age_index": "Age at index discharge", "n_prior_hosp": "Previous admissions", "sex_male": "Male sex"}
    imp["name"] = [en_f.get(f, en(f.replace("cum_", ""))) for f in imp["feature"]]
    imp = imp.sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    cols = ["#1F3864" if not f.startswith("cum_") else "#C0504D" for f in imp["feature"]]
    ax.barh(imp["name"], imp["importance"], color=cols, height=0.98, alpha=0.95)
    for yy, (v, w, f) in enumerate(zip(imp["importance"], imp["BACI权重"], imp["feature"])):
        ax.text(v + 0.005, yy, f"{v:.3f}" + (f"  (weight {int(w)})" if f.startswith("cum_") else ""), va="center", fontsize=7)
    ax.set_xlabel("Mean |SHAP value| (gradient boosting; all index discharges; descriptive only)", 
                  fontsize=10.5, fontweight='bold')
    ax.set_xlim(0, imp["importance"].max() * 1.35)
    ax.tick_params(labelsize=8)
    ax.grid(axis="x", color="#E8E6E0", linewidth=0.5)
    ax.set_axisbelow(True)
    for s_ in ["bottom", "left"]:
        ax.spines[s_].set_visible(True)
        ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "figS10_shap.png"), dpi=300)


def figS11_los(outdir):
    """S11：全病程（描述性）RA-BACI 分层的住院天数箱线图 + 单因素 ANOVA（'全病程RA_BACI(描述)'）。
    该分层与住院天数都随住院次数累积，梯度部分是机械性的，图注已注明。"""
    d = sheet("ra4", "全病程RA_BACI(描述)")
    order = ["低危", "中危", "高危", "极高危"]; labs = ["Low risk", "Moderate risk", "High risk", "Very high risk"]
    groups = [d.loc[d["RA_BACI风险分层"] == k, "住院天数"].dropna().values for k in order]
    F, p = stats.f_oneway(*groups)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    bp = ax.boxplot(groups, positions=range(4), widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="white", lw=2.2))
    for patch, c in zip(bp["boxes"], TIER_COL):
        patch.set_facecolor(c); patch.set_alpha(0.85)
    means = [g.mean() for g in groups]
    ax.plot(range(4), means, color="#2C2C2A", marker="o", lw=2, label="Mean")
    for i, m in enumerate(means):
        ax.text(i, m + 0.9, f"{m:.1f}d", ha="center", fontweight="bold", fontsize=9)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{l}\n(n={len(g)})" for l, g in zip(labs, groups)])
    ax.set_ylabel("Length of stay of the first RA-coded admission (days)", fontsize=10.5, fontweight='bold')
    ax.set_title("Length of stay by RA-BACI tier (whole-course score; descriptive)",
                 fontsize=11, fontweight="bold", loc="left")
    ax.text(0.49, 0.97, f"One-way ANOVA F = {F:.1f}, p {'<0.001' if p < 0.001 else f'= {p:.3f}'}", 
            transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="#DDDDDD"))
    ax.legend(loc="upper left", frameon=False)
    for s_ in ["bottom", "left"]:
        ax.spines[s_].set_visible(True); ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "figS11_los_by_tier.png"), dpi=300)


def figS14_tumour(outdir):
    """S14：合并肿瘤患者的全病程 RA-BACI（描述性）。左：无肿瘤 vs 统一口径肿瘤（Welch t 检验）；右：按部位的均值。"""
    w = sheet("ra1", "RA患者宽表"); r = sheet("ra4", "全病程RA_BACI(描述)")
    m = w.merge(r[["住院号", "RA_BACI"]], on="住院号", how="inner")
    t1, t0 = m.loc[m["any_malignancy"] == 1, "RA_BACI"], m.loc[m["any_malignancy"] == 0, "RA_BACI"]
    tt, p = stats.ttest_ind(t1, t0, equal_var=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    bp = a.boxplot([t0, t1], positions=[0, 1], widths=0.5, patch_artist=True, medianprops=dict(color="#222222", lw=2))
    for patch, c in zip(bp["boxes"], ["#D0D3D6", "#C9524A"]):
        patch.set_facecolor(c); patch.set_alpha(0.9)
    a.set_xticks([0, 1])
    a.set_xticklabels([f"No malignancy\n(n={len(t0)})", f"Malignancy\n(n={len(t1)})"])
    a.set_ylabel("RA-BACI score (whole course)", fontsize=10.5, fontweight='bold')
    top = max(t0.max(), t1.max()) * 1.04
    a.plot([0, 0, 1, 1], [top, top * 1.02, top * 1.02, top], color="k", lw=1); a.text(0.5, top * 1.03, "***" if p < 0.001 else f"p={p:.3f}", ha="center", fontsize=11)
    a.set_title("(A) Malignancy status (solid or haematological) vs RA-BACI\n(Welch t-test)", 
                fontsize=11, fontweight="bold", loc="left", pad=8)
    sites = [("T_呼吸系统肿瘤", "Respiratory"), ("T_消化系统肿瘤", "Digestive"), ("T_女性特有肿瘤", "Female-specific"), ("T_血液系统肿瘤_子", "Haematological"), ("T_泌尿系统肿瘤", "Urinary"), ("T_其他/未分类实体瘤", "Other solid")]
    rows = [(lab, m.loc[m[c] == 1, "RA_BACI"].mean(), int((m[c] == 1).sum())) for c, lab in sites if c in m.columns and (m[c] == 1).sum() > 0]
    b.bar(range(len(rows)), [x[1] for x in rows], color="#C9524A", alpha=0.9, width=0.55)
    for i, (lab, mean, n) in enumerate(rows):
        b.text(i, mean + 0.3, f"{mean:.1f}\n(n={n})", ha="center", fontsize=8.5, fontweight='bold')
    b.axhline(m["RA_BACI"].mean(), color="#1F3864", ls="--", lw=1.4, label=f"Cohort mean = {m['RA_BACI'].mean():.1f}")
    b.set_xticks(range(len(rows)))
    b.set_xticklabels([x[0] for x in rows], rotation=20, ha="right")
    b.set_ylabel("Mean RA-BACI score", fontsize=10.5, fontweight='bold')
    b.legend(loc="upper left", frameon=False)
    b.set_title("(B) Mean RA-BACI by tumour site (sites may overlap)", fontsize=11, fontweight="bold", loc="left", pad=14)
    fig.suptitle("RA-BACI Score in Patients with Comorbid Malignancy (unified definition)", fontsize=12, fontweight="bold")
    fig.tight_layout(); save(fig, os.path.join(outdir, "figS14_tumour_RA_BACI.png"), dpi=300)


def figS15_flow(outdir):
    """S15：预测流程图（数字取自 RA4 '预测流程表'）。"""
    f = sheet("ra4", "预测流程表").set_index("step")
    g = lambda k, c="n": int(f.loc[k, c])
    from matplotlib.patches import FancyBboxPatch
    n_ra_adm = g("RA cohort: all admissions"); n_idx = g("Index discharges at/after first RA-coded admission")
    ev_idx = int(f.loc["Index discharges at/after first RA-coded admission", "n_events"]); ev_all = int(f.loc["RA cohort: all admissions", "n_events"])
    n_over = g("Excluded: next admission overlaps index stay (invalid dates)"); n_fu = g("Excluded: <30 d follow-up and no event")
    fin = f.loc["Eligible index discharges (analysis units)"]; n_ev_pat = g("Patients with >=1 event")
    fig, ax = plt.subplots(figsize=(7.5, 8.6), dpi=200); ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.axis("off")
    def box(x, y, w, h, t, fc="#EAF1FB", ec="#1F3864", fs=8.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")
    arrow = lambda x1, y1, x2, y2: ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#1F3864", lw=1.2))
    ax.text(5, 11.9, "Prediction flow diagram", ha="center", fontsize=11, fontweight="bold")
    box(1.6, 10.4, 5.4, 1.0, f"All admission records\n{N_ADM_ALL:,} admissions; {N_HOSP:,} inpatients", bold=True); arrow(4.3, 10.4, 4.3, 9.75)
    box(1.6, 8.75, 5.4, 1.0, f"Patients with RA (≥1 RA-coded admission)\n{g('RA cohort: all admissions', 'n_patients'):,} patients; {n_ra_adm:,} admissions"); arrow(4.3, 8.75, 4.3, 7.2)
    box(7.3, 7.55, 2.6, 1.2, f"Excluded: {n_ra_adm - n_idx} discharges\nbefore the first RA-coded\nadmission ({ev_all - ev_idx} of the {ev_all}\noriginal events)", fc="#FDF1E7", ec="#C0504D", fs=7.2)
    ax.plot([4.3, 7.3], [8.15, 8.15], color="#1F3864", lw=1.2)
    box(1.6, 6.2, 5.4, 1.0, f"Index discharges at/after the first RA-coded admission\n{n_idx:,} index discharges ({ev_idx} events)"); ax.plot([4.3, 4.3], [6.2, 5.6], color="#1F3864", lw=1.2)
    box(0.1, 4.1, 3.2, 1.0, f"Excluded: next admission\noverlaps the index stay\n(invalid dates), n = {n_over}", fc="#FDF1E7", ec="#C0504D", fs=7.5)
    box(6.5, 4.1, 3.4, 1.0, f"Excluded: <30 days of\nfollow-up and no event,\nn = {n_fu}", fc="#FDF1E7", ec="#C0504D", fs=7.5)
    ax.plot([1.7, 8.2], [5.6, 5.6], color="#1F3864", lw=1.2); arrow(1.7, 5.6, 1.7, 5.1); arrow(8.2, 5.6, 8.2, 5.1); arrow(4.3, 5.6, 4.3, 3.6)
    box(1.0, 2.3, 6.6, 1.3, f"Analysis dataset: {int(fin['n']):,} index discharges, {int(fin['n_patients']):,} patients\n{int(fin['n_events'])} RA-related readmissions within 30 days ({n_ev_pat} patients; {100 * fin['n_events'] / fin['n']:.1f}%)\nPredictors: information on or before the index discharge only", fc="#E2F0D9", ec="#2E7D32", bold=True, fs=8)
    arrow(4.3, 2.3, 4.3, 1.6)
    box(1.0, 0.35, 6.6, 1.25, "Models M0–M3 (and M1b): patient-grouped, stratified,\nrepeated 5×5-fold cross-validation; no hyperparameter tuning;\nstandardisation within training folds", fc="#FFFFFF", fs=8)
    fig.savefig(os.path.join(outdir, "figS15_prediction_flow.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved figS15")


def figS4_km(outdir):
    """S4：RA 首诊后首次记录某共病的累计发生率（Kaplan–Meier，1−S）。
    风险集=RA 首诊时（±30 天）尚未记录该共病者，事件=之后首次记录，删失=末次出院。
    v7 曲线只纳入发生事件者（无删失），在约 5 年处陡升到 100%，并非 Kaplan–Meier，已作废。"""
    from lifelines import KaplanMeierFitter
    s = sheet("ra3", "生存数据_RA后首次记录")
    pal = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    for (k, g), c in zip(s.groupby("共病", sort=False), pal):
        km = KaplanMeierFitter().fit(g["time_years"], g["event"], label=f"{en(k)} (n at risk={len(g)}, events={int(g['event'].sum())})")
        km.plot_cumulative_density(ax=ax, ci_show=True, color=c, lw=2)
    ax.set_xlim(0, 10)
    ax.set_xlabel("Years from the first RA-coded admission", fontsize=10.5, fontweight='bold')
    ax.set_ylabel("Cumulative incidence of first recording", fontsize=10.5, fontweight='bold')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.grid(True, color="#E5E5E5")
    ax.set_title("First recording of comorbidities after the first RA-coded admission\n(Kaplan–Meier; censored at last discharge; 95% CI)",
                 fontsize=10.5, fontweight="bold", loc='left')
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)
    for s_ in ["bottom", "left"]:
        ax.spines[s_].set_visible(True)
        ax.spines[s_].set_edgecolor("#888888")
    fig.tight_layout(); save(fig, os.path.join(outdir, "figS4_km_first_recording.png"), dpi=300)


# =============================================================================
# 主流程
# =============================================================================
def run_fig5(o):
    z = load_classes(PATHS["ra1"]); cls = dict(zip(z["共病"], z["cls"]))
    edges = sheet("ra3", "边级比较_全院vsRA"); rules = sheet("ra3", "规则_全院")
    nodes, n, cooc = build_counts(edges); fig5_directed(rules, cooc, n, cls, o)


def run_S1(o):
    z = load_classes(PATHS["ra1"]); cls = dict(zip(z["共病"], z["cls"]))
    nodes, n, cooc = build_counts(sheet("ra3", "边级比较_全院vsRA")); figS1_adjacency(nodes, cooc, n, cls, o)


def run_S2(o):
    figS2_partition(load_classes(PATHS["ra1"]), o)


def run_S6(o):
    nodes, n, cooc = build_counts(sheet("ra3", "边级比较_全院vsRA")); figS6_condprob(cooc, n, o)


def run_S7(o):
    figS7_transition(PATHS["ra3"], o)


REGISTRY = [("fig1", fig1_flow), ("fig2", fig2_prevalence), ("fig3", fig3_age), ("fig4", fig4_sequence), ("fig5", run_fig5), ("fig6", fig6_tiers),
            ("fig7", fig7_roc_calibration), ("figS1", run_S1), ("figS2", run_S2), ("figS3", figS3_hypoalbuminaemia), ("figS4", figS4_km),
            ("figS5", figS5_bronchiectasis), ("figS6", run_S6), ("figS7", run_S7), ("figS8", figS8_lift_RA), ("figS9", figS9_weights),
            ("figS10", figS10_shap), ("figS11", figS11_los), ("figS12", figS12_tiers), ("figS14", figS14_tumour), ("figS15", figS15_flow)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra1", default="output_R1V8/RA1_R1V8_results.xlsx")
    ap.add_argument("--ra2", default="output_R1V8/RA2_R1V8_results.xlsx")
    ap.add_argument("--ra3", default="output_R1V8/RA3_R1V8_results.xlsx")
    ap.add_argument("--ra4", default="output_R1V8/RA_baci_results_R1V9.xlsx")
    ap.add_argument("--outdir", default="figures_R1V8"); ap.add_argument("--only", default="", help="逗号分隔，如 fig2,figS9；默认全部")
    a = ap.parse_args()
    PATHS.update(ra1=a.ra1, ra2=a.ra2, ra3=a.ra3, ra4=a.ra4)
    os.makedirs(a.outdir, exist_ok=True)
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    for name, fn in REGISTRY:
        if only and name not in only:
            continue
        try:
            print(f"[{name}]"); fn(a.outdir)
        except (KeyError, FileNotFoundError) as e:
            print(f"  跳过 {name}：{e}")
        except Exception as e:  # 单图失败不影响其他图
            print(f"  失败 {name}：{type(e).__name__}: {e}")
    print("done ->", a.outdir)


if __name__ == "__main__":
    main()
