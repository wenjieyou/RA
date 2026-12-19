#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ra_shared_R1v8.py —— RA1–RA4（v8）共用的定义与工具函数
=====================================================
为什么需要这个文件（来自对 v7 四个 notebook 的核对）：
  1) RA1 与 RA2 的 ICD10_MAP 完全一致（53 类），但 RA3（序列/网络）内嵌的是更早版本（43 类，
     且有 12–13 个同名疾病的正则不同，如"肺结节/肺占位"、"心力衰竭"、"肝脏疾病"），
     因此论文中来自 RA1（如肺结节 41.6%）与来自 RA3（如肺结节 n=33）的数字口径不一致。
  2) RA4 内嵌的是另一套 RA-BACI 专用词典（36 类，如"肝脏疾病"仅含肝硬化），应在论文中单独命名，
     不得与 RA1 的同名宽口径疾病混用。
  3) 肿瘤有三种口径（ICD10_MAP 合并=89 人；TUMOR_SUBMAP 仅 43 人；RA2/RA3 又各自不同），
     此处统一为：any_malignancy = ICD10_MAP 的 实体恶性肿瘤 ∪ 血液系统肿瘤；
     部位亚类用 TUMOR_SUBMAP，未被命中者归入"其他/未分类实体瘤"，使亚类之和与总数对得上。
  4) "同步"的定义只用一个：|首次出现日期 − RA 首诊日期| ≤ SYNC_DAYS（默认 30 天）。
所有 R1v8 脚本都应从本文件 import，不再在各 notebook 里各写一份。

本文件中的 ICD10_MAP / TUMOR_SUBMAP / DISEASE_CATEGORY 逐字取自 RA1-v7（单元格 7、8、9）。
"""
import re
import warnings
from functools import lru_cache
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
import numpy as np
import pandas as pd

from scipy import stats

warnings.filterwarnings("ignore")

# 全局绘图样式
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

# 分类颜色与标签映射 [15]
COL = {"util": "#C0392B", "none": "#2471A3", "rare": "#1E8449", "untested": "#7F8C8D"}
CLASS_LABEL = {
    "util": "Utilisation-associated",
    "none": "Not associated",
    "rare": "Prespecified rare",
    "untested": "Not tested (<20 patients)"
}

# 19个焦点共病列表 [16]
FOCUS = [
    "间质性肺病", "支气管扩张", "慢阻肺", "肺部感染", "胸膜病变", "肺结节/肺占位",
    "肺动脉高压", "骨质疏松", "干燥综合征", "心力衰竭", "静脉血栓", "贫血",
    "低蛋白血症/营养不良", "肾功能不全", "高血压", "冠心病", "脑血管病", "动脉硬化", "糖尿病"
]


SYNC_DAYS = 30          # 同步诊断窗口（全文唯一定义）
WINDOW_DAYS = 30        # 再入院窗口
RA_PATTERN = r"类风湿[性]?关节炎|血清反应[阳阴]性[的]?类风湿"
RA_PATTERN_RA1 = ("类风湿关节炎|类风湿性关节炎|血清反应阳性的类风湿|血清反应阴性的类风湿|"
                  "血清反应阳性类风湿|血清反应阴性类风湿")   # RA1 单元格3 的病例识别正则（逐字）
# ---- from RA1-v7 notebook cell 7 (verbatim) ----
ICD10_MAP = {

    # ── RA 本身 ─────────────────────────────────────────────────────────────
    "类风湿关节炎": [
        r"类风湿[性]?关节炎",
        r"血清反应[阳阴]性[的]?类风湿",
    ],

    # ── 呼吸系统 ─────────────────────────────────────────────────────────────
    "支气管扩张": [
        r"支气管扩张",
    ],
    "间质性肺病": [
        r"间质性肺[炎病]",
        r"肺间质纤维化",
        r"类风湿性关节炎伴肺间质",
    ],
    "慢阻肺": [
        r"慢性阻塞性肺",
        r"慢阻肺",
        r"COPD",
        # 注：慢性支气管炎已从本类独立拆出（v5修订，Stage2要求）
    ],
    # ★ v5新增：慢性支气管炎从慢阻肺独立拆出
    "慢性支气管炎": [
        r"慢性支气管炎",
    ],
    "肺部感染": [
        r"肺炎",
        r"肺部感染",
        r"支气管肺炎",
        r"大叶性肺炎",
    ],
    "胸膜病变": [
        r"胸膜炎",
        r"胸腔积液",
        r"胸膜增厚",
        r"胸膜肥厚",       # ★ v5扩充：覆盖词典盲区"胸膜肥厚"
        r"类风湿性胸膜",
    ],
    "呼吸衰竭": [
        r"呼吸衰竭",
        r"呼吸功能不全",
    ],
    "肺动脉高压": [
        r"肺动脉高压",
        r"肺高压",
    ],
    # ★ v4新增，v5扩充：覆盖词典盲区中"肺诊断性影像异常"系列
    "肺结节/肺占位": [
        r"肺结节",
        r"肺占位",
        r"肺占位性病变",
        r"肺部影像学异常",
        r"肺部阴影",
        r"肺部肿物",
        r"肺诊断性影像异常",           # ★ v5扩充（词典盲区第2位，频次471）
        r"肺诊断性影像检查的异常所见",  # ★ v5扩充（词典盲区第4位，频次346）
        r"腹部诊断性影像异常",          # ★ v5扩充（词典盲区，频次65，影像综合）
    ],
    # ★ v5新增：肺气肿独立分类（词典盲区第7位，频次233）
    "肺气肿": [
        r"肺气肿",
        r"肺气肿合并肺大泡",
        r"肺大泡",
    ],
    # Bug3修复（v4保留）：补充 r"结核病" r"TB"
    "肺结核": [
        r"肺结核",
        r"结核性",
        r"结核病",
        r"TB",
    ],

    # ── 骨骼肌肉 ─────────────────────────────────────────────────────────────
    "骨质疏松": [
        r"骨质疏松",
        r"骨密度降低",
        r"骨量减少",
    ],
    "骨关节病": [
        r"骨关节[炎病]",
        r"退行性关节",
        r"骨性关节炎",
    ],

    # ── 心血管系统 ───────────────────────────────────────────────────────────
    "高血压": [
        r"高血压",
        r"原发性高血压",
        r"继发性高血压",
    ],
    "冠心病": [
        r"冠[状动脉]心病",
        r"冠心病",
        r"心绞痛",
        r"心肌梗[塞死]",
    ],
    "心力衰竭": [
        r"心力衰竭",
        r"心衰",
        r"心功能不全",
        r"心功能[Ⅰ-Ⅳ级\d]",  # ★ v5扩充：覆盖"心功能Ⅲ级"等写法
    ],
    "心律失常": [
        r"心律失常",
        r"心房颤动",
        r"心房扑动",
        r"室性心动过速",
    ],
    "心脏瓣膜病": [
        r"心脏瓣膜",
        r"瓣膜病",
        r"二尖瓣",
        r"主动脉瓣",
    ],
    "脑血管病": [
        r"脑血管[病意外]",
        r"脑梗[塞死]",
        r"脑出血",
        r"卒中",
        r"脑卒中",
        r"短暂性脑缺血",
    ],
    "动脉硬化": [
        r"动脉硬化",
        r"动脉粥样硬化",
        r"颈动脉斑块",
    ],
    "静脉血栓": [
        r"静脉血栓",
        r"深静脉血栓",
        r"肺栓塞",
        r"血栓栓塞",
        r"下肢静脉肌间血栓",  # ★ v5扩充（词典盲区第19位，频次72）
        r"下肢深静脉血栓",
    ],
    # ★ v5新增：凝血功能异常（覆盖D-二聚体升高等，反映RA高凝状态）
    "凝血功能异常": [
        r"D-二聚体升高",
        r"D二聚体升高",
        r"凝血功能异常",
        r"凝血功能障碍",
        r"弥散性血管内凝血",
        r"DIC",
        r"纤维蛋白原升高",
    ],

    # ── 代谢/内分泌 ──────────────────────────────────────────────────────────
    "高血脂": [
        r"高脂血症",
        r"高血脂",
        r"血脂异常",
        r"高胆固醇",
        r"高甘油三酯",
        r"混合性高脂血症",  # ★ v5扩充：覆盖常见写法
    ],
    "糖尿病": [
        r"糖尿病",
        r"2型糖尿病",
        r"1型糖尿病",
        r"糖耐量异常",
    ],
    "高尿酸血症": [
        r"高尿酸血症",
        r"痛风",
        r"尿酸升高",
    ],
    "甲状腺疾病": [
        r"甲状腺",
        r"甲亢",
        r"甲减",
        r"甲状腺功能",
        r"桥本",
        r"甲状腺炎",
    ],
    # ★ v5新增：高同型半胱氨酸血症（词典盲区第18位，频次76；免疫炎症/心血管风险）
    "高同型半胱氨酸血症": [
        r"高同型半胱氨酸血症",
        r"同型半胱氨酸升高",
        r"HCY升高",
        r"Hcy升高",
    ],
    # 修改（v4保留）：原"电解质紊乱"拆分为两个独立类别
    "低蛋白血症/营养不良": [
        r"低蛋白血症",
        r"低白蛋白血症",
        r"营养不良",
        r"蛋白质营养不良",
        r"低营养状态",
        r"营养缺乏",
    ],
    "电解质紊乱": [
        r"电解质紊乱",
        r"电解质代谢紊乱",  # ★ v5扩充（词典盲区第14位，频次107）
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
    # Bug2修复（v4保留）：r"感染" 加负向前瞻排除"感染性心内膜炎"
    "非肺感染": [
        r"感染(?!性心内膜炎)",
        r"败血症",
        r"脓毒症",
        r"泌尿系感染",
        r"皮肤感染",
        r"软组织感染",
        r"肠道感染",
    ],

    # ── 风湿/免疫 ─────────────────────────────────────────────────────────────
    "干燥综合征": [
        r"干燥综合征",
        r"Sjogren",
        r"继发性干燥",
    ],
    "其他风湿病": [
        r"系统性红斑狼疮",
        r"强直性脊柱炎",
        r"银屑病关节炎",
        r"混合性结缔组织",
    ],

    # ── 消化系统 ─────────────────────────────────────────────────────────────
    "胃炎_溃疡": [
        r"胃炎",
        r"胃溃疡",
        r"十二指肠溃疡",
        r"消化性溃疡",
        r"胃食管反流",
    ],
    "胆囊疾病": [
        r"胆囊炎",
        r"胆石症",
        r"胆囊结石",
        r"胆囊息肉",
    ],
    "肝脏疾病": [
        r"肝[炎硬化]",
        r"肝功能异常",
        r"脂肪肝",
        r"肝损",
        r"药物性肝",
        r"乙肝表面抗原携带者",   # ★ v5扩充（词典盲区第11位，频次125）
        r"乙型肝炎病毒携带",
        r"肝功能不全",            # ★ v5扩充（词典盲区第16位，频次86）
        r"肝功能检查的异常结果",  # ★ v5扩充（词典盲区第23位，频次64）
    ],

    # ── 血液 ─────────────────────────────────────────────────────────────────
    "贫血": [
        r"贫血",
        r"缺铁性贫血",
        r"慢性病贫血",
        r"血红蛋白降低",
    ],

    # ── 肾脏 ─────────────────────────────────────────────────────────────────
    "肾功能不全": [
        r"肾功能不全",
        r"慢性肾病",
        r"肾功能衰竭",
        r"肾衰",
        r"肾小球肾炎",
    ],
    # v4新增
    "肾囊肿/肾病变": [
        r"肾囊肿",
        r"单纯性肾囊肿",
        r"后天性肾囊肿",
        r"肾囊性病变",
        r"肾占位",
        r"多囊肾",
    ],

    # ── 神经/精神 ────────────────────────────────────────────────────────────
    "神经系统": [
        r"周围神经病",
        r"神经病变",
        r"多发性神经炎",
        r"腕管综合征",
        r"脑萎缩",          # ★ v5扩充（词典盲区第21位，频次69）
        r"认知障碍",
        r"老年性痴呆",
    ],
    # ★ v5新增：心理/睡眠障碍（RA慢性病程中高发，频次可观）
    "心理/睡眠障碍": [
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
    # Bug1修复（v4保留）：键名"血液系统肿瘤"，补充白血病/骨髓瘤
    "血液系统肿瘤": [
        r"淋巴瘤",
        r"非霍奇金淋巴瘤",
        r"霍奇金淋巴瘤",
        r"白血病",
        r"多发性骨髓瘤",
        r"骨髓增生异常综合征",
        r"MDS",
    ],
    # Bug1修复（v4保留）：精化正则，避免误匹配
    "实体恶性肿瘤": [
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
    # ★ v5新增：肿瘤标记物异常（词典盲区第24-25位，需与实体肿瘤区分）
    "肿瘤标记物异常": [
        r"CA199升高",
        r"CA125升高",
        r"CEA升高",
        r"AFP升高",
        r"肿瘤标记物升高",
        r"肿瘤标志物升高",
        r"肿瘤标记物异常",
    ],

    # ══════════════════════════════════════════════════════════════════════════
    # ★ v5新增：偶然共病对照组
    # 科学依据：用于跨病种差异检验（χ²/Fisher检验）：
    # 若这些共病在RA/SLE/AS/老年对照组中患病率无显著差异(p>0.05)，
    # 则可严谨判定为"与免疫炎症机制无关的背景性偶然合并症"
    # ══════════════════════════════════════════════════════════════════════════

    # ★ 偶然共病①：前列腺增生（词典盲区第3位，频次380；年龄相关，无免疫特异性）
    "前列腺增生": [
        r"前列腺增生",
        r"良性前列腺增生",
        r"前列腺肥大",
        r"前列腺增大",
    ],

    # ★ 偶然共病②：肝脏良性占位（词典盲区第5/9位；年龄相关，无免疫特异性）
    "肝脏良性占位": [
        r"肝囊肿",
        r"肝血管瘤",
        r"肝脏占位",
        r"肝脏良性占位",
    ],

    # ★ 偶然共病③：泌尿系结石（词典盲区第6位，频次239；与RA无特异性关联）
    "泌尿系结石": [
        r"肾结石",
        r"输尿管结石",
        r"泌尿系结石",
        r"膀胱结石",
        r"尿路结石",
    ],

    # ★ 偶然共病④：脊柱退行性病变（词典盲区第8/12位；机械性退变，无免疫特异性）
    "脊柱退行性病变": [
        r"腰椎间盘突出",
        r"颈椎间盘突出",
        r"椎间盘突出",
        r"腰椎退行性",
        r"颈椎退行性",
        r"脊柱退行性",
        r"腰椎管狭窄",
        r"颈椎病",
    ],

    # ★ 偶然共病⑤：妇科良性病变（词典盲区第10/27位；性别/年龄相关，无免疫特异性）
    "妇科良性病变": [
        r"子宫平滑肌瘤",
        r"子宫肌瘤",
        r"乳房结节",
        r"乳腺结节",
        r"乳腺增生",
        r"卵巢囊肿",
        r"子宫内膜息肉",
    ],

    # ══════════════════════════════════════════════════════════════════════════
    # ★ v6新增：罕见但高价值区（Rare but Significant Cluster）
    # 科学依据（《界定RA相关表现与偶然合并》第二版）：
    # 即便例数少，也具有重要鉴别诊断意义，可在讨论中首次提出潜在关联
    # ══════════════════════════════════════════════════════════════════════════

    # ★ v6新增①：寰枢椎脱位（RA颈椎受累标志性表现，侵袭性表型特征）
    # 临床意义：RA侵犯C1-C2关节，可导致脊髓压迫，是RA特异性骨关节外表现
    "寰枢椎脱位": [
        r"寰枢[关节]*脱位",
        r"寰枢椎脱位",
        r"颈椎受累",
        r"颈椎不稳",
        r"C1[\-\s]*C2[^\d]",
        r"寰椎脱位",
        r"齿突受压",
    ],

    # ★ v6新增②：炎性肠病（RA肠道外表现，与IMID免疫机制高度相关）
    # 临床意义：IBD与RA共享IL-17/TNF-α通路，两者共病提示系统性免疫失调
    "炎性肠病": [
        r"克罗恩[病]?",
        r"Crohn",
        r"溃疡性结肠炎",
        r"炎症性肠病",
        r"炎性肠病",
        r"IBD",
    ],

    # ★ v6新增③：心脏传导阻滞（RA心脏受累谱，需与心脏瓣膜病区分）
    # 临床意义：RA炎性浸润传导束可引起各级传导阻滞，属心脏关节外表现
    "心脏传导阻滞": [
        r"房室传导阻滞",
        r"束支传导阻滞",
        r"心室内传导阻滞",
        r"左束支传导阻滞",
        r"右束支传导阻滞",
        r"完全性传导阻滞",
        r"传导阻滞",
    ],

    # ★ v6新增④：鼻窦炎（RA黏膜受累，与干燥综合征重叠综合征相关）
    # 临床意义：RA继发干燥综合征可影响鼻腔黏膜腺体，引起慢性鼻窦炎
    "鼻窦炎": [
        r"鼻窦炎",
        r"慢性鼻窦炎",
        r"急性鼻窦炎",
        r"上颌窦炎",
        r"额窦炎",
        r"筛窦炎",
    ],
}

# ---- from RA1-v7 notebook cell 8 (verbatim) ----
TUMOR_SUBMAP = {
    # 呼吸系统肿瘤（ICD10: C33-C34）
    "呼吸系统肿瘤": [
        r"肺癌",
        r"肺恶性肿瘤",
        r"支气管癌",
        r"肺[腺鳞小大]细胞癌",
        r"非小细胞肺癌",
        r"小细胞肺癌",
    ],
    # 消化系统肿瘤（ICD10: C15-C26）
    "消化系统肿瘤": [
        r"胃癌",
        r"胃恶性肿瘤",
        r"结直肠癌",
        r"结肠癌",
        r"直肠癌",
        r"食管癌",
        r"食管恶性肿瘤",
        r"肝癌",
        r"肝细胞癌",
        r"原发性肝癌",
        r"胰腺癌",
        r"胰腺恶性肿瘤",
        r"胆管癌",
        r"胆囊癌",
    ],
    # 女性特有肿瘤（ICD10: C50-C58）
    "女性特有肿瘤": [
        r"乳腺癌",
        r"乳腺恶性肿瘤",
        r"宫颈癌",
        r"子宫颈癌",
        r"卵巢癌",
        r"卵巢恶性肿瘤",
        r"子宫内膜癌",
        r"子宫体癌",
        r"子宫恶性肿瘤",
    ],
    # 血液系统肿瘤（ICD10: C81-C96）——与ICD10_MAP["血液系统肿瘤"]保持一致
    "血液系统肿瘤_子": [
        r"淋巴瘤",
        r"非霍奇金淋巴瘤",
        r"霍奇金淋巴瘤",
        r"白血病",
        r"急性白血病",
        r"慢性白血病",
        r"多发性骨髓瘤",
        r"骨髓增生异常综合征",
        r"MDS",
    ],
    # 泌尿系统肿瘤（ICD10: C60-C68）
    "泌尿系统肿瘤": [
        r"肾癌",
        r"肾细胞癌",
        r"肾盂癌",
        r"膀胱癌",
        r"膀胱恶性肿瘤",
        r"前列腺癌",
        r"前列腺恶性肿瘤",
    ],
}

# ---- from RA1-v7 notebook cell 9 (verbatim) ----
DISEASE_CATEGORY = {
    # 呼吸系统
    "支气管扩张":     "呼吸系统",
    "间质性肺病":     "呼吸系统",
    "慢阻肺":         "呼吸系统",
    "慢性支气管炎":   "呼吸系统",   # ★ v5新增
    "肺部感染":       "呼吸系统",
    "胸膜病变":       "呼吸系统",
    "呼吸衰竭":       "呼吸系统",
    "肺动脉高压":     "呼吸系统",
    "肺结节/肺占位":  "呼吸系统",
    "肺气肿":         "呼吸系统",   # ★ v5新增
    "肺结核":         "感染",
    # 心血管系统
    "高血压":         "心血管",
    "冠心病":         "心血管",
    "心力衰竭":       "心血管",
    "心律失常":       "心血管",
    "心脏瓣膜病":     "心血管",
    "脑血管病":       "心血管",
    "动脉硬化":       "心血管",
    "静脉血栓":       "心血管",
    "凝血功能异常":   "心血管",     # ★ v5新增
    # 代谢/内分泌
    "高血脂":               "代谢/内分泌",
    "糖尿病":               "代谢/内分泌",
    "高尿酸血症":           "代谢/内分泌",
    "甲状腺疾病":           "代谢/内分泌",
    "高同型半胱氨酸血症":   "代谢/内分泌",  # ★ v5新增
    "低蛋白血症/营养不良":  "营养消耗",
    "电解质紊乱":           "营养消耗",
    "贫血":                 "营养消耗",
    # 感染
    "非肺感染":    "感染",
    # 风湿/免疫
    "干燥综合征":  "风湿/免疫",
    "其他风湿病":  "风湿/免疫",
    # 消化系统
    "胃炎_溃疡":  "消化系统",
    "胆囊疾病":   "消化系统",
    "肝脏疾病":   "消化系统",
    # 肾脏
    "肾功能不全":   "肾脏",
    "肾囊肿/肾病变": "肾脏",
    # 骨骼肌肉
    "骨质疏松":  "骨骼肌肉",
    "骨关节病":  "骨骼肌肉",
    # 神经/精神
    "神经系统":       "神经/精神",
    "心理/睡眠障碍":  "神经/精神",  # ★ v5新增
    # 肿瘤
    "血液系统肿瘤":   "肿瘤",
    "实体恶性肿瘤":   "肿瘤",
    "肿瘤标记物异常": "肿瘤",       # ★ v5新增

    # ★ v5新增：偶然共病（对照组）—— 独立颜色桶，用于差异检验
    "前列腺增生":     "偶然共病（对照组）",
    "肝脏良性占位":   "偶然共病（对照组）",
    "泌尿系结石":     "偶然共病（对照组）",
    "脊柱退行性病变": "偶然共病（对照组）",
    "妇科良性病变":   "偶然共病（对照组）",

    # ★ v6新增：罕见高价值区（Rare but Significant Cluster）
    "寰枢椎脱位":   "罕见高价值（RA特异）",
    "炎性肠病":     "罕见高价值（RA特异）",
    "心脏传导阻滞": "罕见高价值（RA特异）",
    "鼻窦炎":       "罕见高价值（RA特异）",
}


# =============================================================================
# 工具：多重比较、置信区间
# =============================================================================
def bh_fdr(p):
    """Benjamini–Hochberg 校正，返回与输入同序的 q 值（NaN 保持 NaN）。"""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    q[ok] = out
    return q


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, c - h), min(1.0, c + h)


def or_ci(a, b, c, d):
    """2×2 表 [[a,b],[c,d]] 的 OR 及 Woolf 95%CI（有零格时加 0.5）。"""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    o = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return o, np.exp(np.log(o) - 1.96 * se), np.exp(np.log(o) + 1.96 * se)


def rr_ci(a, b, c, d):
    """RR=P(暴露结局|组1)/P(.|组2) 及 log-RR Wald 95%CI。a/b=组1 阳/阴；c/d=组2 阳/阴。"""
    n1, n2 = a + b, c + d
    if min(a, c) == 0 or n1 == 0 or n2 == 0:
        return np.nan, np.nan, np.nan
    rr = (a / n1) / (c / n2)
    se = np.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n2)
    return rr, np.exp(np.log(rr) - 1.96 * se), np.exp(np.log(rr) + 1.96 * se)


def two_group_test(a, b, c, d):
    """2×2 检验：期望频数<5 用 Fisher，否则 χ²（Yates 校正）。返回 (p, 方法)。"""
    tab = np.array([[a, b], [c, d]])
    if tab.sum() == 0 or (tab.sum(axis=0) == 0).any() or (tab.sum(axis=1) == 0).any():
        return np.nan, "NA"
    exp = tab.sum(1)[:, None] * tab.sum(0)[None, :] / tab.sum()
    if exp.min() < 5:
        return stats.fisher_exact(tab)[1], "Fisher"
    return stats.chi2_contingency(tab, correction=True)[1], "chi2"


# =============================================================================
# 共病提取（与 RA1-v7 的 extract_comorbidities 语义一致；按唯一文本缓存以提速）
# =============================================================================
_COMPILED = {d: [re.compile(p, flags=re.IGNORECASE) for p in pats] for d, pats in ICD10_MAP.items()}
_SPLIT = re.compile(r"[,，；;\n]")


@lru_cache(maxsize=None)
def _extract_one(text: str) -> frozenset:
    if not isinstance(text, str) or not text.strip():
        return frozenset()
    terms = [t.strip() for t in _SPLIT.split(text) if t.strip()]
    hits = set()
    for disease, pats in _COMPILED.items():
        if any(p.search(term) for term in terms for p in pats):
            hits.add(disease)
    return frozenset(hits)


@lru_cache(maxsize=None)
def _tumour_site_one(text: str) -> frozenset:
    if not isinstance(text, str) or not text.strip():
        return frozenset()
    hits = set()
    for site, pats in TUMOR_SUBMAP.items():
        if any(re.search(p, text) for p in pats):
            hits.add(site)
    return frozenset(hits)


def flag_admissions(df: pd.DataFrame, text_col="出院诊断") -> pd.DataFrame:
    """逐次住院 0/1 共病列（ICD10_MAP 全部键）+ TUMOR_SUBMAP 部位列（前缀 'T_'）。"""
    d = df.copy()
    sets = d[text_col].map(_extract_one)
    flags = pd.DataFrame({k: sets.map(lambda s, _k=k: int(_k in s)) for k in ICD10_MAP}, index=d.index)
    tsets = d[text_col].map(_tumour_site_one)
    tflags = pd.DataFrame({f"T_{k}": tsets.map(lambda s, _k=k: int(_k in s)) for k in TUMOR_SUBMAP}, index=d.index)
    return pd.concat([d, flags, tflags], axis=1)


# =============================================================================
# 数据读取
# =============================================================================
def load_admissions(path: str) -> pd.DataFrame:
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    df["入院时间"] = pd.to_datetime(df["入院时间"], errors="coerce")
    df["出院时间"] = pd.to_datetime(df["出院时间"], errors="coerce")
    return df.sort_values(["住院号", "入院时间", "出院时间"]).reset_index(drop=True)


# =============================================================================
# RA 队列（患者级，全病程累计共病——仅用于描述性/横断面分析，不得用于预测）
# =============================================================================
def build_ra_cohort(d: pd.DataFrame) -> pd.DataFrame:
    """d：flag_admissions() 的输出（已按 住院号、入院时间 排序）。
    返回 RA 患者宽表：累计共病(max)、RA 首诊日期/年龄(基准)、性别、住院次数、观察时长等。
    """
    flag_cols = list(ICD10_MAP) + [c for c in d.columns if c.startswith("T_")]
    cum = d.groupby("住院号")[flag_cols].max()
    first_ra = (d[d["类风湿关节炎"] == 1].sort_values("入院时间").drop_duplicates("住院号", keep="first")
                .set_index("住院号")[["入院时间", "出院时间", "年龄", "性别", "科室"]]
                .rename(columns={"入院时间": "RA首诊日期", "出院时间": "RA首诊出院日期", "年龄": "基准年龄"}))
    g = d.groupby("住院号")
    meta = pd.DataFrame({"住院次数": g.size(), "首次入院": g["入院时间"].min(), "末次出院": g["出院时间"].max()})
    p = cum.join(first_ra, how="inner").join(meta)
    p = p[p["类风湿关节炎"] == 1].copy()
    p["性别_男"] = (p["性别"].astype(str) == "男").astype(int)
    p["RA后观察年数"] = ((p["末次出院"] - p["RA首诊日期"]).dt.days / 365.25).clip(lower=0)
    p["回溯天数"] = (p["RA首诊日期"] - p["首次入院"]).dt.days      # RA 首诊之前可观察的天数（0=无回溯）
    p["高龄"] = (p["基准年龄"] >= 65).astype(int)
    # ---- 统一的肿瘤口径 ----
    p["any_malignancy"] = ((p["实体恶性肿瘤"] == 1) | (p["血液系统肿瘤"] == 1)).astype(int)
    site_cols = [f"T_{k}" for k in TUMOR_SUBMAP]
    p["T_其他/未分类实体瘤"] = ((p["实体恶性肿瘤"] == 1) & (p[site_cols].drop(columns=["T_血液系统肿瘤_子"]).sum(axis=1) == 0)).astype(int)
    p["any_malignancy_narrow"] = (p[site_cols].sum(axis=1) > 0).astype(int)   # 仅 TUMOR_SUBMAP 命中（v7 的"43人"口径）
    return p.reset_index()


# =============================================================================
# 再入院结局（与 RA1-v7 单元格21 / RA4-v8 相同的三步逻辑）
# =============================================================================
def is_regular_interval(intervals: pd.Series, reference_days=(28, 56, 84, 21, 42), tolerance=3, min_occurrences=2) -> bool:
    iv = intervals.dropna()
    if len(iv) < min_occurrences:
        return False
    return any(((iv - ref).abs() <= tolerance).sum() >= min_occurrences for ref in reference_days)


def add_readmission_outcome(d: pd.DataFrame, window: int = WINDOW_DAYS):
    """返回 (带结局列的逐次住院表, 流程计数 dict)。'非计划'为代理定义（数据中无入院类型字段）。"""
    d = d.sort_values(["住院号", "入院时间"]).copy()
    g = d.groupby("住院号", sort=False)
    d["next_admit"] = g["入院时间"].shift(-1)
    d["next_dx"] = g["出院诊断"].shift(-1)
    d["gap"] = (d["next_admit"] - d["出院时间"]).dt.days
    cand = d["gap"].between(0, window)
    pi = d[d["gap"].notna()].groupby("住院号")["gap"]
    regular = {pid for pid, grp in pi if is_regular_interval(grp)}
    d["is_regular_pt"] = d["住院号"].isin(regular)
    next_ra = d["next_dx"].fillna("").str.contains(RA_PATTERN, regex=True)
    d["y"] = (cand & next_ra & ~d["is_regular_pt"]).astype(int)
    d["y_noreg"] = (cand & next_ra).astype(int)
    d["y_any"] = cand.astype(int)
    n_cand = int(cand.sum()); n_reg = int((cand & d["is_regular_pt"]).sum()); n_fin = int(d["y"].sum())
    flow = {"candidate_30d": n_cand, "excluded_regular_pattern": n_reg,
            "excluded_next_not_RA": n_cand - n_reg - n_fin, "final_events": n_fin,
            "regular_patients_all": len(regular)}
    return d, flow