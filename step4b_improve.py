# -*- coding: utf-8 -*-
"""Step 4b：预训练模型的改进版 —— 针对已发现的失效模式做特征工程 + 超参调优。

改进思路（来自 step6 的错误分析结论）：
    错误分析发现模型在"用回答长度当捷径"：15 字符的短回答被判成"没回答"，
    7339 字符的长回答被判成"模糊"。也就是说模型学到的是长度相关性，而不是
    "回答是否覆盖了问题所要求的信息"。

因此改进方案是：在预训练句向量之外，**显式构造"信息覆盖度"类特征**，
    把长度这一干扰项从"隐含捷径"变成"显式可控的输入"，同时补上：
      · 回答长度 / 问题长度 / 长度比（对数）
      · 问题实词在回答中的覆盖率（直接对应"是否回答了问题"）
      · 拒答标记计数、回避/转折标记计数
      · 句子数
再对逻辑回归的正则强度 C 做交叉验证调优。

对照组：
    基线 B      MiniLM 句向量 4 段拼接（1536 维，C=1.0）
    改进 B+     上述 + 10 维统计特征（1546 维，C 由 CV 选出）
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

import config
from common import (LabelMap, add_y, evaluate, load_frames, save_predictions,
                    set_seed, stable_group_ids)

set_seed(config.SEED)

tr, te, meta = load_frames()
lm = LabelMap.load(config.DATA_DIR / "label_map.json")
tr, te = add_y(tr, lm), add_y(te, lm)

CACHE = config.OUT_DIR / "cache"
if not (CACHE / "st_train.npy").exists():
    raise SystemExit("缺少句向量缓存，请先运行 step4_pretrained.py。")
E_tr, E_te = np.load(CACHE / "st_train.npy"), np.load(CACHE / "st_test.npy")

# --------------------------------------------------------------------------- #
# 1. 统计特征：把"信息覆盖度"显式表达出来
# --------------------------------------------------------------------------- #
REFUSAL = ["i don't know", "i do not know", "can't", "cannot", "won't", "will not",
           "not going to", "no comment", "i'm not sure", "i am not sure",
           "haven't", "have not", "won't get into", "not prepared"]
EVASION = ["but", "however", "look", "well", "let me", "as i said", "as i've said",
           "the fact is", "what i can tell you", "i'll tell you", "and so"]
STOP = set(ENGLISH_STOP_WORDS)
WORD = re.compile(r"[a-zA-Z']+")


def coverage(q: str, a: str) -> float:
    """问题里的实词有多大比例出现在回答中——直接近似"是否回应了问题"。"""
    qw = {w.lower() for w in WORD.findall(str(q))} - STOP
    qw = {w for w in qw if len(w) > 2}
    if not qw:
        return 0.0
    aw = {w.lower() for w in WORD.findall(str(a))}
    return len(qw & aw) / len(qw)


def stats_frame(df: pd.DataFrame) -> np.ndarray:
    q = df["text_a"].fillna("").astype(str)
    a = df["text_b"].fillna("").astype(str)
    ql, al = q.str.len().values, a.str.len().values
    low = a.str.lower()
    rows = np.column_stack([
        np.log1p(al),                                  # 回答长度
        np.log1p(ql),                                  # 问题长度
        np.log1p(al / np.maximum(ql, 1)),              # 长度比
        [coverage(x, y) for x, y in zip(q, a)],        # 问题实词覆盖率
        [sum(m in s for m in REFUSAL) for s in low],   # 拒答标记计数
        [sum(m in s for m in EVASION) for s in low],   # 回避/转折标记计数
        a.str.count(r"[.!?]").values,                  # 句子数（标点近似）
        a.str.count(r",").values,                      # 逗号数
        (al < 30).astype(float),                       # 极短回答标记
        (al > 4000).astype(float),                     # 超长回答标记
    ]).astype(np.float64)
    return rows


S_tr, S_te = stats_frame(tr), stats_frame(te)
print(f"统计特征：train {S_tr.shape} / test {S_te.shape}（10 维）")
print("  列 = [log回答长, log问题长, log长度比, 问题实词覆盖率, 拒答标记数, "
      "回避标记数, 句数, 逗号数, 极短标记, 超长标记]")
print(f"  覆盖率均值：{S_tr[:, 3].mean():.3f}  |  极短回答占比：{S_tr[:, 8].mean():.3%}"
      f"  |  超长回答占比：{S_tr[:, 9].mean():.3%}\n")

X_tr = np.hstack([E_tr, S_tr])
X_te = np.hstack([E_te, S_te])

# --------------------------------------------------------------------------- #
# 2. 基线 B 复现（用于严格对照）
#    ⚠️ 只计算并打印，**不写出 metrics 文件** —— 否则会在 predictions/ 里
#       留下一个与 st_lr 完全重复的行，污染表 3 的模型排名。
# --------------------------------------------------------------------------- #
print("=" * 84)
print("对照组 1：基线 B（纯句向量，C=1.0）")
print("=" * 84)
base = LogisticRegression(C=1.0, max_iter=config.LR_MAX_ITER,
                          class_weight="balanced", random_state=config.SEED)
base.fit(E_tr, tr["y"])
pb = base.predict_proba(E_te)
pred_b = pb.argmax(axis=1)
mb = {
    "macro_f1": round(float(f1_score(te["y"], pred_b, average="macro",
                                     zero_division=0)), 4),
}
print(f"  Macro-F1 = {mb['macro_f1']}   （step4 记录为 0.4325，用于确认对照一致性）\n")

# --------------------------------------------------------------------------- #
# 3. 改进版：CV 调 C
# --------------------------------------------------------------------------- #
print("=" * 84)
print("改进版：句向量 + 10 维统计特征，C 由 5 折 CV 选出")
print("=" * 84)
groups = stable_group_ids(tr["text_b"].fillna(""))
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
gs = GridSearchCV(
    LogisticRegression(max_iter=config.LR_MAX_ITER, class_weight="balanced",
                       random_state=config.SEED),
    {"C": [0.03, 0.1, 0.3, 1.0, 3.0]},
    scoring="f1_macro", cv=skf, n_jobs=-1)
gs.fit(X_tr, tr["y"], groups=groups)
print(f"  最优 C = {gs.best_params_['C']}   CV Macro-F1 = {gs.best_score_:.4f}")
for c, s in zip(gs.cv_results_["param_C"], gs.cv_results_["mean_test_score"]):
    print(f"    C={str(c):<6s} CV Macro-F1={s:.4f}")

best = gs.best_estimator_
prob = best.predict_proba(X_te)
pred = prob.argmax(axis=1)
save_predictions(te, prob, pred, lm, config.PRED_DIR / "improved_st.csv")
m, cm = evaluate(te["y"].tolist(), pred.tolist(), lm,
                 str(config.PRED_DIR / "improved_st"),
                 extra={"model": "improved_st",
                        "features": int(X_tr.shape[1]),
                        "best_C": gs.best_params_["C"],
                        "cv": "StratifiedGroupKFold(answer_sha256, n_splits=5)"})

print()
print("=" * 84)
print("[预训练模型+改进] 句向量 + 统计特征工程 + C 调优")
print(f"  Accuracy  = {m['accuracy']}")
print(f"  Macro-F1  = {m['macro_f1']}")
print("=" * 84)
print(pd.DataFrame(m["per_class"]).to_string(index=False))

# --------------------------------------------------------------------------- #
# 4. 三方对照 + 特征增益分析
# --------------------------------------------------------------------------- #
cmp = pd.DataFrame([
    {"模型": "基线 B  纯句向量 (1536 维, C=1.0)", "Macro-F1": mb["macro_f1"]},
    {"模型": f"改进 B+ 句向量+统计特征 ({X_tr.shape[1]} 维, C={gs.best_params_['C']})",
     "Macro-F1": m["macro_f1"]},
    {"模型": "基线 A  TF-IDF (参考)", "Macro-F1": 0.4486},
])
cmp["相对基线B"] = (cmp["Macro-F1"] - mb["macro_f1"]).round(4)
cmp.to_csv(config.PRED_DIR / "improved_compare.csv", index=False, encoding="utf-8-sig")
print()
print(cmp.to_string(index=False))

print("\n特征增益（去掉统计特征后单独训练，看 Macro-F1 掉多少）：")
X_ab = np.hstack([E_tr[:, :768], S_tr])      # 只留 a/b 拼接 + 统计特征
X_ab_te = np.hstack([E_te[:, :768], S_te])
c2 = LogisticRegression(C=gs.best_params_["C"], max_iter=config.LR_MAX_ITER,
                        class_weight="balanced", random_state=config.SEED)
c2.fit(X_ab, tr["y"])
mf1_ab = f1_score(te["y"], c2.predict(X_ab_te), average="macro", zero_division=0)
print(f"  句向量(a,b) 拼接 + 统计特征：{mf1_ab:.4f}")
print(f"  完整改进版（a,b,|a-b|,a*b + 统计特征）：{m['macro_f1']:.4f}")
print(f"  → |a-b| 与 a*b 交互特征贡献 ≈ {m['macro_f1'] - mf1_ab:+.4f}")
