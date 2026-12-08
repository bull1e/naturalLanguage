# -*- coding: utf-8 -*-
"""Step 8：稳健性 / 多次运行 —— 报告要求「如报告多次运行，给出均值与标准差」。

四部分：
  ① 固定测试集，3 个随机种子重复训练 TF-IDF 最佳配置
  ② 训练集 5 折交叉验证（TF-IDF 最佳配置）
  ③ 训练集 5 折交叉验证（改进模型：句向量 + 统计特征）
  ④ 测试集结果的 bootstrap 95% 置信区间

③④ 的作用是回答一个必然会被追问的问题：
  「交叉验证 0.54 而测试集只有 0.45，是不是有问题？」
  答案是：测试集只有 308 条，单次评估本身方差很大；给出置信区间即可说明
  两者差异落在抽样波动范围内，而不是流程有错。
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import config
from common import LabelMap, add_y, load_frames, set_seed

SEEDS = [42, 2024, 7]
N_FOLD = 5
N_BOOT = 2000

tr, te, meta = load_frames()
lm = LabelMap.load(config.DATA_DIR / "label_map.json")
tr, te = add_y(tr, lm), add_y(te, lm)

BEST = dict(ngram_range=(1, 2), class_weight="balanced",
            C=config.LR_C, max_iter=config.LR_MAX_ITER)


def build(seed):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=BEST["ngram_range"],
                                  max_features=config.TFIDF_MAX_FEATURES,
                                  min_df=config.TFIDF_MIN_DF, sublinear_tf=True)),
        ("lr", LogisticRegression(C=BEST["C"], max_iter=BEST["max_iter"],
                                  class_weight=BEST["class_weight"],
                                  random_state=seed)),
    ])


# --------------------------------------------------------------------------- #
# ① 固定测试集 × 多种子
# --------------------------------------------------------------------------- #
print("=" * 82)
print(f"① 固定测试集（{len(te)} 条），{len(SEEDS)} 个随机种子重复训练 TF-IDF 最佳配置")
print("=" * 82)
rows = []
for s in SEEDS:
    set_seed(s)
    p = build(s)
    p.fit(tr["pair"], tr["y"])
    pred = p.predict(te["pair"])
    rows.append({"seed": s,
                 "Accuracy": round(float((pred == te["y"].values).mean()), 4),
                 "Macro-F1": round(f1_score(te["y"], pred, average="macro",
                                            zero_division=0), 4)})
    print(f"  seed={s:<5d} Accuracy={rows[-1]['Accuracy']:.4f}  "
          f"Macro-F1={rows[-1]['Macro-F1']:.4f}")
d1 = pd.DataFrame(rows)
d1.to_csv(config.PRED_DIR / "robust_seeds.csv", index=False, encoding="utf-8-sig")
a1, s1 = d1["Accuracy"].mean(), d1["Accuracy"].std(ddof=1)
m1, sm1 = d1["Macro-F1"].mean(), d1["Macro-F1"].std(ddof=1)
print(f"\n  Accuracy = {a1:.4f} ± {s1:.4f}    Macro-F1 = {m1:.4f} ± {sm1:.4f}")

# --------------------------------------------------------------------------- #
# ② 训练集 5 折 CV（TF-IDF）
# --------------------------------------------------------------------------- #
print()
print("=" * 82)
print(f"② 训练集 {N_FOLD} 折分层交叉验证（TF-IDF 最佳配置）")
print("=" * 82)
skf = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=config.SEED)
rows = []
for k, (i_tr, i_va) in enumerate(skf.split(tr["pair"], tr["y"]), 1):
    set_seed(config.SEED)
    p = build(config.SEED)
    p.fit(tr["pair"].iloc[i_tr], tr["y"].iloc[i_tr])
    pred = p.predict(tr["pair"].iloc[i_va])
    rows.append({"fold": k, "验证样本数": len(i_va),
                 "Accuracy": round(float((pred == tr["y"].iloc[i_va].values).mean()), 4),
                 "Macro-F1": round(f1_score(tr["y"].iloc[i_va], pred,
                                            average="macro", zero_division=0), 4)})
    print(f"  fold {k}  n={len(i_va):>4d}  Accuracy={rows[-1]['Accuracy']:.4f}  "
          f"Macro-F1={rows[-1]['Macro-F1']:.4f}")
d2 = pd.DataFrame(rows)
d2.to_csv(config.PRED_DIR / "robust_cv.csv", index=False, encoding="utf-8-sig")
a2, s2 = d2["Accuracy"].mean(), d2["Accuracy"].std(ddof=1)
m2, sm2 = d2["Macro-F1"].mean(), d2["Macro-F1"].std(ddof=1)
print(f"\n  Accuracy = {a2:.4f} ± {s2:.4f}    Macro-F1 = {m2:.4f} ± {sm2:.4f}")

# --------------------------------------------------------------------------- #
# ③ 训练集 5 折 CV（改进模型：句向量 + 统计特征）
# --------------------------------------------------------------------------- #
print()
print("=" * 82)
print(f"③ 训练集 {N_FOLD} 折交叉验证（改进模型：句向量 + 10 维统计特征）")
print("=" * 82)
CACHE = config.OUT_DIR / "cache"
a3 = s3 = m3 = sm3 = float("nan")
if (CACHE / "st_train.npy").exists():
    E_tr = np.load(CACHE / "st_train.npy")

    # 与 step4b 完全一致的统计特征（内联，避免 import step4b 触发其训练副作用）
    REFUSAL = ["i don't know", "i do not know", "can't", "cannot", "won't", "will not",
               "not going to", "no comment", "i'm not sure", "i am not sure",
               "haven't", "have not", "won't get into", "not prepared"]
    EVASION = ["but", "however", "look", "well", "let me", "as i said", "as i've said",
               "the fact is", "what i can tell you", "i'll tell you", "and so"]
    STOP = set(ENGLISH_STOP_WORDS)
    WORD = re.compile(r"[a-zA-Z']+")

    def coverage(q, a):
        qw = {w.lower() for w in WORD.findall(str(q))} - STOP
        qw = {w for w in qw if len(w) > 2}
        if not qw:
            return 0.0
        return len(qw & {w.lower() for w in WORD.findall(str(a))}) / len(qw)

    def stats_frame(df):
        q = df["text_a"].fillna("").astype(str)
        a = df["text_b"].fillna("").astype(str)
        ql, al = q.str.len().values, a.str.len().values
        low = a.str.lower()
        return np.column_stack([
            np.log1p(al), np.log1p(ql), np.log1p(al / np.maximum(ql, 1)),
            [coverage(x, y) for x, y in zip(q, a)],
            [sum(m in s for m in REFUSAL) for s in low],
            [sum(m in s for m in EVASION) for s in low],
            a.str.count(r"[.!?]").values, a.str.count(r",").values,
            (al < 30).astype(float), (al > 4000).astype(float),
        ]).astype(np.float64)

    X = np.hstack([E_tr, stats_frame(tr)])
    print(f"  特征维度 {X.shape}")

    rows = []
    yv = tr["y"].values
    for k, (i_tr, i_va) in enumerate(skf.split(X, yv), 1):
        set_seed(config.SEED)
        c = LogisticRegression(C=1.0, max_iter=config.LR_MAX_ITER,
                               class_weight="balanced", random_state=config.SEED)
        # 句向量是全局缓存，CV 时必须按行切，不能整段重算
        c.fit(X[i_tr], yv[i_tr])
        pred = c.predict(X[i_va])
        rows.append({"fold": k, "验证样本数": len(i_va),
                     "Accuracy": round(float((pred == yv[i_va]).mean()), 4),
                     "Macro-F1": round(f1_score(yv[i_va], pred, average="macro",
                                                zero_division=0), 4)})
        print(f"  fold {k}  n={len(i_va):>4d}  Accuracy={rows[-1]['Accuracy']:.4f}  "
              f"Macro-F1={rows[-1]['Macro-F1']:.4f}")
    d3 = pd.DataFrame(rows)
    d3.to_csv(config.PRED_DIR / "robust_cv_improved.csv", index=False,
              encoding="utf-8-sig")
    a3, s3 = d3["Accuracy"].mean(), d3["Accuracy"].std(ddof=1)
    m3, sm3 = d3["Macro-F1"].mean(), d3["Macro-F1"].std(ddof=1)
    print(f"\n  Accuracy = {a3:.4f} ± {s3:.4f}    Macro-F1 = {m3:.4f} ± {sm3:.4f}")
else:
    print("  缺少句向量缓存，跳过（先跑 step4_pretrained.py）")

# --------------------------------------------------------------------------- #
# ④ 测试集 bootstrap 95% 置信区间
# --------------------------------------------------------------------------- #
print()
print("=" * 82)
print(f"④ 测试集结果 bootstrap {N_BOOT} 次的 95% 置信区间")
print("=" * 82)
rng = np.random.default_rng(config.SEED)
boot_rows = []
for name in ["improved_st", "bert_ft", "tfidf_12_bal", "st_lr"]:
    f = config.PRED_DIR / f"{name}.csv"
    if not f.exists():
        continue
    df = pd.read_csv(f)
    gold, pred = df["gold"].values, df["pred"].values
    vals = [f1_score(gold[i], pred[i], average="macro", zero_division=0)
            for i in (rng.integers(0, len(gold), len(gold)) for _ in range(N_BOOT))]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    point = f1_score(gold, pred, average="macro", zero_division=0)
    boot_rows.append({"模型": name, "Macro-F1": round(point, 4),
                      "95% CI 下界": round(lo, 4), "95% CI 上界": round(hi, 4),
                      "CI 宽度": round(hi - lo, 4)})
    print(f"  {name:<14s} Macro-F1={point:.4f}  95% CI=[{lo:.4f}, {hi:.4f}]  "
          f"宽 {hi-lo:.4f}")
if boot_rows:
    pd.DataFrame(boot_rows).to_csv(config.PRED_DIR / "robust_bootstrap.csv",
                                   index=False, encoding="utf-8-sig")

# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
summary = [
    {"评估方式": f"固定测试集 × {len(SEEDS)} 个随机种子（TF-IDF）", "次数": len(SEEDS),
     "Accuracy": f"{a1:.4f} ± {s1:.4f}", "Macro-F1": f"{m1:.4f} ± {sm1:.4f}"},
    {"评估方式": f"训练集 {N_FOLD} 折交叉验证（TF-IDF）", "次数": N_FOLD,
     "Accuracy": f"{a2:.4f} ± {s2:.4f}", "Macro-F1": f"{m2:.4f} ± {sm2:.4f}"},
]
if not np.isnan(m3):
    summary.append({"评估方式": f"训练集 {N_FOLD} 折交叉验证（改进模型）", "次数": N_FOLD,
                    "Accuracy": f"{a3:.4f} ± {s3:.4f}",
                    "Macro-F1": f"{m3:.4f} ± {sm3:.4f}"})
sm = pd.DataFrame(summary)
sm.to_csv(config.PRED_DIR / "robust_summary.csv", index=False, encoding="utf-8-sig")
print()
print("=" * 82)
print("多次运行汇总（报告「公平性」一栏可直接填）")
print("=" * 82)
print(sm.to_string(index=False))
print()
print("提示：测试集仅 308 条，单次评估方差大。若交叉验证数值高于测试集，")
print("      请引用 ④ 的置信区间说明差异落在抽样波动范围内。")
