# -*- coding: utf-8 -*-
"""Step 3：基线 A —— TF-IDF + 逻辑回归。

对应报告：表 2（训练配置）、表 3（模型总体性能）的第一批行
报告要求：比较 unigram 与 unigram+bigram；记录是否使用 class_weight。
所以这里不是跑一个模型，而是跑 2 x 2 = 4 个配置，外加一个多数类基线。
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from common import (LabelMap, add_y, evaluate, load_frames, save_predictions, set_seed)

set_seed(config.SEED)

tr, te, meta = load_frames()
lm = LabelMap.load(config.DATA_DIR / "label_map.json")
tr, te = add_y(tr, lm), add_y(te, lm)
print("标签映射:", lm.s2i)
print(f"train {len(tr)} 条 / test {len(te)} 条\n")

TR_LABELS = lm.labels   # 报告表 4 的类别顺序以它为准

# --------------------------------------------------------------------------- #
# 1. 多数类基线：不管输入是什么，永远猜训练集里最多的那一类
#    它的作用只有一个 —— 给所有真模型一个下限参照
# --------------------------------------------------------------------------- #
majority = int(tr["y"].value_counts().idxmax())
pred_major = np.array([majority] * len(te))
# 报告要求「输出每个样本的 gold、prediction、各类别概率」，多数类基线也要存一份。
# 它的概率是退化的：预测类给 1.0，其余给 0.0。
prob_major = np.zeros((len(te), len(lm)))
prob_major[np.arange(len(te)), pred_major] = 1.0
save_predictions(te, prob_major, pred_major, lm, config.PRED_DIR / "majority.csv")
maj, _ = evaluate(te["y"].tolist(), pred_major.tolist(), lm,
                  str(config.PRED_DIR / "majority"),
                  extra={"model": "majority", "note": f"永远猜 {lm.decode(majority)}"})
print(f"[多数类基线] 永远猜 {lm.decode(majority)}  ->  "
      f"Accuracy={maj['accuracy']}  Macro-F1={maj['macro_f1']}")
print("  ↑ Accuracy 可能不低，但 Macro-F1 会很差 —— 这就是为什么主指标要选 Macro-F1\n")

# --------------------------------------------------------------------------- #
# 2. 四个 TF-IDF 配置
# --------------------------------------------------------------------------- #
summary = []
for cfg in config.TFIDF_GRID:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=cfg["ngram"],
            max_features=config.TFIDF_MAX_FEATURES,
            min_df=config.TFIDF_MIN_DF,
            sublinear_tf=True)),
        ("lr", LogisticRegression(
            C=config.LR_C,
            max_iter=config.LR_MAX_ITER,
            class_weight=cfg["cw"],
            random_state=config.SEED)),
    ])
    pipe.fit(tr["pair"], tr["y"])

    prob = pipe.predict_proba(te["pair"])
    pred = prob.argmax(axis=1)

    out = save_predictions(te, prob, pred, lm, config.PRED_DIR / f"{cfg['name']}.csv")
    n_feat = len(pipe.named_steps["tfidf"].vocabulary_)
    m, cm = evaluate(te["y"].tolist(), pred.tolist(), lm,
                     str(config.PRED_DIR / cfg["name"]),
                     extra={"model": cfg["name"],
                            "ngram_range": list(cfg["ngram"]),
                            "class_weight": cfg["cw"],
                            "n_features": n_feat})
    print(f"[{cfg['name']:<14s}] ngram={cfg['ngram']} cw={str(cfg['cw']):<9s} "
          f"特征数={n_feat:<7d} Acc={m['accuracy']:.4f}  Macro-F1={m['macro_f1']:.4f}")
    summary.append({
        "模型": cfg["name"],
        "ngram": str(cfg["ngram"]),
        "class_weight": str(cfg["cw"]),
        "词表大小": n_feat,
        "Accuracy": m["accuracy"],
        "Macro-P": m["macro_precision"],
        "Macro-R": m["macro_recall"],
        "Macro-F1": m["macro_f1"],
    })

# --------------------------------------------------------------------------- #
# 3. 汇总
# --------------------------------------------------------------------------- #
t = pd.DataFrame(summary).sort_values("Macro-F1", ascending=False)
t.to_csv(config.PRED_DIR / "tfidf_summary.csv", index=False, encoding="utf-8-sig")
print("\n" + "=" * 78)
print("基线 A 汇总（按 Macro-F1 降序，填进报告表 3）")
print(t.to_string(index=False))

print("\n观察要点（写进报告「总体结果分析」）：")
print("  1. unigram+bigram 是否比 unigram 好？好多少？")
print("  2. class_weight='balanced' 通常把 Macro-F1 抬高、把 Accuracy 略压低 —— 这是它的设计目的，不是 bug")
print("  3. 和多数类基线比，Macro-F1 提升了多少？")
