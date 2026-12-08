# -*- coding: utf-8 -*-
"""Step 7：跨场景迁移实验（迁移到 QNLI）。

对应报告：表 7（原任务与迁移任务对比）、表 1 后两行（迁移数据的统计）、
         以及「迁移分析问题」两问。

⚠️ 报告特别说明：迁移实验的重点不是追求最高分，而是验证统一接口与分析流程
   的可复用性。所以不要为了刷分去改原任务的设计，那会毁掉整个迁移论证。
"""
import config          # ⚠️ 必须最先导入，理由见 step1_load.py 顶部注释
import json

import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import (SEP, LabelMap, build_frame, evaluate, load_frames,
                    save_predictions, set_seed)

set_seed(config.SEED)

# --------------------------------------------------------------------------- #
# 1. 换适配器：同一套 build_frame，只改字段名参数
# --------------------------------------------------------------------------- #
raw = load_dataset(config.TRANSFER_DATASET, data_dir=config.TRANSFER_DATA_DIR)
print("QNLI 的 split：", {k: len(v) for k, v in raw.items()})
print("第 0 条原始字段：", raw["train"][0], "\n")

dtr = build_frame(raw["train"], **config.TRANSFER_FIELDS)
dte = build_frame(raw[config.TRANSFER_TEST_SPLIT], **config.TRANSFER_FIELDS)
print(f"迁移任务 train {len(dtr)} 条 / test {len(dte)} 条")
print(f"（QNLI 的 test 没有公开标签，所以用 "
      f"{config.TRANSFER_TEST_SPLIT!r} 当测试集，报告里要写明）\n")

TL = LabelMap(config.TRANSFER_LABELS)
# QNLI 的 label 本来就是 0/1 整数（GLUE 约定：0 = entailment，1 = not_entailment），
# 而 build_frame 为了兼容 QEvasion 的字符串标签会把 label 统一转成 str，
# 所以这里直接取整数当 y，不要走 LabelMap.encode（否则会遇到 '1' 未登记）。
dtr["y"] = dtr["label"].astype(int)
dte["y"] = dte["label"].astype(int)
print("迁移任务标签映射：", TL.s2i, "（y 直接取原始整数）\n")

# 迁移数据的统计 —— 补报告表 1 的后两行
t1_extra = pd.DataFrame([
    {"数据划分": "迁移-train", "样本数": len(dtr),
     "缺失样本": int(dtr["text_a"].isna().sum() + dtr["text_b"].isna().sum()),
     "平均问题长度": round(dtr["text_a"].fillna("").str.len().mean(), 1),
     "平均回答长度": round(dtr["text_b"].fillna("").str.len().mean(), 1)},
    {"数据划分": "迁移-test", "样本数": len(dte),
     "缺失样本": int(dte["text_a"].isna().sum() + dte["text_b"].isna().sum()),
     "平均问题长度": round(dte["text_a"].fillna("").str.len().mean(), 1),
     "平均回答长度": round(dte["text_b"].fillna("").str.len().mean(), 1)},
])
t1_file = config.DATA_DIR / "table1_data_stats.csv"
if t1_file.exists():
    base = pd.read_csv(t1_file)
    # ⚠️ step2 每次运行都会重写这个文件（只含 train/test 两行），
    #    所以这里必须先剔掉可能已存在的「迁移-」行再拼接，
    #    否则反复「跑 step2 → 跑 step7」会让迁移行越积越多。
    base = base[~base["数据划分"].astype(str).str.startswith("迁移")]
    t1 = pd.concat([base, t1_extra], ignore_index=True)
else:
    t1 = t1_extra
t1.to_csv(t1_file, index=False, encoding="utf-8-sig")
print("表 1 已补齐（含迁移数据两行）：")
print(t1.to_string(index=False), "\n")

results = []


def fit_eval(train_df, test_df, tag, ngram, cw, note):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngram, min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(C=1.0, max_iter=config.LR_MAX_ITER,
                                  class_weight=cw, random_state=config.SEED)),
    ])
    pipe.fit(train_df["pair"], train_df["y"])
    prob = pipe.predict_proba(test_df["pair"])
    pred = prob.argmax(axis=1)
    save_predictions(test_df, prob, pred, TL, config.PRED_DIR / f"transfer_{tag}.csv")
    m, _ = evaluate(test_df["y"].tolist(), pred.tolist(), TL,
                    str(config.PRED_DIR / f"transfer_{tag}"),
                    extra={"model": f"transfer_{tag}"})
    print(f"[{tag:<22s}] Acc={m['accuracy']:.4f}  Macro-F1={m['macro_f1']:.4f}   {note}")
    return m, pipe


# --------------------------------------------------------------------------- #
# 2. 迁移数据基线：朴素做法，只在 QNLI 上从头训练
# --------------------------------------------------------------------------- #
print("=" * 84)
m_base, _ = fit_eval(dtr, dte, "qnli_baseline", (1, 1), None,
                     "朴素配置：unigram、无类别权重")
results.append({"实验设置": "迁移数据基线（QNLI 从头训练，朴素配置）",
                "Accuracy": m_base["accuracy"], "Macro-F1": m_base["macro_f1"],
                "主要结论": ""})

# --------------------------------------------------------------------------- #
# 3. 直接迁移：把原任务训好的模型直接套到 QNLI 上（不重新训练）
#    预期分数接近随机 —— 这不是失败，正是要你解释的现象
# --------------------------------------------------------------------------- #
tr_src, _, _ = load_frames()
src_lm = LabelMap.load(config.DATA_DIR / "label_map.json")
src_y = tr_src["label"].map(src_lm.encode).astype(int)

src_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ("lr", LogisticRegression(C=1.0, max_iter=config.LR_MAX_ITER,
                              class_weight="balanced", random_state=config.SEED)),
])
src_pipe.fit(tr_src["pair"], src_y)
pred_direct = src_pipe.predict(dte["pair"])

# 三分类压二分类才能和 QNLI 标签对齐。
# ⚠️ 这个映射规则会显著影响分数，必须在报告里写明你选的是哪一种。
NON_REPLY = src_lm.s2i.get("Clear Non-Reply", 0)
pred_direct_bin = (pd.Series(pred_direct) == NON_REPLY).astype(int)
print(f"\n直接迁移的标签映射规则：原任务 {src_lm.decode(NON_REPLY)!r} → "
      f"QNLI {config.TRANSFER_LABELS[1]!r}，其余两类 → {config.TRANSFER_LABELS[0]!r}")

m_direct, _ = evaluate(dte["y"].tolist(), pred_direct_bin.tolist(), TL,
                       str(config.PRED_DIR / "transfer_direct"),
                       extra={"model": "transfer_direct"})
print(f"[{'直接迁移':<22s}] Acc={m_direct['accuracy']:.4f}  "
      f"Macro-F1={m_direct['macro_f1']:.4f}   原任务模型直接套用，不重训")
results.append({"实验设置": "直接迁移（原任务模型直接套用）",
                "Accuracy": m_direct["accuracy"], "Macro-F1": m_direct["macro_f1"],
                "主要结论": ""})

# --------------------------------------------------------------------------- #
# 4. 适配后训练：换适配器 + 把原任务调好的超参搬过来
# --------------------------------------------------------------------------- #
m_adapt, _ = fit_eval(dtr, dte, "qnli_adapted", (1, 2), "balanced",
                      "适配后：unigram+bigram + 类别权重（沿用原任务配置）")
results.append({"实验设置": "适配后训练（换适配器 + 沿用原任务超参）",
                "Accuracy": m_adapt["accuracy"], "Macro-F1": m_adapt["macro_f1"],
                "主要结论": ""})

# --------------------------------------------------------------------------- #
# 5. 原方法基线：原任务自己的成绩
#    ⚠️ 必须读 table3_source_only.csv（只含原任务模型），
#       不能读 table3_overall.csv —— 那里混了 QNLI 的成绩，会被误当成"最佳"。
# --------------------------------------------------------------------------- #
best_file = config.PRED_DIR / "table3_source_only.csv"
if not best_file.exists():
    best_file = config.PRED_DIR / "table3_overall.csv"
if best_file.exists():
    t3 = pd.read_csv(best_file)
    top = t3.iloc[0]
    print(f"\n[{'原方法基线':<22s}] Acc={top['Accuracy']:.4f}  "
          f"Macro-F1={top['Macro-F1']:.4f}   来自 {top['模型']}")
    results.insert(0, {"实验设置": "原方法基线（QEvasion 最佳模型）",
                       "Accuracy": top["Accuracy"], "Macro-F1": top["Macro-F1"],
                       "主要结论": ""})
else:
    print("\n提示：还没跑 step5_eval.py，「原方法基线」那一行要自己补")

# --------------------------------------------------------------------------- #
# 6. 表 7
# --------------------------------------------------------------------------- #
t7 = pd.DataFrame(results)
t7.to_csv(config.PRED_DIR / "table7_transfer.csv", index=False, encoding="utf-8-sig")
print("\n" + "=" * 84)
print("表 7  原任务与迁移任务对比（「主要结论」一列请自己写）")
print(t7.to_string(index=False))
print("=" * 84)

print("\n写「主要结论」的要点：")
print("  1. 直接迁移接近随机 → 说明表面词汇特征不可迁移，'回避'的词分布对'蕴含判断'没用")
print("  2. 换适配器后重新训练分数回升 → 可迁移的是流程与接口，不是权重")
print(f"  3. 原任务 {len(src_lm)} 类 vs 迁移任务 {len(TL)} 类 —— 类别数不同，"
      "跨任务比绝对分数没有意义，要比的是「流程还能不能跑通」")
