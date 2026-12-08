# -*- coding: utf-8 -*-
"""Step 10：数据效率扩展实验（期末大作业新增工作）。

在 QNLI 迁移数据上比较 10% / 30% / 100% 标注数据量的效果，
回答"少量标注能否撑起跨场景迁移"这一研究问题。

设计原则：
- 不改 step7，不动 run_all.bat；本脚本独立运行。
- 产物写入 outputs/predictions/data_efficiency/，不覆盖任何原有结果。
- 100% 适配配置与 step7 的 qnli_adapted 对齐，作为校验锚点。
"""
import config          # 必须最先导入：HuggingFace 镜像/代理环境变量在这里设置
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import LabelMap, build_frame, evaluate, save_predictions, set_seed

set_seed(config.SEED)

OUT = config.PRED_DIR / "data_efficiency"
OUT.mkdir(parents=True, exist_ok=True)

RATIOS = (0.1, 0.3, 1.0)
CONFIGS = [
    {"name": "baseline", "ngram": (1, 1), "cw": None},          # 朴素配置
    {"name": "adapted",  "ngram": (1, 2), "cw": "balanced"},    # 沿用原任务超参的适配配置
]

# --------------------------------------------------------------------------- #
# 数据加载：与 step7 完全相同的口径
# --------------------------------------------------------------------------- #
raw = load_dataset(config.TRANSFER_DATASET, data_dir=config.TRANSFER_DATA_DIR)
dtr = build_frame(raw["train"], **config.TRANSFER_FIELDS)
dte = build_frame(raw[config.TRANSFER_TEST_SPLIT], **config.TRANSFER_FIELDS)
dtr["y"] = dtr["label"].astype(int)
dte["y"] = dte["label"].astype(int)
TL = LabelMap(config.TRANSFER_LABELS)

print(f"QNLI 训练集 {len(dtr)} 条 / 测试集 {len(dte)} 条（validation）")
print(f"随机种子 {config.SEED}，分层抽样保持 entailment / not_entailment 比例不变\n")

# --------------------------------------------------------------------------- #
# 逐比例 × 逐配置训练与评估
# --------------------------------------------------------------------------- #
rows = []
for cfg in CONFIGS:
    for p in RATIOS:
        tag = f"de_{cfg['name']}_{int(p * 100)}"
        # 同一随机种子下抽样，两档配置用的是完全相同的样本子集
        sub = (dtr.groupby("y", group_keys=False)
                  .sample(frac=p, random_state=config.SEED)
                  .reset_index(drop=True)) if p < 1.0 else dtr.reset_index(drop=True)

        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=cfg["ngram"], min_df=2,
                                      sublinear_tf=True)),
            ("lr", LogisticRegression(C=1.0, max_iter=config.LR_MAX_ITER,
                                      class_weight=cfg["cw"],
                                      random_state=config.SEED)),
        ])
        pipe.fit(sub["pair"], sub["y"])
        prob = pipe.predict_proba(dte["pair"])
        pred = prob.argmax(axis=1)

        save_predictions(dte, prob, pred, TL, OUT / f"{tag}.csv")
        m, _ = evaluate(dte["y"].tolist(), pred.tolist(), TL, str(OUT / tag),
                        extra={"model": tag, "train_ratio": p, "n_train": len(sub)})

        pc = {r["类别"]: r["F1"] for r in m["per_class"]}
        rows.append({
            "配置": cfg["name"],
            "标注比例": f"{int(p * 100)}%",
            "训练样本数": len(sub),
            "Accuracy": m["accuracy"],
            "Macro-F1": m["macro_f1"],
            "entailment_F1": pc["entailment"],
            "not_entailment_F1": pc["not_entailment"],
        })
        print(f"[{tag:<20s}] n={len(sub):>6d}  "
              f"Acc={m['accuracy']:.4f}  Macro-F1={m['macro_f1']:.4f}")

t = pd.DataFrame(rows)
t.to_csv(OUT / "table_data_efficiency.csv", index=False, encoding="utf-8-sig")

print("\n" + "=" * 76)
print("表：数据效率对比（10% / 30% / 100% 标注数据）")
print(t.to_string(index=False))
print("=" * 76)

# --------------------------------------------------------------------------- #
# 学习曲线图（英文标签，避免中文字体缺失）
# --------------------------------------------------------------------------- #
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = [10, 30, 100]
    for cfg in CONFIGS:
        sub_t = t[t["配置"] == cfg["name"]]
        for ax, metric in zip(axes, ["Accuracy", "Macro-F1"]):
            ax.plot(x, sub_t[metric].tolist(), marker="o", label=cfg["name"])
    for ax, title in zip(axes, ["Accuracy", "Macro-F1"]):
        ax.set_xlabel("Labeled training data (%)")
        ax.set_ylabel(title)
        ax.set_title(f"Data efficiency - {title}")
        ax.set_xticks(x)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig_path = OUT / "data_efficiency_curve.png"
    fig.savefig(fig_path, dpi=160)
    print(f"\n学习曲线已保存：{fig_path}")
except Exception as e:
    print(f"\n（绘图跳过，不影响结果表）{type(e).__name__}: {e}")

print(f"\n全部产物目录：{OUT}")
