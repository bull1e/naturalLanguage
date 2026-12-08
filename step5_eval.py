# -*- coding: utf-8 -*-
"""Step 5：汇总评估 + 混淆矩阵。

对应报告：表 3（模型总体性能）、表 4（最佳模型类别级结果）、图 3（混淆矩阵）
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common import LabelMap

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

lm = LabelMap.load(config.DATA_DIR / "label_map.json")

# --------------------------------------------------------------------------- #
# 1. 扫描 outputs/predictions 下所有 *.metrics.json，汇总成表 3
# --------------------------------------------------------------------------- #
rows = []
for f in sorted(glob.glob(str(config.PRED_DIR / "*.metrics.json"))):
    p = Path(f)
    m = json.loads(p.read_text(encoding="utf-8"))
    # ⚠️ 模型身份必须取**文件名**，不能用 json 里的 "model" 字段。
    #    否则两个文件的 model 字段相同时，下面的 drop_duplicates 会把其中一行
    #    静默丢掉（曾因此漏掉一个消融模型）。
    rows.append({
        "模型": p.name.replace(".metrics.json", ""),
        "Accuracy": m["accuracy"],
        "Macro-P": m["macro_precision"],
        "Macro-R": m["macro_recall"],
        "Macro-F1": m["macro_f1"],
    })

if not rows:
    raise SystemExit("没有找到任何 *.metrics.json，请先跑 step3 / step4。")

t3 = pd.DataFrame(rows).drop_duplicates(subset="模型").sort_values(
    "Macro-F1", ascending=False)
t3.to_csv(config.PRED_DIR / "table3_overall.csv", index=False, encoding="utf-8-sig")

print("=" * 82)
print("表 3  模型总体性能（按 Macro-F1 降序；填报告时把名字换成中文描述）")
print(t3.to_string(index=False))
print("=" * 82)

# --------------------------------------------------------------------------- #
# ⚠️ 表 4 与图 3 必须用「原任务」的最佳模型。
#    迁移模型（QNLI）的标签体系完全不同（2 类、标签名是 entailment），
#    如果混进来选，会选出迁移模型，表 4 的三行类别就对不上了。
# --------------------------------------------------------------------------- #
def is_original_task(model_name: str) -> bool:
    f = config.PRED_DIR / f"{model_name}.metrics.json"
    if not f.exists():
        return not model_name.startswith("transfer_")
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("labels") == lm.labels
    except Exception:
        return not model_name.startswith("transfer_")


t3_src = t3[t3["模型"].apply(is_original_task)].reset_index(drop=True)
if t3_src.empty:
    raise SystemExit("没有原任务的模型成绩，请先跑 step3 / step4。")

print("\n原任务模型排名（表 4 与图 3 从这里面选最佳）：")
print(t3_src.to_string(index=False))
t3_src.to_csv(config.PRED_DIR / "table3_source_only.csv", index=False,
              encoding="utf-8-sig")

missing = [r for r in ["majority", "st_lr"] if r not in set(t3["模型"])]
if missing:
    print(f"\n提示：还缺这些模型的成绩 —— {missing}")
    print("  st_lr 需要先装 sentence-transformers 并跑 step4_pretrained.py")

# --------------------------------------------------------------------------- #
# 2. 最佳原任务模型：表 4 + 图 3 混淆矩阵
# --------------------------------------------------------------------------- #
best = t3_src.iloc[0]["模型"]
cand = config.PRED_DIR / f"{best}.metrics.json"
if cand.exists():
    mj = cand
else:   # 兜底：模型名和文件名不一致时按 Macro-F1 排序取第一个
    mj = sorted(config.PRED_DIR.glob("*.metrics.json"))[0]
    best = mj.name.replace(".metrics.json", "")
m = json.loads(mj.read_text(encoding="utf-8"))
names = m["labels"]

print(f"\n最佳模型 = {best}（Macro-F1 = {m['macro_f1']}）")
print("\n表 4  最佳模型的类别级结果：")
t4 = pd.DataFrame(m["per_class"])
print(t4.to_string(index=False))
t4.to_csv(config.PRED_DIR / "table4_best_per_class.csv", index=False, encoding="utf-8-sig")

cm = np.array(m["confusion_matrix"])
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(names)), names, rotation=25, ha="right", fontsize=9)
ax.set_yticks(range(len(names)), names, fontsize=9)
ax.set_xlabel("预测标签")
ax.set_ylabel("真实标签")
ax.set_title(f"混淆矩阵 —— {best}")
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=10,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.colorbar(im)
fig.tight_layout()
fig.savefig(config.FIG_DIR / "fig3_confusion.png", dpi=200)
plt.close(fig)
print("\n[图 3] 已保存 outputs/figures/fig3_confusion.png")

# --------------------------------------------------------------------------- #
# 3. 帮报告「总体结果分析」先算几个数
# --------------------------------------------------------------------------- #
print("\n" + "=" * 82)
print("混淆矩阵速读（写报告用）")
for i, lab in enumerate(names):
    row = cm[i]
    recall = row[i] / row.sum() if row.sum() else 0
    other = row.copy()
    other[i] = 0
    if other.sum() > 0:
        j = int(other.argmax())
        print(f"  {lab:<22s} 召回 {recall:5.1%}  最常误判成 → {names[j]}"
              f"（{other[j]} 条）")
    else:
        print(f"  {lab:<22s} 召回 {recall:5.1%}  无漏判")
print("  召回最低的那个类 = 报告里「哪个类别最难」的答案")
