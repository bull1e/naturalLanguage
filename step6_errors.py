# -*- coding: utf-8 -*-
"""Step 6：可解释的错误分析。

对应报告：表 5（5 条典型误判样本）+「总体结果分析」里的归因论述
"""
import json

import pandas as pd

import config
from common import LabelMap

lm = LabelMap.load(config.DATA_DIR / "label_map.json")

# 挑要分析的模型：用 step5 产出的「原任务模型排名」里排第一的。
# 注意不能用 table3_overall.csv —— 那里混了迁移任务（QNLI）的成绩，
# 会被选成「最佳」，但它的标签体系完全不同，错例分析没有意义。
BEST = "st_lr"
for _src in ("table3_source_only.csv", "table3_overall.csv"):
    _f = config.PRED_DIR / _src
    if _f.exists():
        _t = pd.read_csv(_f)
        BEST = str(_t.iloc[0]["模型"])
        break

pred_file = config.PRED_DIR / f"{BEST}.csv"
metric_file = config.PRED_DIR / f"{BEST}.metrics.json"

if not (pred_file.exists() and metric_file.exists()):
    EXCLUDE_SUFFIX = (".per_class",)
    EXCLUDE_STEM = {"tfidf_summary", "table3_overall", "table4_best_per_class",
                    "table5_errors", "table7_transfer", "all_errors"}
    cands = [c for c in sorted(config.PRED_DIR.glob("*.csv"))
             if not c.stem.endswith(EXCLUDE_SUFFIX) and c.stem not in EXCLUDE_STEM]
    cands = [c for c in cands if c.with_suffix(".metrics.json").exists()]
    if not cands:
        raise SystemExit("找不到带指标文件的预测结果，请先跑 step3 / step4 / step7。")
    pred_file = cands[0]
    metric_file = pred_file.with_suffix(".metrics.json")
    BEST = pred_file.stem

print(f"分析模型：{BEST}")

df = pd.read_csv(pred_file)
m = json.loads(metric_file.read_text(encoding="utf-8"))
names = m["labels"]

# --------------------------------------------------------------------------- #
# 1. 先看整体错误规模
# --------------------------------------------------------------------------- #
df["conf"] = df[[f"prob_{i}" for i in range(len(names))]].max(axis=1)
err = df[df["gold"] != df["pred"]].copy()
print(f"共 {len(err)} 条错例，占 {len(err) / len(df) * 100:.1f}%\n")

print("各「真实标签 -> 预测标签」组合的错误数量（前 8）：")
pair = (err.groupby(["gold_label", "pred_label"]).size()
        .sort_values(ascending=False).head(8))
for (g, p), n in pair.items():
    print(f"  {str(g):<22s} -> {str(p):<22s} {n:>4d}")


# --------------------------------------------------------------------------- #
# 2. 按报告给的类型清单做启发式归因
#    ⚠️ 这是初筛，交报告前必须人工复核每一条 —— 归因错了比不归因更扣分
# --------------------------------------------------------------------------- #
def err_type(q, a, gold, pred, conf):
    alen, qlen = len(str(a)), len(str(q))
    if conf < 0.45:
        return "标签边界模糊（模型置信度低）"
    if alen > 600 and alen > qlen * 15:
        return "长而空泛（回答长但没正面回答）"
    if "Ambivalent" in str(gold) or "Ambivalent" in str(pred):
        return "标签边界模糊（部分回答）"
    if "Clear Non-Reply" in str(gold) and "Clear Reply" in str(pred):
        return "主题转移（被长回答带偏）"
    if "Clear Reply" in str(gold) and "Clear Non-Reply" in str(pred):
        return "隐式回答（未识别出正面回答）"
    return "部分回答"


# 挑 5 条：3 条模型最没把握的 + 2 条回答最长的
err["ans_len"] = err["text_b"].fillna("").str.len()
picks = pd.concat([
    err.nsmallest(3, "conf"),
    err.nlargest(2, "ans_len"),
]).drop_duplicates().head(5)

for i, (_, r) in enumerate(picks.iterrows(), 1):
    print(f"\n--- 错例 {i} | 真实={r['gold_label']} → 预测={r['pred_label']}"
          f" | 置信度={r['conf']:.3f} | 回答长度={r['ans_len']}")
    print("  问:", str(r["text_a"])[:130])
    print("  答:", str(r["text_b"])[:320])

t5 = pd.DataFrame({
    "序号": range(1, len(picks) + 1),
    "问题摘要": [str(x)[:60] + "…" for x in picks["text_a"]],
    "回答摘要": [str(x)[:60] + "…" for x in picks["text_b"]],
    "真实标签": picks["gold_label"].values,
    "预测标签": picks["pred_label"].values,
    "误差类型/原因": [err_type(q, a, g, p, c) for q, a, g, p, c in zip(
        picks["text_a"], picks["text_b"], picks["gold_label"],
        picks["pred_label"], picks["conf"])],
})
t5.to_csv(config.PRED_DIR / "table5_errors.csv", index=False, encoding="utf-8-sig")
print("\n" + "=" * 90)
print("表 5  典型误判样本（⚠️ 交报告前请逐条人工复核「误差类型/原因」这一列）")
print(t5.to_string(index=False))
print("=" * 90)

# 全部错例也导出一份，方便你自己翻
err.sort_values("conf").to_csv(config.PRED_DIR / "all_errors.csv",
                               index=False, encoding="utf-8-sig")
print(f"\n全部错例已导出：outputs/predictions/all_errors.csv（{len(err)} 条）")
