# -*- coding: utf-8 -*-
"""Step 2：探索性数据分析（EDA）。

对应报告：表 1、图 1（标签分布）、图 2（长度分布）
以及那道「为什么以 Macro-F1 为主指标」的 150 字简答题（证据在这里产出）。
"""
import matplotlib
matplotlib.use("Agg")              # 无界面环境必须写在 pyplot 之前
import matplotlib.pyplot as plt
import pandas as pd
import json

import config
from common import load_frames

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False    # 中文字体下负号会变方块，必须关掉

tr, te, meta = load_frames()
print(f"train 形状 {tr.shape} | test 形状 {te.shape}")
print(f"使用划分：train={meta['train_split']}, test={meta['test_split']}\n")

# --------------------------------------------------------------------------- #
# 1. 缺失 / 空文本 / 重复 / 超长 检查
# --------------------------------------------------------------------------- #
print("=" * 70)
print("缺失比例（%）：")
print((tr.isna().mean() * 100).round(2).to_string())
print(f"\n空文本条数   question: {(tr['text_a'].str.len() == 0).sum()}"
      f"   answer: {(tr['text_b'].str.len() == 0).sum()}")
print(f"完全重复的 pair：{tr['pair'].duplicated().sum()}")
print(f"回答超长（>4000 字符）：{(tr['text_b'].str.len() > 4000).sum()}")
print(f"train 最长回答：{tr['text_b'].str.len().max()} 字符")
print(f"test 最长回答：{te['text_b'].str.len().max()} 字符")

# 字段类型与缺失比例单独落盘，避免报告口径只能从终端截图推断。
dtypes = pd.DataFrame({
    "字段": tr.columns,
    "train_dtype": [str(tr[c].dtype) for c in tr.columns],
    "test_dtype": [str(te[c].dtype) if c in te.columns else "不存在" for c in tr.columns],
})
dtypes.to_csv(config.DATA_DIR / "field_dtypes.csv", index=False, encoding="utf-8-sig")
missing = pd.DataFrame({
    "字段": tr.columns,
    "train_missing_count": [int(tr[c].isna().sum()) for c in tr.columns],
    "train_missing_pct": [round(float(tr[c].isna().mean() * 100), 4) for c in tr.columns],
    "test_missing_count": [int(te[c].isna().sum()) if c in te.columns else None for c in tr.columns],
    "test_missing_pct": [round(float(te[c].isna().mean() * 100), 4) if c in te.columns else None for c in tr.columns],
})
missing.to_csv(config.DATA_DIR / "field_missingness.csv", index=False, encoding="utf-8-sig")

length_stats = pd.DataFrame([
    {"split": meta["train_split"], "answer_gt_4000": int((tr["text_b"].str.len() > 4000).sum()),
     "max_answer_length": int(tr["text_b"].str.len().max())},
    {"split": meta["test_split"], "answer_gt_4000": int((te["text_b"].str.len() > 4000).sum()),
     "max_answer_length": int(te["text_b"].str.len().max())},
])
length_stats.to_csv(config.DATA_DIR / "answer_length_stats.csv", index=False, encoding="utf-8-sig")

# 重复 pair 与冲突标签：同一输入若对应多个标签，必须在报告和敏感性实验中披露。
pair_groups = tr.groupby("pair", dropna=False)
conflict_keys = pair_groups["label"].nunique()
conflict_keys = conflict_keys[conflict_keys > 1].index
conflict_rows = tr[tr["pair"].isin(conflict_keys)].copy()
conflict_rows.to_csv(config.DATA_DIR / "conflicting_pair_rows.csv", index=False,
                     encoding="utf-8-sig")
duplicate_summary = {
    "duplicate_rows_after_first": int(tr["pair"].duplicated().sum()),
    "duplicate_pair_groups": int((pair_groups.size() > 1).sum()),
    "conflicting_pair_groups": int(len(conflict_keys)),
    "conflicting_rows": int(len(conflict_rows)),
}
(config.DATA_DIR / "duplicate_conflict_summary.json").write_text(
    json.dumps(duplicate_summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("冲突标签 pair："
      f"{duplicate_summary['conflicting_pair_groups']} 组 / "
      f"{duplicate_summary['conflicting_rows']} 行")

# --------------------------------------------------------------------------- #
# 2. 表 1：数据统计记录
# --------------------------------------------------------------------------- #
def describe(df, name):
    return {
        "数据划分": name,
        "样本数": len(df),
        "缺失样本": int((df["text_a"].isna() | df["text_b"].isna()).sum()),
        "平均问题长度": round(df["text_a"].fillna("").str.len().mean(), 1),
        "平均回答长度": round(df["text_b"].fillna("").str.len().mean(), 1),
    }

t1 = pd.DataFrame([
    describe(tr, meta["train_split"]),
    describe(te, meta["test_split"]),
])
print("\n" + "=" * 70)
print("表 1 数据统计记录（迁移数据的后两行在 step7 补齐）")
print(t1.to_string(index=False))
t1.to_csv(config.DATA_DIR / "table1_data_stats.csv", index=False, encoding="utf-8-sig")

# --------------------------------------------------------------------------- #
# 3. 图 1：标签分布
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (df, name) in zip(axes, [(tr, meta["train_split"]), (te, meta["test_split"])]):
    vc = df["label"].value_counts()
    ax.bar(range(len(vc)), vc.values, color="#378ADD")
    ax.set_xticks(range(len(vc)))
    ax.set_xticklabels(vc.index, rotation=20, ha="right", fontsize=9)
    ax.set_title(f"{name} 标签分布 (n={len(df)})")
    ax.set_ylabel("样本数")
    for i, v in enumerate(vc.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig(config.FIG_DIR / "fig1_label_dist.png", dpi=200)
plt.close(fig)
print("\n[图 1] 已保存 outputs/figures/fig1_label_dist.png")

print("\n各类占比（%）—— 写「为什么用 Macro-F1」必须引用这组数字：")
share = (tr["label"].value_counts(normalize=True) * 100).round(2)
for k, v in share.items():
    print(f"  {k:<22s} {v:>6.2f}%")
print(f"  最大类 / 最小类 倍数 = {share.max() / share.min():.2f}")

# --------------------------------------------------------------------------- #
# 4. 图 2：回答长度分布（按 clarity_label 分层）
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(8, 4.5))
for lab in tr["label"].unique():
    sub = tr.loc[tr["label"] == lab, "text_b"].fillna("").str.len()
    ax.hist(sub, bins=50, alpha=0.55, label=f"{lab} (n={len(sub)})")
ax.set_xlabel("回答字符数")
ax.set_ylabel("样本数")
ax.set_title("回答长度分布（按 clarity_label 分层）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(config.FIG_DIR / "fig2_len_dist.png", dpi=200)
plt.close(fig)
print("\n[图 2] 已保存 outputs/figures/fig2_len_dist.png")

# --------------------------------------------------------------------------- #
# 4b. 图 1b：细粒度标签 evasion_label 的分布（报告要求，之前漏了）
# --------------------------------------------------------------------------- #
if "evasion_label" in tr.columns:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    vc = tr["evasion_label"].value_counts()
    ax.barh(range(len(vc)), vc.values, color="#1D9E75")
    ax.set_yticks(range(len(vc)))
    ax.set_yticklabels(vc.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("样本数")
    ax.set_title("evasion_label 细粒度标签分布（train）")
    for i, v in enumerate(vc.values):
        ax.text(v, i, f" {v}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig1b_evasion_dist.png", dpi=200)
    plt.close(fig)
    print("\n[图 1b] 已保存 outputs/figures/fig1b_evasion_dist.png")
    print("细粒度标签占比（%）：")
    for k, v in (vc / vc.sum() * 100).round(2).items():
        print(f"  {k:<22s} {v:>6.2f}%")

# --------------------------------------------------------------------------- #
# 5. 图 2b：按 president 统计样本量（报告要求，用于判断泄漏风险）
# --------------------------------------------------------------------------- #
print("\n" + "=" * 70)
print("数据泄漏检查")
gcol = "group"
if gcol in tr.columns and tr[gcol].notna().any():
    fig, ax = plt.subplots(figsize=(9, 4.2))
    tr[gcol].value_counts().head(20).plot(kind="barh", ax=ax, color="#7F77DD")
    ax.invert_yaxis()
    ax.set_xlabel("样本数")
    ax.set_title(f"train 中各 president 的样本量（共 {tr[gcol].nunique()} 位）")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig2b_group_count.png", dpi=200)
    plt.close(fig)
    print("[图 2b] 已保存 outputs/figures/fig2b_group_count.png")

    a, b = set(tr[gcol].dropna()), set(te[gcol].dropna())
    ov = a & b
    print(f"  train 有 {len(a)} 个 president，test 有 {len(b)} 个，共有 {len(ov)} 个")
    if len(b) == 0:
        print("  ⚠️ test 划分的 president 字段**全部缺失**（这是 QEvasion 数据集本身的特性，"
              "不是代码问题），所以无法做跨 train/test 的按人泄漏检查。"
              "报告里必须如实写明这一点，并把检查退化为「train 内部各 president 的样本量分布」。")
        print("  train 内各 president 样本量：")
        print(tr[gcol].value_counts().to_string())
    else:
        print(f"  → 共有比例 {len(ov) / max(len(a), 1) * 100:.1f}%")
else:
    print("  未找到 group 列（president），跳过按来源的分组检查")

audit = {}
for col in ["question", "interview_question", "interview_answer", "pair"]:
    if col not in tr.columns or col not in te.columns:
        audit[col] = {"status": "column_missing"}
        continue
    left = set(tr[col].dropna().astype(str))
    right = set(te[col].dropna().astype(str))
    overlap = left & right
    audit[col] = {
        "unique_train": len(left),
        "unique_test": len(right),
        "unique_overlap": len(overlap),
        "test_rows_hit": int(te[col].astype(str).isin(overlap).sum()),
    }
    print(f"  {col:<20s} 唯一交集 {len(overlap):>3d}，命中 test 行 "
          f"{audit[col]['test_rows_hit']:>3d}")
(config.DATA_DIR / "train_test_overlap_audit.json").write_text(
    json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n提示：如果共有比例很高，请在报告里如实写出，并说明这是本实验的局限；"
      "\n      有条件的话补一个按 president 划分的干净划分做稳健性验证。")
