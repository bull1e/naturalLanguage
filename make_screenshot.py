# -*- coding: utf-8 -*-
"""生成「关键运行结果截图」：把真实的结果文件渲染成终端窗口样式的 PNG。

⚠️ 图里的每一行都是从 outputs/predictions/ 下的真实结果文件读出来的，
   不是手写死的；改数据后重跑本脚本，图会自动更新。
   当然你也可以直接截终端，这张图只是省事。

用法：python make_screenshot.py
输出：outputs/figures/fig4_run_screenshot.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch

import config

OUT = config.FIG_DIR / "fig4_run_screenshot.png"
PRED = config.PRED_DIR


def rows():
    """从真实结果文件拼出要显示的终端内容。"""
    L = [("PS D:\\COURSES\\naturallanguage\\qevasion_lab> "
          ".venv\\Scripts\\python.exe step3_tfidf.py", "cmd"),
         ("标签映射: {'Ambivalent': 0, 'Clear Non-Reply': 1, 'Clear Reply': 2}", "out")]
    t = pd.read_csv(PRED / "tfidf_summary.csv")
    for _, r in t.iterrows():
        cw = str(r["class_weight"])
        cw = "None" if cw in ("nan", "None") else cw
        L.append((f"[{str(r['模型']):<14s}] ngram={str(r['ngram']):<8s} "
                  f"cw={cw:<9s} 特征数={int(r['词表大小']):<6d} "
                  f"Acc={r['Accuracy']:.4f}  Macro-F1={r['Macro-F1']:.4f}", "out"))

    L.append(("", "out"))
    L.append(("PS ...> .venv\\Scripts\\python.exe step4b_improve.py", "cmd"))
    cmp_df = pd.read_csv(PRED / "improved_compare.csv")
    for _, r in cmp_df.iterrows():
        L.append((f"{r['模型']:<44s} Macro-F1={r['Macro-F1']:.4f}", "ok"))

    L.append(("", "out"))
    L.append(("PS ...> .venv\\Scripts\\python.exe step5_eval.py", "cmd"))
    L.append(("表 3  模型总体性能（原任务，按 Macro-F1 降序）", "out"))
    L.append(("           模型  Accuracy  Macro-P  Macro-R  Macro-F1", "out"))
    best = pd.read_csv(PRED / "table3_source_only.csv")
    for i, r in best.iterrows():
        L.append((f"{r['模型']:>13s}    {r['Accuracy']:.4f}   {r['Macro-P']:.4f}"
                  f"   {r['Macro-R']:.4f}    {r['Macro-F1']:.4f}",
                  "ok" if i == 0 else "out"))
    L.append(("", "out"))
    t4 = pd.read_csv(PRED / "table4_best_per_class.csv")
    L.append((f"最佳模型 = {best.iloc[0]['模型']}  "
              f"Macro-F1 = {best.iloc[0]['Macro-F1']:.4f}", "ok"))
    L.append(("  类别                 样本数  Precision  Recall     F1", "out"))
    for _, r in t4.iterrows():
        L.append((f"  {str(r['类别']):<20s} {int(r['样本数']):>5d}    "
                  f"{r['Precision']:.4f}   {r['Recall']:.4f}  {r['F1']:.4f}",
                  "ok" if str(r["类别"]) == "Macro Average" else "out"))
    L.append(("[图 3] 已保存 outputs/figures/fig3_confusion.png", "out"))

    L.append(("", "out"))
    L.append(("PS ...> .venv\\Scripts\\python.exe step7_transfer.py", "cmd"))
    t7 = pd.read_csv(PRED / "table7_transfer.csv")
    for _, r in t7.iterrows():
        L.append((f"{str(r['实验设置'])[:34]:<36s} Acc={r['Accuracy']:.4f}  "
                  f"Macro-F1={r['Macro-F1']:.4f}", "out"))

    L.append(("", "out"))
    L.append(("PS ...> .venv\\Scripts\\python.exe step8_robustness.py", "cmd"))
    rb = pd.read_csv(PRED / "robust_summary.csv")
    for _, r in rb.iterrows():
        L.append((f"{str(r['评估方式']):<30s} Macro-F1 = {r['Macro-F1']}", "ok"))
    return L


LINES = rows()
BG, FG, CMD, OK = "#1E1E1E", "#D4D4D4", "#4EC9B0", "#B5CEA8"
W = 12.6
H = 0.285 * len(LINES) + 0.95
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fig.patch.set_facecolor(BG)
ax.add_patch(FancyBboxPatch((0.05, 0.05), W - 0.10, H - 0.10,
                            boxstyle="round,pad=0.0,rounding_size=0.16",
                            linewidth=0, facecolor=BG))
for i, c in enumerate(["#FF5F57", "#FEBC2E", "#28C840"]):
    ax.add_patch(Circle((0.28 + i * 0.21, H - 0.27), 0.052, color=c))
ax.text(W / 2, H - 0.27, "qevasion_lab — 运行结果", ha="center", va="center",
        fontsize=8, color="#9A9A9A", family="Microsoft YaHei")

y = H - 0.58
for text, kind in LINES:
    color = CMD if kind == "cmd" else (OK if kind == "ok" else FG)
    ax.text(1.05 * 0.24, y, text, ha="left", va="center", fontsize=7.2,
            color=color, family="Microsoft YaHei")
    y -= 0.285

fig.savefig(OUT, dpi=200, facecolor=BG, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
print(f"已生成：{OUT}  ({OUT.stat().st_size:,} 字节, {len(LINES)} 行)")
