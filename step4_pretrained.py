# -*- coding: utf-8 -*-
"""Step 4：基线 B —— 预训练句向量 + 逻辑回归。

对应报告：表 2、表 3 里的「预训练表示」一行
报告说基线 B「必做其一」，本文给的是最省事、不需要显卡的那一种。

依赖（约 1.5 GB，需要时才装）：
    .venv\\Scripts\\python.exe -m pip install sentence-transformers --index-url https://pypi.org/simple
"""
import sys

import numpy as np
import pandas as pd

import config
from common import (LabelMap, add_y, evaluate, load_frames, save_predictions, set_seed)

set_seed(config.SEED)

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("未安装 sentence-transformers，无法跑基线 B。")
    print("安装命令（注意用官方源，本机走清华源会被代理挡住）：")
    print("  .venv\\Scripts\\python.exe -m pip install sentence-transformers "
          "--index-url https://pypi.org/simple")
    sys.exit(1)

tr, te, meta = load_frames()
lm = LabelMap.load(config.DATA_DIR / "label_map.json")
tr, te = add_y(tr, lm), add_y(te, lm)

print(f"加载预训练模型：{config.ST_MODEL}")
print("（首次运行会联网下载约 90 MB，之后走本地缓存 .hf_cache/）")
model = SentenceTransformer(config.ST_MODEL)
print(f"向量维度：{model.get_sentence_embedding_dimension()}\n")


# --------------------------------------------------------------------------- #
# 关键设计：不只把两个向量拼起来，还喂它们的「差」和「逐元素乘积」
#   |a-b| 编码"两个文本差多远"，a*b 编码"在哪些语义维度上同时激活"
#   这是句对任务的经典做法，只用拼接会差一截
# --------------------------------------------------------------------------- #
def encode(df: pd.DataFrame, tag: str) -> np.ndarray:
    """编码并把结果缓存到 outputs/cache/，供 step4b 的融合模型复用，避免重复编码。"""
    cache = config.OUT_DIR / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    fp = cache / f"st_{tag}.npy"
    if fp.exists():
        print(f"  [{tag}] 命中缓存 {fp.name}")
        return np.load(fp)
    ea = model.encode(df["text_a"].tolist(), batch_size=64,
                      normalize_embeddings=True, show_progress_bar=True)
    eb = model.encode(df["text_b"].tolist(), batch_size=64,
                      normalize_embeddings=True, show_progress_bar=True)
    feats = np.hstack([ea, eb, np.abs(ea - eb), ea * eb])
    np.save(fp, feats)
    # 顺便把单独的两段也存下来，融合模型要用原始句向量
    np.save(cache / f"st_{tag}_a.npy", ea)
    np.save(cache / f"st_{tag}_b.npy", eb)
    print(f"  [{tag}] 已缓存 {feats.shape} -> {fp.name}")
    return feats


X_tr, X_te = encode(tr, "train"), encode(te, "test")
print(f"\n特征维度：train {X_tr.shape} / test {X_te.shape}")
print(f"（= 4 x {model.get_sentence_embedding_dimension()}，报告表 2 的"
      f"「文本表示向量长度」填 {model.get_sentence_embedding_dimension()}）\n")

# --------------------------------------------------------------------------- #
# 训练 + 评估
# --------------------------------------------------------------------------- #
from sklearn.linear_model import LogisticRegression     # noqa: E402

clf = LogisticRegression(C=1.0, max_iter=config.LR_MAX_ITER,
                         class_weight="balanced", random_state=config.SEED)
clf.fit(X_tr, tr["y"])

prob = clf.predict_proba(X_te)
pred = prob.argmax(axis=1)

save_predictions(te, prob, pred, lm, config.PRED_DIR / "st_lr.csv")
m, cm = evaluate(te["y"].tolist(), pred.tolist(), lm,
                 str(config.PRED_DIR / "st_lr"),
                 extra={"model": "st_lr", "encoder": config.ST_MODEL,
                        "vector_dim": model.get_sentence_embedding_dimension(),
                        "features": int(X_tr.shape[1])})

print("=" * 70)
print(f"[基线 B] {config.ST_MODEL}")
print(f"  Accuracy  = {m['accuracy']}")
print(f"  Macro-P   = {m['macro_precision']}")
print(f"  Macro-R   = {m['macro_recall']}")
print(f"  Macro-F1  = {m['macro_f1']}")
print("=" * 70)
print("类别级结果（报告表 4）：")
print(pd.DataFrame(m["per_class"]).to_string(index=False))
print("\n下一步：跑 step5_eval.py 汇总所有模型的成绩、画混淆矩阵。")
