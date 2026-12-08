# -*- coding: utf-8 -*-
"""公共工具：随机种子、标签映射、统一字段适配器、统一评估出口。

迁移到别的「文本对分类」数据集时，只有 build_frame() 的字段名参数需要变，
其余两百行流程代码一行都不用改 —— 这就是报告里说的「统一字段适配器」。
"""
import json
import random
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SEP = " [SEP] "     # 拼句对时用的分隔符，显式写出来，别用空格糊过去


def stable_group_ids(values) -> np.ndarray:
    """按完整回答分组，确保相同回答不会跨训练/验证集合。"""
    return np.array([
        hashlib.sha256(str(value).encode("utf-8")).hexdigest()
        for value in values
    ])


# --------------------------------------------------------------------------- #
# 1. 可复现性
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / （装了的话）PyTorch 的随机种子。每个脚本开头都要调。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass    # 没装 torch 也能跑基线 A/B1


# --------------------------------------------------------------------------- #
# 2. 标签映射
# --------------------------------------------------------------------------- #
class LabelMap:
    """原始标签字符串 <-> 0..K-1 整数，双向可查。

    报告里的「标签映射表」直接用 table() 导出。
    """

    def __init__(self, labels):
        self.labels = list(labels)
        self.s2i = {s: i for i, s in enumerate(self.labels)}
        self.i2s = {i: s for s, i in self.s2i.items()}

    def encode(self, s):
        # 故意用 raise 而不是静默跳过：数据集多出未知标签时必须让人发现，
        # 否则测试集会悄悄少样本，Macro-F1 却看起来更高。
        if s not in self.s2i:
            raise KeyError(f"遇到未登记的标签 {s!r}，请先更新标签映射表")
        return self.s2i[s]

    def decode(self, i):
        return self.i2s[int(i)]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"id": range(len(self.labels)), "label": self.labels})

    def save(self, path):
        Path(path).write_text(json.dumps(self.labels, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def __len__(self):
        return len(self.labels)


def to_record(ex, q, a, y, g=None) -> dict:
    """统一字段适配器（单条版本）：把任意文本对样本转成同一种 record。"""
    return {
        "text_a": str(ex.get(q) or "").strip(),
        "text_b": str(ex.get(a) or "").strip(),
        "label":  str(ex[y]),
        "group":  str(ex.get(g)) if (g and ex.get(g) is not None) else None,
    }


def build_frame(raw_ds, q, a, y, g=None) -> pd.DataFrame:
    """统一字段适配器（批量版本）：HF Dataset -> 标准 DataFrame。

    产出固定列：text_a / text_b / label / group / pair，同时保留原始所有列
    （evasion_label、title、date 等后面做分析还要用）。
    """
    df = raw_ds.to_pandas()
    df["text_a"] = df[q].fillna("").astype(str).str.strip()
    df["text_b"] = df[a].fillna("").astype(str).str.strip()
    df["label"] = df[y].astype(str)
    df["group"] = df[g].astype(str) if (g and g in df.columns) else None
    df["pair"] = df["text_a"] + SEP + df["text_b"]
    return df


# --------------------------------------------------------------------------- #
# 3. 统一评估出口
# --------------------------------------------------------------------------- #
def evaluate(y_true, y_pred, label_map: LabelMap, out_prefix: str, extra: dict | None = None):
    """一次调用产出报告表 3 / 表 4 需要的全部数字。

    写出两个文件：
      <out_prefix>.metrics.json   —— Accuracy / Macro-P / Macro-R / Macro-F1 / 混淆矩阵
      <out_prefix>.per_class.csv  —— 类别级 样本数 / Precision / Recall / F1
    返回 (metrics, confusion_matrix)
    """
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)

    names = label_map.labels
    ids = list(range(len(names)))

    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=ids)

    per_class = pd.DataFrame({
        "类别": names,
        "样本数": sup,
        "Precision": p.round(4),
        "Recall": r.round(4),
        "F1": f1.round(4),
    })
    # Macro Average 一行，报告表 4 最后一行直接用
    per_class.loc[len(per_class)] = ["Macro Average", int(sup.sum()),
                                     round(float(mp), 4), round(float(mr), 4),
                                     round(float(mf1), 4)]

    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
        "per_class": per_class.to_dict(orient="records"),
        "confusion_matrix": cm.tolist(),
        "labels": names,
    }
    if extra:
        metrics.update(extra)

    Path(out_prefix + ".metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    per_class.to_csv(out_prefix + ".per_class.csv", index=False, encoding="utf-8-sig")
    return metrics, cm


def save_predictions(df: pd.DataFrame, prob, pred, label_map: LabelMap, path) -> pd.DataFrame:
    """把 gold / pred / 各类概率 落成一份 predictions.csv（报告要的交付物）。

    概率列统一叫 prob_0..prob_K-1，列名与顺序由 label_map 决定，
    避免标签字符串里有空格导致 CSV 列名难处理。
    """
    out = df[["text_a", "text_b", "label"]].copy().reset_index(drop=True)
    out = out.rename(columns={"label": "gold_label"})
    out["gold"] = df["y"].values
    for i in range(len(label_map)):
        out[f"prob_{i}"] = prob[:, i]
    out["pred"] = pred
    out["pred_label"] = [label_map.decode(i) for i in pred]
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return out


def add_y(df: pd.DataFrame, label_map: LabelMap) -> pd.DataFrame:
    """给 DataFrame 补一列整数标签 y。"""
    df = df.copy()
    df["y"] = df["label"].map(label_map.encode).astype(int)
    return df


# --------------------------------------------------------------------------- #
# 4. 读取 step1 的快照
# --------------------------------------------------------------------------- #
def load_frames():
    """读取 step1 保存的数据快照，返回 (train_df, test_df, meta)。

    后面每个脚本都从这里取数据，不再重复联网下载 —— 断网也能跑。
    """
    import config
    meta = json.loads((config.DATA_DIR / "data_version.json").read_text(encoding="utf-8"))
    tr = pd.read_csv(config.DATA_DIR / f"source_{meta['train_split']}.csv")
    te = pd.read_csv(config.DATA_DIR / f"source_{meta['test_split']}.csv")
    return tr, te, meta
