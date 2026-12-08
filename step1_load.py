# -*- coding: utf-8 -*-
"""Step 1：下载 QEvasion -> 核对字段真名 -> 存快照 -> 建立标签映射。

对应报告：表 1 的数据来源、标签映射表、数据版本记录
"""
import config          # ⚠️ 必须最先导入：它在导入时设好 HF_ENDPOINT / NO_PROXY / HF_HOME，
                       #    而 datasets 和 huggingface_hub 是在「被导入的那一刻」读取这些环境变量的。
                       #    写成 import config 在 from datasets import ... 之后，镜像就会失效。
import datetime
import json
import os
import hashlib

from datasets import load_dataset

from common import LabelMap, build_frame

# --------------------------------------------------------------------------- #
# 1. 下载 + 核对（不要跳过 print，报告明确要求"不得在了解字段之前直接删除数据"）
# --------------------------------------------------------------------------- #
ds = load_dataset(config.DATASET_NAME, revision=config.DATASET_REVISION)

print("=" * 70)
print("全部 split 和样本数：")
print(ds)
print("=" * 70)
print("第一条样本的原始字段：")
_first = ds[list(ds.keys())[0]][0]
print(json.dumps(_first, ensure_ascii=False, indent=2)[:2500])
print("=" * 70)

# 自动挑训练/测试划分（不同数据集命名不一样，别写死）
splits = list(ds.keys())
TRAIN = "train" if "train" in splits else splits[0]
if "test" in splits:
    TEST = "test"
elif "validation" in splits:
    TEST = "validation"
else:
    TEST = splits[-1]
print(f"本次使用：train = {TRAIN!r}，test = {TEST!r}\n")

# --------------------------------------------------------------------------- #
# 2. 统一字段适配 + 保存快照
#    如果上面打印出来的字段名和 config.QEV_FIELDS 不一致，改 config.py 那一行即可
# --------------------------------------------------------------------------- #
frames = {}
for split in ds:
    df = build_frame(ds[split], **config.QEV_FIELDS)
    frames[split] = df
    out = config.DATA_DIR / f"source_{split}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[保存] {split:>11s}  {len(df):>6d} 条 -> {out.name}")

# --------------------------------------------------------------------------- #
# 3. 标签映射表（报告要填的那张表）
# --------------------------------------------------------------------------- #
labels = sorted(set(frames[TRAIN]["label"]) | set(frames[TEST]["label"]))
lm = LabelMap(labels)
lm.save(config.DATA_DIR / "label_map.json")
print("\n标签映射表（请抄进报告）：")
print(lm.table().to_string(index=False))

# 细粒度标签也打印一份，错误分析时要用
for col in ("evasion_label",):
    if col in frames[TRAIN].columns:
        print(f"\n[{col}] 取值分布（{TRAIN}）：")
        print(frames[TRAIN][col].value_counts().to_string())

# --------------------------------------------------------------------------- #
# 4. 数据版本记录（报告要求写"本次使用的数据版本与日期"）
# --------------------------------------------------------------------------- #
meta = {
    "dataset": config.DATASET_NAME,
    "revision": config.DATASET_REVISION,
    "loaded_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "hf_endpoint": os.environ.get("HF_ENDPOINT"),
    "train_split": TRAIN,
    "test_split": TEST,
    "splits": {k: len(v) for k, v in ds.items()},
    "columns": list(ds[TRAIN].column_names),
    "label_map": lm.s2i,
    "seed": config.SEED,
    "file_sha256": {
        f"source_{TRAIN}.csv": hashlib.sha256(
            (config.DATA_DIR / f"source_{TRAIN}.csv").read_bytes()).hexdigest(),
        f"source_{TEST}.csv": hashlib.sha256(
            (config.DATA_DIR / f"source_{TEST}.csv").read_bytes()).hexdigest(),
    },
}
(config.DATA_DIR / "data_version.json").write_text(
    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n数据版本已写入 data/data_version.json")
