# -*- coding: utf-8 -*-
"""Step 9：BERT 句对微调（报告"基线 B"里的第二条路线）。

对应报告：基线 B 的第二个方案「BERT / RoBERTa 等编码器进行句对微调」。

======================= 提速设计（CPU 32 核 / 仅 AVX2，无 bf16）=======================
本机实测：CPU 只有 AVX2 指令集，**没有 AVX512 / bf16 / AMX**，所以半精度加速用不上。
只能从「减少计算量」和「提高线程利用率」两条路走：

1. 用 distilbert（6 层 67M）而非 bert-base（12 层 110M）—— 层数减半
2. **头尾截断**到 224 token（前 112 + 后 112）：QEvasion 的回答开头常是直接回应/拒答、
   结尾常有总结，砍尾会丢证据
3. **长度分桶批处理**：把样本按 token 长度排序后分批，让同批长度接近，
   动态 padding 的浪费从约 28% 降到约 10%
4. **batch 64**（而非 32）：CPU 上更大 batch 能显著提升 GEMM 的线程利用率
5. **一次性预分词**（3448 条约 2 秒），训练循环零重复编码
6. 线程数通过 **OMP_NUM_THREADS / MKL_NUM_THREADS 环境变量**在 import torch 前设定
   （只在 import 后调 set_num_threads 往往不完全生效，实测默认只给了 24 线程）
7. **每轮存检查点 + 支持断点续训**：本机长任务曾被外部清理掉一次，
   存了检查点就不用从头再跑
8. 验证集从训练集 9:1 切出（**不用测试集调参**），验证集早停
"""
import argparse
import os
import time

# ---- 必须在 import torch 之前设线程环境变量，否则不生效 ----
os.environ.setdefault("OMP_NUM_THREADS", "32")
os.environ.setdefault("MKL_NUM_THREADS", "32")
os.environ.setdefault("KMP_BLOCKTIME", "1")

import config          # ⚠️ 必须先于 transformers/hub 导入：它设置 HF_ENDPOINT / NO_PROXY / HF_HOME  # noqa: E402

import numpy as np     # noqa: E402
import torch           # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from common import (LabelMap, add_y, evaluate, load_frames,  # noqa: E402
                    save_predictions, set_seed)

set_seed(config.SEED)
torch.set_num_threads(32)
try:
    torch.set_num_interop_threads(2)
except Exception:
    pass

_ap = argparse.ArgumentParser()
_ap.add_argument("--model", default="distilbert/distilbert-base-uncased")
_ap.add_argument("--tag", default="bert_ft")
_ap.add_argument("--max-len", type=int, default=224)
_ap.add_argument("--batch", type=int, default=64)
_ap.add_argument("--epochs", type=int, default=3)
_ap.add_argument("--lr", type=float, default=2e-5)
_ap.add_argument("--wd", type=float, default=0.01)
_ap.add_argument("--patience", type=int, default=1)
_ap.add_argument("--no-class-weight", action="store_true")
_ap.add_argument("--eval-only", action="store_true",
                 help="跳过训练，直接加载检查点做测试集评估")
_A = _ap.parse_args()

MODEL_NAME = _A.model
TAG = _A.tag
MAX_LEN = _A.max_len
BATCH = _A.batch
EPOCHS = _A.epochs
LR = _A.lr
WD = _A.wd
WARMUP = 0.1
PATIENCE = _A.patience
VAL_RATIO = 0.1
USE_CW = not _A.no_class_weight
EVAL_ONLY = _A.eval_only
CKPT = config.OUT_DIR / "cache" / f"{TAG}_ckpt.pt"

tr, te, meta = load_frames()
lm = LabelMap.load(config.DATA_DIR / "label_map.json")
tr, te = add_y(tr, lm), add_y(te, lm)

print(f"模型：{MODEL_NAME}")
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME,
                                                           num_labels=len(lm))
model.train()
print(f"参数量：{sum(p.numel() for p in model.parameters())/1e6:.1f}M")
print(f"最大长度 {MAX_LEN}（头尾截断）| batch {BATCH} | epochs {EPOCHS} | lr {LR} | wd {WD} | class_weight={USE_CW}")
print(f"torch 线程：{torch.get_num_threads()}（OMP={os.environ['OMP_NUM_THREADS']}）")


# --------------------------------------------------------------------------- #
# 1. 一次性预分词 + 头尾截断
# --------------------------------------------------------------------------- #
CLS = tok.cls_token_id if tok.cls_token_id is not None else tok.convert_tokens_to_ids("[CLS]")
SEP = tok.sep_token_id if tok.sep_token_id is not None else tok.convert_tokens_to_ids("[SEP]")


def encode_one(q, a):
    """[CLS] 问题 [SEP] 回答 [SEP]，回答超长时头尾各留一半。"""
    qi = tok(str(q), add_special_tokens=False)["input_ids"]
    ai = tok(str(a), add_special_tokens=False)["input_ids"]
    if len(qi) > MAX_LEN // 3:
        qi = qi[:MAX_LEN // 3]
    room = MAX_LEN - len(qi) - 2
    if len(ai) > room:
        h = room // 2
        ai = ai[:h] + ai[-(room - h):]
    return [CLS] + qi + [SEP] + ai + [SEP]


def encode_all(df):
    t0 = time.time()
    ids = [encode_one(q, a) for q, a in zip(df["text_a"], df["text_b"])]
    lens = np.array([len(x) for x in ids])
    print(f"  预分词 {len(ids)} 条，用时 {time.time()-t0:.1f}s，"
          f"平均 {lens.mean():.1f} / 中位 {np.median(lens):.0f} / 最长 {lens.max()} token")
    return ids, lens


print("\n[预分词]")
tr_ids, tr_lens = encode_all(tr)
te_ids, te_lens = encode_all(te)

# --------------------------------------------------------------------------- #
# 2. 切验证集（绝不用测试集调参）
# --------------------------------------------------------------------------- #
n = len(tr)
i_tr, i_va = train_test_split(np.arange(n), test_size=VAL_RATIO,
                              random_state=config.SEED, stratify=tr["y"].values)
print(f"\n训练 {len(i_tr)} 条 / 验证 {len(i_va)} 条（从 train 切）")


def make_batches(indices, ids, lens, y, batch, shuffle_buckets=False):
    """按长度分桶：同批样本长度接近，动态 padding 的浪费最小。"""
    order = np.array(indices)
    if shuffle_buckets:
        order = order[np.argsort(lens[order], kind="stable")]
        chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
        chunks = [np.random.permutation(c) for c in chunks]
        np.random.shuffle(chunks)
        groups = chunks
    else:
        groups = [order[i:i + batch] for i in range(0, len(order), batch)]
    for chunk in groups:
        seqs = [ids[i] for i in chunk]
        L = max(len(x) for x in seqs)
        inp = torch.zeros((len(seqs), L), dtype=torch.long)
        am = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, sq in enumerate(seqs):
            inp[r, :len(sq)] = torch.tensor(sq, dtype=torch.long)
            am[r, :len(sq)] = 1
        yield inp, am, torch.tensor([y[i] for i in chunk], dtype=torch.long)


# --------------------------------------------------------------------------- #
# 3. 训练（类别权重与基线保持一致的 balanced 口径）
# --------------------------------------------------------------------------- #
yv = tr["y"].values
cnt = np.bincount(yv[i_tr], minlength=len(lm))
w = torch.tensor((cnt.sum() / (len(cnt) * cnt)).astype(np.float32))
print(f"类别权重（balanced）：{dict(zip(lm.labels, w.tolist()))}\n")
crit = nn.CrossEntropyLoss(weight=w)
crit = nn.CrossEntropyLoss(weight=w) if USE_CW else nn.CrossEntropyLoss()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

steps_per_epoch = len(i_tr) // BATCH + 1
total_steps = steps_per_epoch * EPOCHS
warm = max(int(total_steps * WARMUP), 1)


def lr_at(step):
    if step < warm:
        return step / warm
    return max(0.0, (total_steps - step) / max(total_steps - warm, 1))


@torch.inference_mode()
def predict(ids, indices, batch=128):
    model.eval()
    preds, probs = [], []
    for inp, am, _ in make_batches(indices, ids, tr_lens, yv, batch, False):
        p = torch.softmax(model(input_ids=inp, attention_mask=am).logits, dim=-1)
        probs.append(p.numpy())
        preds.append(p.argmax(-1).numpy())
    return np.concatenate(preds), np.concatenate(probs)


# ---- 断点续训 ----
start_ep, best_f1, bad = 1, -1.0, 0
if CKPT.exists():
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["state"])
    start_ep, best_f1 = sd["epoch"] + 1, sd["best_f1"]
    print(f"[断点续训] 从 epoch {start_ep} 继续，已记录最佳验证 Macro-F1={best_f1:.4f}\n")

step = (start_ep - 1) * steps_per_epoch
if EVAL_ONLY:
    if not CKPT.exists():
        raise SystemExit("--eval-only 需要已有检查点")
    _sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(_sd["state"])
    best_f1 = _sd["best_f1"]
    print(f"[仅评估] 已加载检查点 epoch={_sd['epoch']} "
          f"验证 Macro-F1={best_f1:.4f}")
    _SKIP = True
else:
    _SKIP = False
for ep in (() if _SKIP else range(start_ep, EPOCHS + 1)):
    model.train()
    t0, run_loss, nb = time.time(), 0.0, 0
    for inp, am, yb in make_batches(i_tr, tr_ids, tr_lens, yv, BATCH,
                                    shuffle_buckets=True):
        for g in opt.param_groups:
            g["lr"] = LR * lr_at(step)
        opt.zero_grad()
        loss = crit(model(input_ids=inp, attention_mask=am).logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        run_loss += loss.item()
        nb += 1
        if nb % 10 == 0:
            print(f"    ep{ep} step {nb}/{steps_per_epoch} "
                  f"loss={run_loss/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
    pv, _ = predict(tr_ids, i_va)
    vf1 = f1_score(yv[i_va], pv, average="macro", zero_division=0)
    print(f"  [epoch {ep}] loss={run_loss/max(nb,1):.4f}  验证 Macro-F1={vf1:.4f}  "
          f"用时 {time.time()-t0:.0f}s", flush=True)
    if vf1 > best_f1 + 1e-4:
        best_f1, bad = vf1, 0
        torch.save({"state": model.state_dict(), "epoch": ep,
                    "best_f1": best_f1}, CKPT)
        print(f"    -> 已保存检查点（最佳 {best_f1:.4f}）", flush=True)
    else:
        bad += 1
        if bad > PATIENCE:
            print(f"  验证集连续 {bad} 轮未提升，早停")
            break

if CKPT.exists():
    model.load_state_dict(torch.load(CKPT, map_location="cpu",
                                     weights_only=False)["state"])
print(f"\n最佳验证 Macro-F1 = {best_f1:.4f}")

# --------------------------------------------------------------------------- #
# 4. 测试集评估
# --------------------------------------------------------------------------- #
pred, prob = predict(te_ids, np.arange(len(te)))
save_predictions(te, prob, pred, lm, config.PRED_DIR / f"{TAG}.csv")
m, cm = evaluate(te["y"].tolist(), pred.tolist(), lm,
                 str(config.PRED_DIR / TAG),
                 extra={"model": TAG, "encoder": MODEL_NAME,
                        "max_len": MAX_LEN, "epochs": EPOCHS, "lr": LR,
                        "batch": BATCH, "val_macro_f1": round(float(best_f1), 4), "use_class_weight": USE_CW})

print("=" * 84)
print(f"[BERT 句对微调] {MODEL_NAME}")
print(f"  Accuracy  = {m['accuracy']}")
print(f"  Macro-P   = {m['macro_precision']}")
print(f"  Macro-R   = {m['macro_recall']}")
print(f"  Macro-F1  = {m['macro_f1']}")
print("=" * 84)
import pandas as pd  # noqa: E402
print(pd.DataFrame(m["per_class"]).to_string(index=False))
print("\n跑完记得重跑 step5_eval.py / step6_errors.py / step7_transfer.py / "
      "step8_robustness.py / make_screenshot.py 刷新汇总。")
