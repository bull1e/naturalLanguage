# -*- coding: utf-8 -*-
"""全局配置：路径 / 随机种子 / 超参数 全部集中在这里。

作用有两个：
1. 报告表 2「训练配置记录」直接照抄本文件的值，不用翻五个脚本
2. 复现时只改这一个文件，就能控制整条流程
"""
import os
from pathlib import Path

# ① 必须在任何 HuggingFace 库（datasets / transformers）导入之前设置。
#    本机 huggingface.co 直连不通，必须走镜像站。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# ② hf-xet 默认会把下载转到 cas-bridge.xethub.hf.co，本机该域名返回 403。
#    强制关掉 xet，走镜像站的普通 HTTPS —— 实测 3 MB/s。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# ③ HuggingFace 缓存放在仓库本地目录，确保环境自包含。
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
# ④ 本机的本地代理会拦掉 huggingface 的请求（报 httpx.ProxyError: 502），
#    但 hf-mirror.com 直连是通的（实测 3 MB/s）。把镜像站加进 NO_PROXY 白名单。
_BYPASS = ["hf-mirror.com", ".hf-mirror.com", "huggingface.co", ".huggingface.co",
           "hf.co", ".hf.co", "127.0.0.1", "localhost"]
for _k in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_k, "")
    os.environ[_k] = ",".join(filter(None, [_cur] + _BYPASS))

SEED = 42

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
PRED_DIR = OUT_DIR / "predictions"
for _d in (DATA_DIR, OUT_DIR, FIG_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- 原任务：QEvasion ----------------
DATASET_NAME = "ailsntua/QEvasion"
DATASET_REVISION = "3afc18f0b582b3cfdb927822cff57ddc6e871f9c"
# 数据集字段名。step1 会先 print 出来，如果打印结果和这里不一致，改这一行
QEV_FIELDS = dict(q="question", a="interview_answer",
                  y="clarity_label", g="president")

# ---------------- 基线 A：TF-IDF + 逻辑回归 ----------------
TFIDF_MAX_FEATURES = 50000
TFIDF_MIN_DF = 2
LR_C = 1.0
LR_MAX_ITER = 3000
# 报告要求比较 unigram 与 unigram+bigram，以及是否用 class_weight
TFIDF_GRID = [
    {"name": "tfidf_uni",     "ngram": (1, 1), "cw": None},
    {"name": "tfidf_uni_bal", "ngram": (1, 1), "cw": "balanced"},
    {"name": "tfidf_12",      "ngram": (1, 2), "cw": None},
    {"name": "tfidf_12_bal",  "ngram": (1, 2), "cw": "balanced"},
]

# ---------------- 基线 B：预训练句向量 ----------------
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ST_VECTOR_DIM = 384     # 报告表 2 的「文本表示向量长度」
MAX_LEN = 512           # 报告表 2 的「文字最大长度」

# ---------------- 迁移任务 ----------------
# ⚠️ 必须用带命名空间的 parquet 版 GLUE，且要靠 data_dir 指定子集。
#    老的 `load_dataset("glue", "qnli")` 是脚本式数据集，新版 huggingface_hub 已不支持，
#    会报 HfUriError: Repository id must be 'namespace/name', got 'glue'。
#    而 nyu-mll/glue 只有一个 'default' 配置，子集只能通过 data_dir 指定：
#    load_dataset("nyu-mll/glue", data_dir="qnli")
TRANSFER_DATASET = "nyu-mll/glue"
TRANSFER_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
TRANSFER_DATA_DIR = "qnli"
# QNLI 的字段和 QEvasion 完全不同，这里就是"统一字段适配器"要解决的事
TRANSFER_FIELDS = dict(q="question", a="sentence", y="label", g=None)
TRANSFER_LABELS = ["entailment", "not_entailment"]
TRANSFER_TEST_SPLIT = "validation"   # QNLI 的 test 无公开标签，用 validation 当测试集
