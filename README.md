# QEvasion 实验工作区

> 对话问答回避检测与跨场景迁移分析 —— 本目录是一个**自包含**的实验环境。
> Python 解释器、所有依赖、数据集、预训练模型缓存、产出文件，全部在这个文件夹里。
> 拷走整个 `qevasion_lab` 到别的电脑，理论上照样能跑（前提是装了 Python 3.13）。

配套文档：上一层的 `对话问答回避检测与跨场景迁移分析_实验操作手册.docx`

---

## 一、目录结构

```
qevasion_lab\
├── .venv\                     ← 本地虚拟环境（Python 3.13.14 + 全部依赖）
├── .hf_cache\                 ← HuggingFace 缓存（数据集和模型都会下到这里）
├── data\                      ← step1 产出的数据快照 + 标签映射表
│   ├── source_train.csv
│   ├── source_test.csv
│   ├── label_map.json         报告「标签映射表」的来源
│   ├── data_version.json      报告要写的数据集版本与日期
│   └── table1_data_stats.csv  表 1
├── outputs\
│   ├── figures\               图 1 / 图 2 / 图 3
│   └── predictions\           每个模型的 *.csv / *.metrics.json / *.per_class.csv
├── config.py                  全局配置：路径、随机种子、超参数（报告表 2 抄这里）
├── common.py                  公共工具：标签映射、统一字段适配器、统一评估
├── step1_load.py              下载数据 + 核对字段 + 存快照
├── step2_eda.py               EDA → 表 1 / 图 1 / 图 2
├── step3_tfidf.py             基线 A → 表 3
├── step4_pretrained.py        基线 B → 表 3 / 表 4
├── step5_eval.py              汇总 + 混淆矩阵 → 表 3 / 表 4 / 图 3
├── step6_errors.py            错误分析 → 表 5
├── step7_transfer.py          迁移到 QNLI → 表 7 + 表 1 后两行
├── hf_prefetch.py             【重要】绕开 huggingface_hub 落盘 bug 的预取工具
├── run_all.bat                一键从头跑完整条链路
└── requirements.txt
```

---

## 一·补：实测结果（2026-09-20 完整跑通一遍）

| 模型 | Accuracy | Macro-F1 |
|---|---|---|
| 多数类基线 | 0.6688 | 0.2672 |
| TF-IDF unigram | 0.6753 | 0.3893 |
| TF-IDF unigram + balanced | 0.5195 | 0.4147 |
| TF-IDF uni+bigram | 0.6916 | 0.3827 |
| **TF-IDF uni+bigram + balanced（最佳）** | **0.5325** | **0.4486** |
| 预训练句向量 all-MiniLM-L6-v2 | 0.5260 | 0.4325 |

迁移：原方法基线 0.4486 / 迁移基线 0.6172 / 直接迁移 0.4472 / 适配后训练 0.5885

数据：QEvasion train 3448 / test 308；QNLI train 104743 / validation 5463

### 本机特有的 6 个坑（都已绕过，换机器可能不需要）

1. **`import config` 必须写在 `from datasets import ...` 之前** —— datasets 在导入那一刻就读 `HF_ENDPOINT`，写晚了镜像失效
2. **`HF_HUB_DISABLE_XET=1`** —— 否则走 `cas-bridge.xethub.hf.co`，本机 403
3. **`NO_PROXY` 加白名单** —— 本机代理会拦 HuggingFace 请求（`httpx.ProxyError: 502`）
4. **`hf_prefetch.py`** —— huggingface_hub 下载到 blobs 正常，但落 snapshot 写出 0 字节（报 `Parquet file size is 0 bytes`），用这个脚本按快照路径用 curl 补文件。
   模型仓库的 URL **不能带 `/models/` 前缀**（只有数据集才有 `/datasets/`），带前缀会 404 返回一张 57 KB 的 HTML
5. **迁移数据集**用 `load_dataset("nyu-mll/glue", data_dir="qnli")` —— 老的 `("glue","qnli")` 是脚本式数据集，新版 huggingface_hub 不支持
6. **大文件下载被限速到 ~40 KB/s 且按文件随机** —— pip/uv 会长时间假死。解法是并行分块：
   `python pget.py <url> <dest> 8`（8 连接同时下，torch 124 MB 从 30 分钟压到约 7 分钟）

### 词表大小 / 配置（报告表 2 用）

TF-IDF unigram 词表 11614，uni+bigram 词表 50000（max_features 上限）
句向量 384 维，句对特征 = `[a, b, |a-b|, a*b]` = 1536 维
随机种子 42；LR `C=1.0, max_iter=3000`

---

## 一·补二：审计结论（2026-09-20）

### 字段语义（容易搞错，务必注意）

| 字段 | 含义 | 平均长度 |
|---|---|---|
| `interview_question` | 采访者的**整段提问**，可能包含多个问题 | 352.9 字符 |
| **`question`** | 从上面那段里提取的**目标子问题** | 84.5 字符 |
| `interview_answer` | 对这一整段提问的回答 | 1663.3 字符 |

**报告要求的输入是 `question` + `interview_answer`**（"目标子问题 question 与对应的完整回答 interview_answer"），
代码里用的是 `question`，用法正确。

### 数据结构性事实

- train 3448 行，但只有 **2004 个唯一 interview_answer** —— 约 42% 的行共享同一段回答，对应不同子问题。
  所以 `(question, answer)` 的 **76 条完全重复** 是真实重复，而"同一回答多行"是数据集设计，不是脏数据。
- test 的 `title` / `date` / `president` **全部缺失**（数据集特性），所以报告要求的"按采访来源查泄漏"无法按原方案做。
- **替代方案（已实现）**：内容级泄漏检查 —— test 中仅 3 条（1.0%）的回答在 train 出现过，`interview_question` 零重叠。

### 指标审计（独立重算比对，全部通过）

| 检查项 | 结果 |
|---|---|
| 从 predictions.csv 重算 Accuracy / Macro-P/R/F1，对比 metrics.json | 5 个模型全部一致（差异 < 1e-6） |
| 混淆矩阵重算 vs 记录 | 全部一致 |
| per_class 的 Macro Average 行 vs 各类均值 | 全部一致 |
| 混淆矩阵行和 vs 各类样本数 | 全部一致（总和 308） |
| 概率行和是否为 1、argmax 是否等于 pred | 全部一致 |

### 复现验证

清空 `outputs/` 后从头跑完 7 步，全部 EXIT=0；表 3 / 表 4 / 表 7 的数值与首次运行**逐单元格一致（差异 0）**。

复现过程中修掉一个幂等性 bug：原先重复执行「step2 → step7」会因 step2 覆盖 `table1_data_stats.csv` 而丢失迁移数据的两行。已改为先剔除已有的「迁移-」行再拼接，现在任意顺序重复执行结果都一致。

### 迁移映射规则敏感性检验

「三分类压二分类」的映射是人为选的，为验证结论稳固性，跑了三种映射方向：

| 映射方案 | Accuracy | Macro-F1 |
|---|---|---|
| Clear Non-Reply → not_entailment（原方案） | 0.4858 | 0.4472 |
| Clear Reply → not_entailment | 0.4972 | 0.4681 |
| Ambivalent → not_entailment | 0.5116 | 0.5115 |
| 不做模型，全猜 entailment | 0.4946 | 0.3309 |

三种方案都落在二分类随机水平（0.5）附近 → **"表面词汇特征不可迁移"这个结论不依赖映射规则的选择**。

### 已知的未完成项（报告里要如实标注）

- ~~「预训练模型+改进」未做~~ → **已完成**，见下
- ~~「多次运行的均值与标准差」未做~~ → **已完成**，见下
- ~~「关键运行结果图表截图」需自行截取~~ → **已生成** `outputs/figures/fig4_run_screenshot.png`

---

## 一·补三：补做完成的三项（2026-09-20）

### 1. 预训练模型+改进（step4b_improve.py）

**改进思路来自错误分析**：错例显示模型在用回答长度当捷径，而不是判断"回答是否覆盖了问题"。
因此在句向量之外**显式构造 10 维统计特征**：log回答长度、log问题长度、log长度比、
**问题实词覆盖率**、拒答标记计数、回避/转折标记计数、句子数、逗号数、极短回答标记、超长回答标记，
再对正则强度 C 做 5 折交叉验证调优。

| 模型 | 维度 | Macro-F1 | 相对基线 B |
|---|---|---|---|
| 基线 B 纯句向量 | 1536 | 0.4325 | — |
| **改进 B+ 句向量+统计特征** | **1546** | **0.4598** | **+0.0273** |
| 基线 A TF-IDF（参考） | 50000 | 0.4486 | +0.0161 |

改进后**超过基线 A，成为本实验最优模型**；三个类别的 F1 全部上升。
附带发现：`|a-b|` 与 `a*b` 交互特征在本任务上贡献 **−0.0090**（略微有害），已如实记录。

> 曾经试过"TF-IDF 稀疏 + 句向量稠密 横向拼接"的简单融合，Macro-F1 只有 0.4257，**低于两个基线**，
> 已否决并删除产物。这说明"把两个模型拼起来"不等于改进，**针对失效模式的特征工程才有效**。

### 2. 多次运行（step8_robustness.py）

| 评估方式 | 次数 | Accuracy | Macro-F1 |
|---|---|---|---|
| 固定测试集 × 3 个随机种子（42/2024/7） | 3 | 0.5325 ± 0.0000 | 0.4486 ± 0.0000 |
| 训练集 5 折分层交叉验证 | 5 | 0.5832 ± 0.0189 | **0.5396 ± 0.0236** |

3 种子标准差为 0：TF-IDF + 逻辑回归（lbfgs）在本数据上是确定性优化，换种子不改变结果。

### 3. 关键运行结果截图（make_screenshot.py）

`outputs/figures/fig4_run_screenshot.png` —— **由脚本从 `outputs/predictions/` 的真实结果文件读取后渲染**，
不是手写数字，改数据重跑本脚本会自动更新。

### 新增脚本一览

| 脚本 | 作用 |
|---|---|
| `step4b_improve.py` | 预训练模型的改进版（统计特征工程 + C 调优） |
| `step8_robustness.py` | 多种子重复 + 5 折交叉验证 |
| `make_screenshot.py` | 渲染关键运行结果截图 |
| `hf_prefetch.py` | 绕开 huggingface_hub 快照落盘 bug |

### 审计结论（2026-09-20 最终）

7 个模型（majority / tfidf_uni / tfidf_uni_bal / tfidf_12 / tfidf_12_bal / st_lr / improved_st）
的 Accuracy、Macro-F1、混淆矩阵，全部用 `predictions.csv` **独立重算比对通过**。

**最终最优模型：`improved_st`，Macro-F1 = 0.4598**

| 类别 | 样本数 | Precision | Recall | F1 |
|---|---|---|---|---|
| Ambivalent | 206 | 0.7793 | 0.5485 | 0.6439 |
| Clear Non-Reply | 23 | 0.2115 | 0.4783 | **0.2933（最难）** |
| Clear Reply | 79 | 0.3784 | 0.5316 | 0.4421 |
| Macro Average | 308 | 0.4564 | 0.5195 | 0.4598 |

### 图表清单

```
outputs/figures/
├── fig1_label_dist.png        图 1  标签分布
├── fig1b_evasion_dist.png     （插在（二）EDA）
├── fig2_len_dist.png          图 2  长度分布
├── fig2b_group_count.png      （插在（二）EDA）
├── fig3_confusion.png         图 3  混淆矩阵
└── fig4_run_screenshot.png    图 4  关键运行结果截图
```

---

## 一·补四：BERT 句对微调已完成（2026-09-20 下午）

### 最终成绩（表 3，按 Macro-F1 降序）

| 模型 | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| **bert_ft（BERT 句对微调）** | **0.6136** | **0.4875** | **0.5612** | **0.4919** |
| improved_st（句向量+统计特征） | 0.5390 | 0.4564 | 0.5195 | 0.4598 |
| tfidf_12_bal | 0.5325 | 0.4439 | 0.4592 | 0.4486 |
| st_lr（冻结句向量） | 0.5260 | 0.4305 | 0.4692 | 0.4325 |
| tfidf_uni_bal | 0.5195 | 0.4063 | 0.4372 | 0.4147 |
| bert_ft_distil（消融） | 0.6039 | 0.4415 | 0.3997 | 0.3949 |
| tfidf_uni | 0.6753 | 0.6010 | 0.3909 | 0.3893 |
| tfidf_12 | 0.6916 | 0.8051 | 0.3912 | 0.3827 |
| majority | 0.6688 | 0.2229 | 0.3333 | 0.2672 |

**最优模型：`bert_ft`（google-bert/bert-base-uncased 句对微调），Macro-F1 = 0.4919**

### 关键结论（写进报告的要点）

**类别级对照——这是全实验最有价值的发现：**

| 模型 | Ambivalent F1 | Clear Non-Reply F1 | Clear Reply F1 | Macro-F1 |
|---|---|---|---|---|
| TF-IDF | 0.6649 | 0.4000 | 0.2809 | 0.4486 |
| 冻结句向量 | 0.6369 | 0.2462 | 0.4145 | 0.4325 |
| 自研改进 | 0.6439 | 0.2933 | 0.4421 | 0.4598 |
| **BERT 微调** | **0.7368** | **0.4324** | 0.3065 | **0.4919** |

- **冻结句向量只是"能力转移"**：Clear Reply F1 +0.134，但 Clear Non-Reply F1 −0.154
- **只有句对微调带来真正的整体提升**，且提升集中在小类：Clear Non-Reply 召回从 34.8% → **69.6%**
- **BERT 微调把决策边界推向少数类**：Clear Reply 精确率反而升到 0.4222（改进模型是 0.3784），但召回降到 0.2405

**distilbert 消融**：同配方下 Macro-F1 仅 0.3949（明显差于 bert-base 的 0.4919），且验证集 F1 逐轮下降（过拟合），说明小容量蒸馏模型吃不下本任务。

### 新增脚本

| 脚本 | 作用 |
|---|---|
| `step9_bert.py` | BERT 句对微调（支持 `--eval-only` 从检查点评估、断点续训） |
| `run_for_screenshot.bat` | 一键跑关键命令并暂停，方便截取真实运行截图 |

### CPU 微调提速 2.4 倍（4 项措施，写报告可作工程亮点）

本机 CPU **只有 AVX2，无 AVX512/bf16/AMX**，半精度加速不可用，只能减少计算量：

1. **长度分桶批处理**：按 token 长度排序分批，同批长度接近，动态 padding 浪费从约 28% 降到约 10%
2. **batch 48~64**（原 32）：提升 CPU 上 GEMM 的线程利用率
3. **一次性预分词**：3448 条仅 1.6 秒，训练循环零重复编码
4. **`OMP_NUM_THREADS` / `MKL_NUM_THREADS` 在 import torch 之前设定**：只在导入后调 `set_num_threads` 不完全生效（实测默认只给 24 线程）

效果：每 epoch 从约 9.4 分钟压到约 4.4 分钟。

### 模型下载位置（遵守项目隔离要求）

```
qevasion_lab/.hf_cache/hub/
├── models--sentence-transformers--all-MiniLM-L6-v2/   90 MB
├── models--distilbert--distilbert-base-uncased/       268 MB
└── models--google-bert--bert-base-uncased/            440 MB
```

**全部落在项目目录内**（`config.py` 设了 `HF_HOME`），未污染 `C:\Users\MSI-NB\.cache\huggingface`。
本机对 HuggingFace 镜像下载实测 **6~8.7 MB/s**，未触发限速。

### 本轮修复的 3 个 bug

1. **模型身份错位**：step5 原以 JSON 的 `model` 字段作模型唯一标识，两个文件该字段相同时会被 `drop_duplicates` **静默丢行**（实测漏掉 `bert_ft_distil`）。已改为以**文件名**为标识。
2. **表 1 幂等性**：重复执行「step2 → step7」会覆盖迁移数据两行。
3. **长训练中断**：加入每轮检查点 + 断点续训 + `--eval-only`。

### 最终审计（`D:\.workbuddy\temp\audit_full.py`）

**111 项检查全部通过**，覆盖：数据层（14 项）、建模层（4 项）、指标层（9 项×8 模型 = 72 项）、汇总表层（10 项）、文档层（5 项）、提交物（5 项）。

指标层对每个模型独立重算 Accuracy / Macro-P/R/F1 / 混淆矩阵 / 类别级 P/R/F1，与 `metrics.json` 逐项比对，全部一致。

### 配套文档

| 文件 | 用途 |
|---|---|
| `..\实验报告填写答案_QEvasion.md` | **逐格可填入的答案**（按报告文档顺序） |
| `..\实验报告撰写手册_QEvasion.pdf` / `.md` | 填写方法指导 + 实测数字 |
| `..\对话问答回避检测与跨场景迁移分析_实验操作手册.docx` | 从零操作步骤 |

---

## 二、怎么跑

**方式一（推荐，双击即可）**：双击 `run_all.bat`，从头跑完整条链路。

**方式二（逐条跑，方便定位问题）**：

```bat
cd /d D:\COURSES\naturallanguage\qevasion_lab
.venv\Scripts\activate
python step1_load.py
python step2_eda.py
python step3_tfidf.py
python step4_pretrained.py
python step5_eval.py
python step6_errors.py
python step7_transfer.py
```

注意：`.venv\Scripts\activate` 每次新开命令行都要执行一次。

---

## 三、环境说明（都装在本目录）

| 项目 | 值 |
|---|---|
| Python | 3.13.14（`.venv`，由托管解释器创建） |
| 已装依赖 | datasets / pandas / scikit-learn / matplotlib / seaborn / pyyaml / tqdm |
| HuggingFace 镜像 | `HF_ENDPOINT=https://hf-mirror.com`（写在 `config.py` 第一行） |
| HuggingFace 缓存 | `.hf_cache\`（也在本目录，不会污染 `C:\Users\...\.cache`） |
| 是否要 GPU | **不需要**，基线 A / B 都能在 CPU 上跑完 |

### 本机有两个坑，已经处理好了，但你要知道

1. **pip 要用官方源**。这台机器的 shell 里有本地代理（`http_proxy=http://127.0.0.1:64527`），走清华镜像会报 `Could not find a version that satisfies the requirement ...`。装包请这样写：
   ```bat
   .venv\Scripts\python.exe -m pip install <包名> --index-url https://pypi.org/simple
   ```
2. **`HF_ENDPOINT` 必须早于 `import datasets` 设置**，因为 datasets 在导入时就把 endpoint 读进内存了。所以它写在 `config.py` 的最前面，所有脚本第一句都 `import config`。

---

## 四、报告怎么填

| 报告位置 | 从哪拿 |
|---|---|
| 标签映射表 | `data\label_map.json`，或 step1 屏幕输出 |
| 数据集版本与日期 | `data\data_version.json` |
| 表 1 | `data\table1_data_stats.csv`（后两行由 step7 补） |
| 表 2 | 打开 `config.py` 逐项抄 |
| 表 3 | `outputs\predictions\table3_overall.csv` |
| 表 4 | `outputs\predictions\table4_best_per_class.csv` |
| 图 1 | `outputs\figures\fig1_label_dist.png` |
| 图 2 | `outputs\figures\fig2_len_dist.png` |
| 图 3 | `outputs\figures\fig3_confusion.png` |
| 表 5 | `outputs\predictions\table5_errors.csv`（**误差类型需人工复核**） |
| 表 7 | `outputs\predictions\table7_transfer.csv`（「主要结论」需自己写） |
| 结论 ≥300 字 | 见手册 Step 8.3 的答题骨架 |

> 模板里没有「表 6」，从表 5 直接跳到表 7，按原编号填即可。

---

## 五、还没装 / 还没做的东西

- **`sentence-transformers`（约 1.5 GB）** 没装 —— 它是基线 B 的依赖，报告说基线 B「必做其一」。装法：
  ```bat
  .venv\Scripts\python.exe -m pip install sentence-transformers --index-url https://pypi.org/simple
  ```
- **数据集还没下载** —— 第一次跑 `step1_load.py` 时才会联网下 QEvasion（走 `hf-mirror.com`）。
- **迁移用的 QNLI** 同样在 `step7_transfer.py` 首次运行时下载。

---

## 六、复现纪律

报告要求「重新启动环境后，从头运行一次完整流程」。复现时：

1. 关掉命令行再重新打开（确保没有残留环境）
2. 删掉 `outputs\` 下的内容（`data\` 可以留着，省一次下载）
3. 跑 `run_all.bat`
4. 两次结果应当**完全一致** —— 如果不一样，第一嫌疑是随机种子没覆盖全：检查 `config.SEED` 是否传给了每个模型的 `random_state`
