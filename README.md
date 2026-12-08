# 回答清晰度分类的跨场景迁移与数据效率分析

本仓库为深圳大学《自然语言处理》期末大作业《回答清晰度分类的跨场景迁移与数据效率分析》的完整可复现代码与实验结果，基于 **QEvasion**（政治访谈回答清晰度分类）与 **QNLI**（GLUE 文本对迁移任务）。

---

## 一、目录结构

```text
.
├── config.py                    # 全局路径、随机种子（SEED=42）、数据集固定 revision 与超参数
├── common.py                    # 统一字段适配器（build_frame / to_record）、LabelMap、分组哈希与评估出口
├── step1_load.py                # 下载 QEvasion 数据并保存本地快照
├── step2_eda.py                 # 探索性分析、缺失/重复/冲突标签与泄漏审计
├── step3_tfidf.py               # 多数类基线 + TF-IDF & 逻辑回归 4 组配置
├── step4_pretrained.py          # 冻结 MiniLM（all-MiniLM-L6-v2）句向量基线
├── step4b_improve.py            # MiniLM 句向量 + 10 维统计特征 + 按回答分组 5 折 CV 调优 C
├── step5_eval.py                # 汇总总体表、最佳模型类别级表与混淆矩阵图
├── step6_errors.py              # BERT 句对微调错例分析（5 条典型样本）
├── step7_transfer.py            # QNLI 跨场景迁移、3 种映射敏感性检验与 2×2 消融
├── step8_robustness.py          # 多种子、按完整回答分组 5 折 CV 与冲突标签敏感性检验
├── step9_bert.py                # bert-base-uncased 句对微调（256 token、头尾截断、分组验证）
├── step10_data_efficiency.py    # 大作业扩展：QNLI 10% / 30% / 100% 数据效率学习曲线
├── run_all.bat                  # 流水线批处理脚本
├── requirements.txt             # Python 依赖列表
├── data/                        # QEvasion 数据快照、标签映射与数据审计结果
└── outputs/
    ├── figures/                 # 分布图、混淆矩阵图（fig3_confusion.png 等）
    └── predictions/             # 全部模型的逐样本预测、metrics.json、per_class.csv 与汇总表
        └── data_efficiency/     # 10% / 30% / 100% 数据效率结果与学习曲线图
```

---

## 二、核心实验结果（与期末报告完全对齐）

### 1. 原任务 QEvasion（固定测试集 308 条）

| 模型 | Accuracy | Macro-P | Macro-R | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| 多数类基线（Majority） | 0.6688 | 0.2229 | 0.3333 | 0.2672 |
| TF-IDF + LR（uni+bigram, balanced） | 0.5325 | 0.4439 | 0.4592 | 0.4486 |
| MiniLM 冻结句向量 + LR | 0.5260 | 0.4305 | 0.4692 | 0.4325 |
| MiniLM + 10 维统计特征（`C=0.3`） | 0.5617 | 0.4822 | 0.5618 | 0.4868 |
| **BERT 句对微调（`bert-base-uncased`）** | **0.5779** | **0.5212** | **0.5955** | **0.5440** |

* 最佳模型 `bert_ft` 协议：`max_len=256`（头尾截断）、`batch=48`、`epochs=4`、`lr=2e-5`、`weight_decay=0.05`、`class_weight=balanced`，验证集按完整回答 SHA-256 做 10 折 `StratifiedGroupKFold` 取首折，仅按验证集 Macro-F1 选检查点。
* 混淆矩阵：`[[123, 14, 69], [7, 16, 0], [35, 5, 39]]`（308 条中错例 130 条，其中 `Ambivalent` 与 `Clear Reply` 互相混淆 104 条，占 80.0%）。

### 2. 跨场景迁移 QNLI（`validation` 5,463 条）

| 实验设置 | Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| 原方法基线（QEvasion 最佳 BERT 模型） | 0.5779 | 0.5440 |
| 迁移数据基线（QNLI 从头训练，unigram + 无权重） | 0.6172 | 0.6172 |
| 直接迁移（QEvasion TF-IDF+LR 直接套用，Clear Non-Reply → not_entailment） | 0.4858 | 0.4472 |
| 适配后训练（换 QNLI 适配器 + uni+bigram + balanced） | 0.6013 | 0.5885 |

* 三种映射方向敏感性检验（`transfer_direct_mapping_sensitivity.csv`）：`Clear Non-Reply` (`0.4472`)、`Clear Reply` (`0.4681`)、`Ambivalent` (`0.5115`) 均接近随机水平。
* 四格消融（`qnli_factorial_ablation.csv`）：`unigram+None` (`0.6172`) > `unigram+balanced` (`0.6148`) > `uni+bigram+None` (`0.5925`) > `uni+bigram+balanced` (`0.5885`)。

### 3. 数据效率扩展实验（`step10_data_efficiency.py`）

| 配置 | 标注比例 | 训练样本数 | Accuracy | Macro-F1 | entailment F1 | not_entailment F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 10% | 10,475 | 0.5750 | 0.5746 | 0.5627 | 0.5865 |
| `baseline` | 30% | 31,423 | 0.5891 | 0.5885 | 0.5733 | 0.6037 |
| `baseline` | 100% | 104,743 | 0.6172 | 0.6172 | 0.6133 | 0.6211 |
| `adapted` | 10% | 10,475 | 0.5806 | 0.5781 | 0.5455 | 0.6107 |
| `adapted` | 30% | 31,423 | 0.5859 | 0.5800 | 0.5301 | 0.6299 |
| `adapted` | 100% | 104,743 | 0.6013 | 0.5885 | 0.5160 | 0.6611 |

---

## 三、复现方法

```bash
pip install -r requirements.txt
python step1_load.py
python step2_eda.py
python step3_tfidf.py
python step4_pretrained.py
python step4b_improve.py
python step9_bert.py
python step5_eval.py
python step6_errors.py
python step7_transfer.py
python step8_robustness.py
python step10_data_efficiency.py
```

所有随机种子统一固定为 `SEED = 42`。大体积环境与缓存目录（`.venv/`、`.hf_cache/`、`outputs/cache/`、`__pycache__/`）不纳入版本控制。
