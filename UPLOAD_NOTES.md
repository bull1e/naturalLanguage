# 大作业代码与结果说明

本仓库对应期末大作业《回答清晰度分类的跨场景迁移与数据效率分析》，基于 QEvasion 数据集与 QNLI 迁移任务。

## 目录结构

```
├── common.py                  统一字段适配器、标签映射、评估出口
├── config.py                  路径、随机种子、超参数
├── step1_load.py              下载数据 + 存快照
├── step2_eda.py               探索性分析（表 1）
├── step3_tfidf.py             TF-IDF + 逻辑回归基线
├── step4_pretrained.py        MiniLM 冻结句向量
├── step4b_improve.py          句向量 + 统计特征
├── step5_eval.py              汇总表 3 / 表 4
├── step6_errors.py            误判分析（表 5）
├── step7_transfer.py          QNLI 跨场景迁移（表 7）
├── step8_robustness.py        多种子 / 5 折交叉验证
├── step9_bert.py              BERT 句对微调
├── step10_data_efficiency.py  大作业扩展：10%/30%/100% 数据效率实验
├── run_all.bat                从头运行流水线
├── requirements.txt           依赖
├── data/                      数据快照与标签映射（5 个文件）
└── outputs/
    ├── predictions/           各模型逐样本预测、metrics.json、per_class.csv
    └── figures/               实验图
```

## 复现

```bash
pip install -r requirements.txt
python step1_load.py
python step2_eda.py
...
python step9_bert.py
python step10_data_efficiency.py
```

Windows 下可直接运行 `run_all.bat`（需按本机 Python 路径修改脚本首行）。所有随机种子固定为 42。

## 结果对照

- 原任务最佳：BERT 句对微调 Accuracy 0.5779 / Macro-F1 0.5440
- 迁移：直接复用 0.4858 / 0.4472，适配后训练 0.6013 / 0.5885
- 数据效率扩展：10% / 30% / 100% 三档结果见 `outputs/predictions/data_efficiency/table_data_efficiency.csv`

## 未上传内容

以下几类文件体积大且与复现无关，未纳入仓库：`.venv/`（虚拟环境）、`.hf_cache/`（数据集与模型缓存）、`outputs/cache/`（训练中间权重）、`__pycache__/`。
