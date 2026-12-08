# 大作业代码与结果同步说明

本仓库对应期末大作业《回答清晰度分类的跨场景迁移与数据效率分析》，已与最终提交版报告的**修订版实验协议、指标、消融及 5 条误判样本完全同步**。

## 关键对照校验

- **原任务最佳（`bert_ft`）**：Accuracy `0.5779` / Macro-F1 `0.5440`（`bert-base-uncased`，256 token 头尾截断，batch 48，4 epochs，lr 2e-5，weight_decay 0.05，按完整回答分组验证）
- **句向量改进（`improved_st`）**：Accuracy `0.5617` / Macro-F1 `0.4868`（1546 维，5 折分组 CV 选 `C=0.3`）
- **跨场景迁移（`step7_transfer.py`）**：包含直接迁移、3 种映射敏感性检验与 2×2 四格消融（`qnli_factorial_ablation.csv`）
- **数据效率扩展（`step10_data_efficiency.py`）**：10% / 30% / 100% 三档结果与学习曲线见 `outputs/predictions/data_efficiency/`
- **典型误判样本（`table5_errors.csv`）**：对应修订版 BERT 错例（加拿大皮带扣、伯南克×2、黑客 Gary McKinnon、哈马斯）
