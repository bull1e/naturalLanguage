@echo off
REM ============================================================
REM  run_for_screenshot.bat
REM  用途：把关键实验命令跑一遍并停在终端，方便你截"关键运行结果截图"
REM  用法：双击本文件 -> 等它跑完停在 "请截图" -> 按 Win+Shift+S 截图
REM  截图建议：从 "=== 表 3 模型总体性能 ===" 开始截，到 "最佳模型 = ..." 结束
REM  （更省事的做法：直接截本窗口最后 30 行左右，包含各模型 Macro-F1）
REM ============================================================
cd /d "%~dp0"
chcp 65001 >nul
set PY=.venv\Scripts\python.exe

if not exist "%PY%" (
  echo [错误] 找不到虚拟环境 %PY%
  pause
  exit /b 1
)

echo ============================================================
echo   QEvasion 关键运行结果复核
echo   时间：%date% %time%
echo ============================================================
echo.
echo ---- [1/5] 基线 A：TF-IDF 四个配置 ----
"%PY%" step3_tfidf.py
echo.
echo ---- [2/5] 基线 B 改进版：句向量 + 统计特征 ----
"%PY%" step4b_improve.py
echo.
echo ---- [3/5] BERT 句对微调（CPU，约需十几分钟；若已跑过可跳过）----
if exist "outputs\predictions\bert_ft.metrics.json" (
  echo   检测到已有 bert_ft 结果，跳过训练，直接显示其指标：
  "%PY%" -c "import json;m=json.load(open(r'outputs/predictions/bert_ft.metrics.json',encoding='utf-8'));print('  bert_ft: Accuracy=%s Macro-F1=%s'%(m['accuracy'],m['macro_f1']))"
) else (
  "%PY%" step9_bert.py --model google-bert/bert-base-uncased --tag bert_ft --max-len 256 --batch 48 --epochs 4 --lr 2e-5 --wd 0.05 --patience 2
)
echo.
echo ---- [4/5] 汇总：表3 / 表4 / 混淆矩阵 ----
"%PY%" step5_eval.py
echo.
echo ---- [5/5] 迁移实验：表7 ----
"%PY%" step7_transfer.py

echo.
echo ============================================================
echo   跑完了！现在按 Win+Shift+S 截图。
echo   建议截取范围：上方 "表 3 模型总体性能" 到 "最佳模型 = ..." 这一段。
echo   截完把图插入报告的「关键图表与运行截图」区域，编号为 图4。
echo ============================================================
pause
