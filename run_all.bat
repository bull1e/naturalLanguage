@echo off
setlocal
REM Run the complete QEvasion + QNLI transfer + data efficiency pipeline.
REM Usage: set PYTHON_EXE=C:\path\python.exe && run_all.bat
cd /d "%~dp0"
if defined PYTHON_EXE (
  set "PY=%PYTHON_EXE%"
) else (
  set "PY=python"
)

"%PY%" --version || goto :err

echo ==== step1: download + field check + snapshot ====
"%PY%" step1_load.py || goto :err
echo ==== step2: EDA (table1, fig1, fig2) ====
"%PY%" step2_eda.py || goto :err
echo ==== step3: baseline A (TF-IDF + LR) ====
"%PY%" step3_tfidf.py || goto :err
echo ==== step4: baseline B (pretrained embeddings) ====
"%PY%" step4_pretrained.py || goto :err
echo ==== step4b: sentence embeddings + statistical features ====
"%PY%" step4b_improve.py || goto :err
echo ==== step9: group-aware BERT pair fine-tuning ====
"%PY%" step9_bert.py || goto :err
echo ==== step5: summary + confusion matrix ====
"%PY%" step5_eval.py || goto :err
echo ==== step6: error analysis ====
"%PY%" step6_errors.py || goto :err
echo ==== step7: transfer to QNLI (ablation + mapping sensitivity) ====
"%PY%" step7_transfer.py || goto :err
echo ==== step8: group-aware CV, sensitivity, bootstrap ====
"%PY%" step8_robustness.py || goto :err
echo ==== step10: QNLI data efficiency (10%% / 30%% / 100%%) ====
"%PY%" step10_data_efficiency.py || goto :err

echo.
echo ALL DONE. Check data\, outputs\figures\ and outputs\predictions\.
exit /b 0

:err
echo.
echo [FAILED] pipeline stopped. Read the error above.
exit /b 1
