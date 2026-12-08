@echo off
REM Run the whole QEvasion experiment pipeline from scratch.
REM Usage: double-click this file, or run it from cmd.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe

if not exist "%PY%" (
  echo [ERROR] venv not found. Expected: %PY%
  exit /b 1
)

echo ==== step1: download + field check + snapshot ====
"%PY%" step1_load.py || goto :err
echo ==== step2: EDA (table1, fig1, fig2) ====
"%PY%" step2_eda.py || goto :err
echo ==== step3: baseline A (TF-IDF + LR) ====
"%PY%" step3_tfidf.py || goto :err
echo ==== step4: baseline B (pretrained embeddings) ====
"%PY%" step4_pretrained.py || echo [SKIP] baseline B not available
echo ==== step5: summary + confusion matrix ====
"%PY%" step5_eval.py || goto :err
echo ==== step6: error analysis ====
"%PY%" step6_errors.py || goto :err
echo ==== step7: transfer to QNLI ====
"%PY%" step7_transfer.py || goto :err

echo.
echo ALL DONE. Check the outputs\ folder.
exit /b 0

:err
echo.
echo [FAILED] pipeline stopped. Read the error above.
exit /b 1
