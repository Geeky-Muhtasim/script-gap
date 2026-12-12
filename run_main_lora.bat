@echo off
rem MAIN EXPERIMENT, LoRA track (this PC): mentor's methodology on all 100K captions, Qwen3-VL-8B.
rem Step 1 once, then Step 2 = L_rm + alpha * L_align (sentence level), K ablation + alpha 0 + late control.
rem beta (Bangla preservation) is OFF: it is not part of the methodology.
rem About 1.5 to 2 days. Start the .bat again after any interruption: finished runs are skipped and an
rem unfinished run resumes from its last checkpoint. Most important runs first; a failure is logged and the rest continues.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist runs\logs mkdir runs\logs
rem Images come from the packed 448-px copy (make_portable_dataset.py): the same data as on Hugging Face,
rem far faster to read than the full-size originals.
set T=.venv\Scripts\python scripts\train\adapter_train.py --model qwen3vl_8b --tune lora --n 0 --bs 4 --accum 2 --data-root data\captions\portable --workers 4
set M=runs\main_lora_q3vl8b
set F=runs\logs\main_lora_failures.txt

if exist %M%_bn\summary.json (echo Step 1 already done) else (
echo [1/9] Step 1: Bangla model, layers 0-1 + projection
%T% --stage bn --layers 0-1 --out %M%_bn > runs\logs\main_lora_bn.log 2>&1
if errorlevel 1 (echo Step 1 failed >> %F% & goto end)
)
call :run 2 K2_sent  "--layers 0-1 --align sent --alpha 1"
call :run 3 K2_none  "--layers 0-1 --align none"
call :run 4 K9_sent  "--layers 0-8 --align sent --alpha 1"
call :run 5 K9_none  "--layers 0-8 --align none"
call :run 6 K4_sent  "--layers 0-3 --align sent --alpha 1"
call :run 7 K14_sent "--layers 0-13 --align sent --alpha 1"
call :run 8 late_sent "--layers 24-25 --align sent --alpha 1"

echo [9/9] downstream check: the RQ1 benchmark set (5,497 items; base predictions reused from RQ1)
.venv\Scripts\python scripts\eval\downstream_eval.py --set rq1 --runs base %M%_bn %M%_K2_sent %M%_K2_none %M%_K9_sent %M%_K9_none %M%_K4_sent %M%_K14_sent %M%_late_sent > runs\logs\main_lora_downstream.log 2>&1
if errorlevel 1 echo downstream failed >> %F%
echo DONE. Report: results\downstream_rq1\report.md   Failures (if any): %F%
goto end

:run
if exist %M%_%2\summary.json (echo [%1/9] %2 already done & goto :eof)
echo [%1/9] Step 2: %2
%T% --stage rom %~3 --bn-run %M%_bn --out %M%_%2 > runs\logs\main_lora_%2.log 2>&1
if errorlevel 1 echo %2 failed >> %F%
goto :eof

:end
pause
