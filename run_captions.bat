@echo off
rem Caption dataset: merge -> remove benchmark images and split -> romanize (BTLIT on the GPU).
rem Each step stops the run if it fails. Logs in data\captions\logs\.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist data\captions\logs mkdir data\captions\logs

echo [1/5] merge caption datasets
.venv\Scripts\python scripts\captions\build_captions.py > data\captions\logs\1_build.log 2>&1
if errorlevel 1 goto fail

echo [2/5] remove benchmark images, split, draw 100K train
.venv\Scripts\python scripts\captions\make_caption_splits.py > data\captions\logs\2_splits.log 2>&1
if errorlevel 1 goto fail

echo [3/5] rule-based forms
.venv\Scripts\python scripts\captions\romanize_captions.py forms > data\captions\logs\3_forms.log 2>&1
if errorlevel 1 goto fail

echo [4/5] BTLIT on the GPU (the long step; re-running resumes)
.venv\Scripts\python scripts\captions\romanize_captions.py btlit > data\captions\logs\4_btlit.log 2>&1
if errorlevel 1 goto fail

echo [5/5] faithfulness check, form assignment, word alignment
.venv\Scripts\python scripts\captions\romanize_captions.py assemble > data\captions\logs\5_assemble.log 2>&1
if errorlevel 1 goto fail

echo ALL DONE. See data\captions\final\rom_report.md
goto end
:fail
echo FAILED. See the last log in data\captions\logs\
:end
pause
