@echo off
chcp 65001 >nul

set PYTHONUTF8=1
set VXM_BACKEND=pytorch
set NEURITE_BACKEND=pytorch
if not defined VXM_BATCH_SIZE set VXM_BATCH_SIZE=32
if not defined VXM_NUM_WORKERS set VXM_NUM_WORKERS=0
if not defined VXM_LOAD_TO_MEMORY set VXM_LOAD_TO_MEMORY=1
if not defined VXM_PIN_MEMORY set VXM_PIN_MEMORY=1
if not defined VXM_PERSISTENT_WORKERS set VXM_PERSISTENT_WORKERS=0
if not defined VXM_PREFETCH_FACTOR set VXM_PREFETCH_FACTOR=2
if not defined VXM_USE_AMP set VXM_USE_AMP=1
if not defined VXM_RESUME_TRAINING set VXM_RESUME_TRAINING=1
if not defined VXM_CUDNN_BENCHMARK set VXM_CUDNN_BENCHMARK=0
if not defined VXM_DISABLE_TQDM set VXM_DISABLE_TQDM=0
if not defined VXM_PHASE_CACHE_MODE set VXM_PHASE_CACHE_MODE=shift

cd /d "%~dp0"

if not defined PYTHON_EXE set PYTHON_EXE=python

echo ========================================
echo VoxelMorph Training
echo ========================================
echo Project: %CD%
echo Python : %PYTHON_EXE%
echo.

"%PYTHON_EXE%" -X utf8 src\train.py
exit /b %ERRORLEVEL%
