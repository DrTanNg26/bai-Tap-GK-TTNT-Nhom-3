@echo off
chcp 65001 > nul
echo =====================================================================
echo CHAY THUC NGHIEM HANG LOAT METAOPT-BENCH - NHOM 3
echo =====================================================================
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main_cli.py --branch all --runs 5 --max-nfe 20000
) else (
    uv run python main_cli.py --branch all --runs 5 --max-nfe 20000
)
echo.
echo Ket qua thong ke da duoc xuat ra thu muc results/
pause
