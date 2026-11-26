@echo off
chcp 65001 > nul
echo =====================================================================
echo KHOI DONG GIAO DIEN WEB DEMO METAOPT-BENCH (STREAMLIT) - NHOM 3
echo =====================================================================
echo.
echo Dang mo Web Dashboard tren trinh duyet (http://localhost:8501)...
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run app.py
) else (
    uv run streamlit run app.py
)
pause
