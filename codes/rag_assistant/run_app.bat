@echo off
REM Starts the CFPB RAG app with Anaconda's Python (which has all the packages).
REM Start LM Studio's server first if you want the local model to write answers.
cd /d "%~dp0"
echo Starting app... then open http://127.0.0.1:7860
"C:\Users\yusuf\anaconda3\python.exe" app.py
pause
