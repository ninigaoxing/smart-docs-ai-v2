@echo off
setlocal
pushd "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Project Python is missing. See README.md for virtual environment setup.
    popd
    exit /b 1
)

set "SMARTDOCS_LLM_URL=http://127.0.0.1:11434/v1/chat/completions"
set "SMARTDOCS_LLM_MODEL=qwen2.5:1.5b"
set "SMARTDOCS_LLM_API_KEY="
set "SMARTDOCS_DEMO_PORT=8002"
if not "%~1"=="" set "SMARTDOCS_DEMO_PORT=%~1"

".venv\Scripts\python.exe" -B -X utf8 run_demo.py --port "%SMARTDOCS_DEMO_PORT%"
set "SMARTDOCS_DEMO_EXIT=%ERRORLEVEL%"
popd
exit /b %SMARTDOCS_DEMO_EXIT%
