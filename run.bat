@echo off
setlocal
chcp 65001 >nul
title feather-qwen4 Runner

set "ENGINE=%~dp0feather-qwen4\qwen4_v2.exe"
set "MODEL=%~dp0models\Qwen4-35B-A3B-Q4_K_M.gguf"

if not exist "%ENGINE%" (
    echo [ERROR] Engine not found: "%ENGINE%"
    echo Run install.bat first to pull the feather-qwen4 runner.
    pause
    exit /b 1
)

if not exist "%MODEL%" (
    echo [ERROR] Model file not found: "%MODEL%"
    echo Run install.bat first to download Qwen4-35B-A3B-Q4_K_M.gguf into .\models\
    pause
    exit /b 1
)

:: Allow direct CLI arguments (e.g. run.bat --prompt "Hello" --max-tokens 64)
if not "%~1"=="" (
    "%ENGINE%" --model "%MODEL%" %*
    exit /b %ERRORLEVEL%
)

echo ==================================================
echo  feather-qwen4 (Qwen4 35B-A3B Q4_K_M)
echo ==================================================
set "USER_PROMPT="
set /p USER_PROMPT="Enter prompt [default=What is the capital of France?]: "
if "%USER_PROMPT%"=="" set "USER_PROMPT=What is the capital of France?"

set "TOKENS="
set /p TOKENS="Max tokens [default=64]: "
if "%TOKENS%"=="" set "TOKENS=64"

echo.
"%ENGINE%" --model "%MODEL%" --prompt "%USER_PROMPT%" --max-tokens %TOKENS%

echo.
pause
