@echo off
setlocal enabledelayedexpansion
title feather-qwen4 Installer
cd /d "%~dp0"

:: ============================================================================
:: Update REPO_URL with your GitHub username before sharing install.bat:
set "REPO_URL=https://github.com/Devasish261192/feather-qwen4"
:: ============================================================================

set "NO_PAUSE=0"
if /i "%~1"=="--no-pause" set "NO_PAUSE=1"

echo ==================================================
echo  feather-qwen4 Local Installer
echo  Working Folder: %~dp0
echo ==================================================
echo.

:: 1. Check Python 3.10+; if missing, install Python 3.12 via uv
set "PY_EXE="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY_EXE=py -3"
if not defined PY_EXE python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY_EXE=python"

if not defined PY_EXE (
    echo [1/6] Python 3.10+ not found. Checking uv...
    where uv >nul 2>&1
    if errorlevel 1 (
        echo Installing uv...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
    )
    where uv >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Failed to install uv. Please install Python 3.12 or uv manually.
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )
    echo Installing Python 3.12 via uv...
    uv python install 3.12
    if errorlevel 1 (
        echo [ERROR] uv failed to install Python 3.12.
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )
    if not exist "%~dp0.venv\Scripts\python.exe" (
        echo [2/6] Creating .venv with Python 3.12 via uv...
        uv venv "%~dp0.venv" --python 3.12
    )
) else (
    echo [1/6] Python found:
    %PY_EXE% --version
    if not exist "%~dp0.venv\Scripts\python.exe" (
        echo [2/6] Creating .venv...
        %PY_EXE% -m venv "%~dp0.venv"
    ) else (
        echo [2/6] .venv already exists.
    )
)

if not exist "%~dp0.venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment creation failed.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

:: 2. Activate .venv and ensure huggingface_hub is installed
echo [3/6] Activating .venv and checking huggingface_hub...
call "%~dp0.venv\Scripts\activate.bat"
python -c "import huggingface_hub" >nul 2>&1
if errorlevel 1 (
    echo Installing huggingface_hub in .venv...
    python -m pip install -q --upgrade pip huggingface_hub
    if errorlevel 1 (
        echo [ERROR] Failed to install huggingface_hub.
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )
) else (
    echo huggingface_hub is already installed in .venv.
)

:: 3. Check if models\ and harness\ exist, and check Qwen4-35B-A3B-Q4_K_M.gguf
if not exist "%~dp0models" (
    echo [4/6] Creating .\models\ folder...
    mkdir "%~dp0models"
) else (
    echo [4/6] .\models\ folder exists.
)
if not exist "%~dp0harness" (
    echo       Creating .\harness\ folder...
    mkdir "%~dp0harness"
) else (
    echo       .\harness\ folder exists.
)

if exist "%~dp0models\Qwen4-35B-A3B-Q4_K_M.gguf" (
    echo [5/6] Model already present: .\models\Qwen4-35B-A3B-Q4_K_M.gguf ^(skipping Hugging Face download^).
) else (
    if exist "%~dp0HF.txt" (
        for /f "usebackq delims=" %%T in (`python -c "print(open(r'%~dp0HF.txt', encoding='utf-8-sig').read().strip())"`) do set "HF_TOKEN=%%T"
        if defined HF_TOKEN (
            echo Logging in to Hugging Face using HF.txt...
            hf auth login --token "!HF_TOKEN!"
        ) else (
            echo HF.txt is empty. Downloading without token ^(slower HF rate limit^)...
        )
    ) else (
        echo HF.txt not found. Downloading without token ^(slower HF rate limit^)...
    )

    echo [5/6] Downloading Qwen4-35B-A3B-Q4_K_M.gguf ^(~37.3 GB^) into .\models\ ...
    echo       ^(Resumable if interrupted - re-run install.bat to continue.^)
    set "HF_HUB_DISABLE_XET=1"
    hf download bartowski/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_K_M.gguf --local-dir "%~dp0models"
    if errorlevel 1 (
        echo [ERROR] Model download failed or was interrupted. Re-run install.bat to resume.
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )
)

:: 4. Check/pull feather-qwen4 runner and run.bat from GitHub
if exist "%~dp0feather-qwen4\qwen4_v2.exe" if exist "%~dp0run.bat" (
    echo [6/6] feather-qwen4 runner and run.bat are already present locally.
    goto :done
)

echo [6/6] Pulling feather-qwen4 runner and run.bat from GitHub...
set "TMP_ZIP=%~dp0_repo.zip"
set "TMP_DIR=%~dp0_repo_tmp"
if exist "%TMP_DIR%" rmdir /s /q "%TMP_DIR%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri '%REPO_URL%/archive/refs/heads/main.zip' -OutFile '%TMP_ZIP%'; Expand-Archive -Path '%TMP_ZIP%' -DestinationPath '%TMP_DIR%' -Force"
if errorlevel 1 (
    echo [ERROR] Failed to download runner from %REPO_URL%. Check REPO_URL in install.bat.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

if not exist "%~dp0feather-qwen4" mkdir "%~dp0feather-qwen4"
for /d %%D in ("%TMP_DIR%\*") do (
    if exist "%%D\feather-qwen4" xcopy "%%D\feather-qwen4\*" "%~dp0feather-qwen4\" /E /Y /Q >nul
    if exist "%%D\run.bat" copy /Y "%%D\run.bat" "%~dp0run.bat" >nul
)
del /q "%TMP_ZIP%" >nul 2>&1
rmdir /s /q "%TMP_DIR%" >nul 2>&1

:done
echo.
echo ==================================================
echo  Setup Complete!
echo  Double-click run.bat to start Qwen4.
echo ==================================================
if "%NO_PAUSE%"=="0" pause
