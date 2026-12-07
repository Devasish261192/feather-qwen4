@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /arch:AVX2 /openmp /W3 /Fe:qwen4_v2.exe qwen4_v2.c
