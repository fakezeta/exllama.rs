@echo off
rem G1.1 determinism probe wrapper (see g1_determinism.ps1).
rem Usage: g1_determinism.bat [-Runs 8] [-Arms baseline,fp16,nofused] [-Models qwen3.8_2,qwen3.5_2_4bpw]
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%~dp0g1_determinism.ps1' %* 2>&1 | Tee-Object -FilePath '%~dp0g1_determinism_console.log'"