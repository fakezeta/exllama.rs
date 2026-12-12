@echo off
rem G1.2 old-vs-new sampling A/B wrapper (see g12_topk_ab.ps1).
rem Usage: g12_topk_ab.bat [-Runs 5] [-Models qwen3.8_2,qwen3.5_2_4bpw]
rem Run build.bat first so target\release\exllama-server.exe is the new build.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%~dp0g12_topk_ab.ps1' %* 2>&1 | Tee-Object -FilePath '%~dp0g12_topk_ab_console.log'"