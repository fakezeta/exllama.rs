@echo off
rem G1.4 CPU batched-concurrency remeasure on the GPU host (i5-12600).
rem Usage: g14_cpu_ab.bat auto|scalar   (3 runs each; appends to g14_cpu_ab.log)
rem Run synchronously over SSH - the detached tree is killed on session close.
cd /d C:\Users\fakez\exllama-ab\src-tree
set "MSVC=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin"
set "PATH=%MSVC%\Hostx64\x64;C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;%PATH%"
set "EXLLAMA_BENCH_MODEL=D:\Apps\AI\llama-swap\exllama.rs\qwen3.5_08"
set "EXLLAMA_BENCH_THREADS=4"
set "EXLLAMA_BENCH_TOKENS=16"
set "MODE=%~1"
if "%MODE%"=="auto" if exist g14_cpu_ab.log del g14_cpu_ab.log
if "%MODE%"=="auto" set "EXLLAMA_BENCH_COMPUTE=auto"
if "%MODE%"=="scalar" set "EXLLAMA_BENCH_COMPUTE=scalar"
call :run
call :run
call :run
echo G14_CHUNK_DONE %MODE% >> g14_cpu_ab.log
exit /b 0
:run
echo === RUN %EXLLAMA_BENCH_COMPUTE% %DATE% %TIME% >> g14_cpu_ab.log
cargo test --release --features gpu-cuda bench_two_request_overlap -- --ignored --nocapture >> g14_cpu_ab.log 2>&1
exit /b 0