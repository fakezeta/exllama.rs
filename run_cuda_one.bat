@echo off
set PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64;%PATH%
set RUSTC=C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin\rustc.exe
cd /d C:\Users\fakez\exllama-ab\src-tree
cargo test --release --features gpu-cuda %* -- --test-threads=1 --no-capture
