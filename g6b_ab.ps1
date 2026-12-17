$ErrorActionPreference = "Continue"
Set-Location C:\Users\fakez\exllama-ab\src-tree
$env:PATH = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64;" + $env:PATH
$env:RUSTC = "C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin\rustc.exe"

# 1. New compact-recurrent CUDA fixtures, serial.
cargo test --release --features gpu-cuda cuda_ -- --test-threads=1 2>&1 | Tee-Object g6b_fixtures.log

# 2. Recurrent-dtype decode A/B on the packed 2B checkpoint.
$model = "D:\Apps\AI\llama-swap\exllama.rs\qwen3.5_2_4bpw"
foreach ($dtype in @("fp32", "fp16")) {
    $exe = ".\target\release\exllama-server.exe"
    $args = @("--model", $model, "--gpu-weight-mode", "packed", "--recurrent-state-dtype", $dtype,
              "--context-size", "1024", "--instances", "1", "--max-tokens", "64", "--port", "8091")
    $proc = Start-Process -FilePath $exe -ArgumentList $args -PassThru -RedirectStandardError "g6b_$dtype.err"
    Start-Sleep -Seconds 6
    $body = '{"messages":[{"role":"user","content":"Count from one to forty, then write a two-sentence story about a lighthouse."}],"max_tokens":64,"temperature":0,"seed":42}'
    Invoke-RestMethod -Uri http://127.0.0.1:8091/v1/chat/completions -Method Post -ContentType "application/json" -Body $body |
        ConvertTo-Json -Depth 6 | Out-File "g6b_$dtype.json"
    Stop-Process -Id $proc.Id -Force
    Start-Sleep -Seconds 2
}
Write-Output "G6B_AB_DONE"
