#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$SourceTree = 'C:\Users\fakez\exllama-ab\src-tree',
    [string]$Output = 'C:\Users\fakez\exllama-ab\baseline-repeatability-sm80',
    [int]$Repeats = 8,
    [string]$ExpectedServerSha256 = '5cdbcc65d4ce4c3faa200c9732441b11aba7d77ecf0eb1a09ac9c4044c721fa0'
)

$ErrorActionPreference = 'Stop'
if ($Repeats -lt 1 -or $Repeats -gt 32) { throw 'Repeats must be in 1..32' }
Push-Location $SourceTree
New-Item -ItemType Directory -Force -Path $Output | Out-Null
if (Get-ChildItem -Path $Output -Filter '27B-baseline-*.json' -ErrorAction SilentlyContinue) {
    throw "Output already contains baseline JSON; choose a fresh Output directory"
}
Start-Transcript -Path (Join-Path $Output 'run.log') -Force | Out-Null
try {
    # This is a controlled checked-in-baseline run, not an experimental A/B.
    Get-ChildItem Env: | Where-Object Name -Match '^(MATCHED|EXLLAMA)_' |
        ForEach-Object { Remove-Item -Path "Env:$($_.Name)" -ErrorAction SilentlyContinue }
    $msvc = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64'
    $rust = 'C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin'
    $cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin'
    $env:PATH = "$msvc;$rust;$cuda;" + $env:PATH
    $env:RUSTC = Join-Path $rust 'rustc.exe'

    $server = Join-Path $SourceTree 'target\release\exllama-server.exe'
    $actual = (Get-FileHash $server -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Output "NORMAL_SERVER_SHA256=$actual"
    if ($ExpectedServerSha256 -and $actual -ne $ExpectedServerSha256.ToLowerInvariant()) {
        throw "Normal server is not the expected restored build: $actual"
    }

    # Rebuild the test executable from the restored PTX and run one real CUDA
    # parity check before starting the serving repeats.
    & cmd /c run_cuda_one.bat cuda_exllamav3_gemv_matches_host_reference
    if ($LASTEXITCODE -ne 0) { throw "CUDA GEMV check failed with exit code $LASTEXITCODE" }

    $env:G5A_MODEL_2B = 'D:\Apps\AI\llama-swap\exllama.rs\qwen3.5_2_4bpw'
    $env:G5A_MODEL_27B = 'D:\Apps\AI\llama-swap\exllama.rs\qwen3.8_27B_3bpw'
    $env:MATCHED_MODELS = '27B'
    $env:MATCHED_BASELINE_ONLY = '1'
    $env:MATCHED_REPEATS = [string]$Repeats
    $env:MATCHED_REQUEST_REPEATS = '1'
    $env:MATCHED_PROMPTS = '0,1,2'
    $env:MATCHED_TOKENS = '128'
    $env:MATCHED_RUST_ACTIVATIONS = '1'
    $env:MATCHED_TOP_LOGPROBS = '5'
    $env:MATCHED_OUTPUT = $Output
    $python = 'C:\Users\fakez\exllama-ab\venv\Scripts\python.exe'
    & $python -u tests\qwen35_import_serving_ab.py
    if ($LASTEXITCODE -ne 0) { throw "Serving repeat harness failed with exit code $LASTEXITCODE" }
    & $python tests\qwen35_repeatability_summary.py $Output 3
    if ($LASTEXITCODE -ne 0) { throw "Repeat summary failed with exit code $LASTEXITCODE" }
    Write-Output "ARTIFACTS=$Output"
}
finally {
    Stop-Transcript | Out-Null
    Pop-Location
}
