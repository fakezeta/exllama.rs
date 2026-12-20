#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$SourceTree = 'C:\Users\fakez\exllama-ab\src-tree',
    [string]$Artifacts = 'C:\Users\fakez\exllama-ab\baseline-repeatability-sm80',
    [int]$Repeats = 3,
    [int[]]$PromptIndices = @(1, 2),
    [switch]$ReplayHistory,
    [switch]$Trace,
    [switch]$PackedExact,
    [switch]$LogGemmTune,
    [int]$StageLayer = 0,
    [int]$GemvCfg = -1,
    [int]$ProbeGemmGrid = 0,
    [int]$FixedGemmGrid = 0
)

$ErrorActionPreference = 'Stop'
if ($Repeats -lt 1 -or $Repeats -gt 16) { throw 'Repeats must be in 1..16' }
if ($PromptIndices.Count -eq 0 -or ($PromptIndices | Where-Object { $_ -lt 1 -or $_ -gt 2 })) {
    throw 'PromptIndices must contain only 1 and/or 2'
}
if (Get-ChildItem -Path $Artifacts -Filter 'probe-p*-r*.json' -ErrorAction SilentlyContinue) {
    throw 'Probe output already exists; choose a fresh artifacts directory'
}
Push-Location $SourceTree
Start-Transcript -Path (Join-Path $Artifacts 'probe-run.log') -Force | Out-Null
try {
    Get-ChildItem Env: | Where-Object Name -Match '^(MATCHED|EXLLAMA)_' |
        ForEach-Object { Remove-Item -Path "Env:$($_.Name)" -ErrorAction SilentlyContinue }
    $msvc = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64'
    $rust = 'C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin'
    $cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin'
    $env:PATH = "$msvc;$rust;$cuda;" + $env:PATH
    $env:RUSTC = Join-Path $rust 'rustc.exe'
    $env:G5A_MODEL_2B = 'D:\Apps\AI\llama-swap\exllama.rs\qwen3.5_2_4bpw'
    $env:G5A_MODEL_27B = 'D:\Apps\AI\llama-swap\exllama.rs\qwen3.8_27B_3bpw'
    $env:EXLLAMA_BASELINE_MODEL = $env:G5A_MODEL_27B
    $env:EXLLAMA_BATCHED_PREFILL = '1'
    $env:EXLLAMA_CUDA_GRAPH = '0'
    $env:EXLLAMA_PACKED_FP16_ACTIVATIONS = '1'
    if ($PackedExact) { $env:EXLLAMA_PACKED_EXACT = '1' }
    if ($GemvCfg -ge 0) {
        if ($GemvCfg -gt 1) { throw 'GemvCfg must be 0 or 1' }
        $env:EXLLAMA_PACKED_GEMV_CFG = [string]$GemvCfg
    }
    $env:MATCHED_PROBE_REPLAY = if ($ReplayHistory) { '1' } else { '0' }
    $env:MATCHED_PROBE_TRACE = if ($Trace) { '1' } else { '0' }
    if ($LogGemmTune) { $env:MATCHED_PROBE_GEMM_TUNE_LOG = '1' }
    if ($ProbeGemmGrid -ne 0 -and $FixedGemmGrid -ne 0) { throw 'Choose one grid override' }
    if ($ProbeGemmGrid -ne 0) {
        if ($ProbeGemmGrid -ne 32 -and $ProbeGemmGrid -ne 36) { throw 'ProbeGemmGrid must be 32 or 36' }
        $env:MATCHED_PROBE_GEMM_GRID = [string]$ProbeGemmGrid
    }
    if ($FixedGemmGrid -ne 0) {
        if ($FixedGemmGrid -ne 32 -and $FixedGemmGrid -ne 36) { throw 'FixedGemmGrid must be 32 or 36' }
        $env:EXLLAMA_GEMM_5120X1024_GRID = [string]$FixedGemmGrid
    }
    $env:MATCHED_STAGE_LAYER = [string]$StageLayer
    $env:MATCHED_SERVING_JSON = Join-Path $Artifacts 'probe-input.json'
    $python = 'C:\Users\fakez\exllama-ab\venv\Scripts\python.exe'

    foreach ($promptIndex in $PromptIndices) {
        $target = if ($promptIndex -eq 1) { 70 } else { 29 }
        for ($repeat = 0; $repeat -lt $Repeats; $repeat++) {
            $env:MATCHED_PROMPT_INDEX = [string]$promptIndex
            $env:MATCHED_SERVING_RESULT_INDEX = [string]$promptIndex
            $env:MATCHED_PROBE_TARGET = [string]$target
            $env:MATCHED_SERVING_PROBE_OUTPUT = Join-Path $Artifacts "probe-p$promptIndex-r$repeat.json"
            Write-Output "START prompt=$promptIndex target=$target repeat=$repeat"
            $cargoLog = Join-Path $Artifacts "probe-p$promptIndex-r$repeat-cargo.log"
            # Windows PowerShell 5 treats redirected native stderr as an
            # error record; Cargo writes ordinary progress and warnings there.
            $previousPreference = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                & cargo test --release --features gpu-cuda cuda_real_serving_divergence_probe -- --ignored --test-threads=1 --no-capture > $cargoLog 2>&1
                $cargoExitCode = $LASTEXITCODE
            }
            finally { $ErrorActionPreference = $previousPreference }
            if ($cargoExitCode -ne 0) { throw "Probe failed with exit code $cargoExitCode; see $cargoLog" }
            if (-not (Test-Path $env:MATCHED_SERVING_PROBE_OUTPUT)) {
                throw "Probe exited successfully but did not produce $($env:MATCHED_SERVING_PROBE_OUTPUT)"
            }
            Write-Output "FINISH prompt=$promptIndex target=$target repeat=$repeat"
        }
    }
    & $python tests\qwen35_compare_repeat_probes.py $Artifacts
    if ($LASTEXITCODE -ne 0) { throw "Probe comparison failed with exit code $LASTEXITCODE" }
    Write-Output "ARTIFACTS=$Artifacts"
}
finally {
    Stop-Transcript | Out-Null
    Pop-Location
}
