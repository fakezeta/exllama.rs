# A/B benchmark for the CUDA-graph decode path.
# Usage:  ... graph_ab.ps1 -Model <dir> -Port <p> -Mode <graph|baseline> [-MaxTokens 64] [-WeightMode f16|packed]
# NOTE: 27B checkpoints need -WeightMode packed (f16 cannot fit 27B on a 16 GB card).
param(
    [Parameter(Mandatory)] [string] $Model,
    [Parameter(Mandatory)] [int] $Port,
    [Parameter(Mandatory)] [ValidateSet("graph","baseline")] [string] $Mode,
    [int] $MaxTokens = 64,
    [string] $WeightMode = "f16"
)
$ErrorActionPreference = "Stop"
$Model = $Model.Trim([char[]]@('"', "'"))
$Root = $PSScriptRoot
$exe = "$Root\target\release\exllama-server.exe"
$log = "$Root\graph_ab_server.log"
$errLog = "$Root\graph_ab_server.err.log"
$resultsFile = "$Root\graph_ab_results.csv"
if (Test-Path $log) { Remove-Item $log -Force }
if (Test-Path $errLog) { Remove-Item $errLog -Force }
# Compare graph and eager with the same activation precision.
$savedGraph = $env:EXLLAMA_CUDA_GRAPH
$savedFp16 = $env:EXLLAMA_PACKED_FP16_ACTIVATIONS
try {
    $env:EXLLAMA_PACKED_FP16_ACTIVATIONS = "0"
    $env:EXLLAMA_CUDA_GRAPH = if ($Mode -eq "graph") { "1" } else { "0" }
    $proc = Start-Process -FilePath $exe -ArgumentList @("--model", $Model, "--tokenizer", "$Model\tokenizer.json", "--context-size", "4096", "--port", "$Port", "--max-tokens", "$MaxTokens", "--compute", "gpu", "--gpu-weight-mode", $WeightMode) -RedirectStandardOutput $log -RedirectStandardError $errLog -PassThru
} finally {
    [Environment]::SetEnvironmentVariable('EXLLAMA_CUDA_GRAPH', $savedGraph)
    [Environment]::SetEnvironmentVariable('EXLLAMA_PACKED_FP16_ACTIVATIONS', $savedFp16)
}
$up = $false
try {
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 5
        try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3; if ($h.status -eq "ok") { $up = $true; break } } catch {}
    }
    if (-not $up) {
        "HEALTH_FAILED - see $errLog"
        Get-Content $errLog -Tail 20
        return
    }
    $prompt = "The quick brown fox jumps over the lazy dog. " * 120
    $body = "{`"messages`":[{`"role`":`"user`",`"content`":`"$prompt`"}],`"max_tokens`":$MaxTokens,`"temperature`":0.0,`"seed`":42}"
    $start = Get-Date
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 900
    $elapsed = ((Get-Date) - $start).TotalSeconds
    $text = $resp.choices[0].message.content
    $sha = (Get-FileHash -InputStream ([System.IO.MemoryStream]::new([System.Text.Encoding]::UTF8.GetBytes($text))) -Algorithm SHA256).Hash
    $decodeLine = (Get-Content $errLog | Select-String -Pattern "^\[decode\]" | Select-Object -Last 1).Line
    $captureLine = (Get-Content $errLog | Select-String -Pattern "CUDA graph captured" | Select-Object -Last 1).Line
    $failLine = (Get-Content $errLog | Select-String -Pattern "CUDA graph capture (aborted|failed)" | Select-Object -Last 1).Line
    $status = if ($captureLine) { "CAPTURED" } elseif ($failLine) { "CAPTURE_FAILED_CHECK_LOG" } else { "NOT_CAPTURED_CHECK_LOG" }

    "=== $Mode  model=$($Model) elapsed=$([math]::Round($elapsed,1))s ==="
    "completion_chars=$($text.Length)"
    "sha256=$sha"
    if ($decodeLine) { "decode=$decodeLine" }
    if ($captureLine) { "capture=CAPTURED" } elseif ($failLine) { "capture=CAPTURE_FAILED" } else { "capture=NOT_CAPTURED" }

    $row = "{0},{1},{2},{3},{4},{5},{6},{7},{8}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Mode, (Split-Path $Model -Leaf), $WeightMode, [math]::Round($elapsed,1), $text.Length, $sha, $status, ($decodeLine -replace ',', ';')
    if (-not (Test-Path $resultsFile)) {
        Set-Content $resultsFile "timestamp,mode,model,weight_mode,elapsed_s,completion_chars,sha256,status,decode"
    }
    Add-Content $resultsFile $row
    "logged -> $resultsFile"
}
finally {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    $null = Wait-Process -Id $proc.Id -Timeout 10 -ErrorAction SilentlyContinue
}
