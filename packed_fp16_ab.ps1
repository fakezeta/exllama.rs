# Paired eager packed decode benchmark; defaults to the two 2B checkpoints.
param(
    [string] $ModelsRoot = 'D:\Apps\AI\llama-swap\exllama.rs',
    [string[]] $Models = @('qwen3.8_2', 'qwen3.5_2_4bpw'),
    [string] $Exe = "$PSScriptRoot\target\release\exllama-server.exe",
    [int] $Port = 18094,
    [ValidateRange(1, 10)] [int] $Runs = 3,
    [switch] $Fp16First
)
$ErrorActionPreference = 'Stop'
$flags = 'EXLLAMA_BATCHED_PREFILL', 'EXLLAMA_CUDA_GRAPH', 'EXLLAMA_PACKED_EXACT', 'EXLLAMA_PACKED_INT8', 'EXLLAMA_PACKED_F16', 'EXLLAMA_PACKED_GEMV_CFG', 'EXLLAMA_DISABLE_FUSED', 'EXLLAMA_PACKED_DP4A', 'EXLLAMA_PACKED_FP16_ACTIVATIONS'
$saved = @{}
$logDir = Join-Path $PSScriptRoot ('packed-fp16-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$null = New-Item -ItemType Directory -Path $logDir
$rootUrl = "http://127.0.0.1:$Port"
$params = @{
    messages = @(@{ role = 'user'; content = 'Write a detailed, step-by-step explanation of how a bicycle works. Cover the frame, gearing, braking, and steering in at least 300 words.' })
    max_tokens = 64
    enable_thinking = $false
    temperature = 0.0
    seed = 42
}
$body = $params | ConvertTo-Json -Depth 5 -Compress
try {
    foreach ($flag in $flags) {
        $saved[$flag] = [Environment]::GetEnvironmentVariable($flag)
        Remove-Item "Env:$flag" -ErrorAction SilentlyContinue
    }
    # Reproduce the original eager A/B, independently of server defaults.
    $env:EXLLAMA_BATCHED_PREFILL = '0'
    $env:EXLLAMA_CUDA_GRAPH = '0'
    $modes = if ($Fp16First) { 'fp16', 'baseline' } else { 'baseline', 'fp16' }
    foreach ($model in $Models) {
        $path = Join-Path $ModelsRoot $model
        foreach ($mode in $modes) {
            if ($mode -eq 'fp16') { $env:EXLLAMA_PACKED_FP16_ACTIVATIONS = '1' }
            else { $env:EXLLAMA_PACKED_FP16_ACTIVATIONS = '0' }
            $errLog = Join-Path $logDir "$model-$mode.stderr.log"
            $outLog = Join-Path $logDir "$model-$mode.stdout.log"
            $proc = Start-Process -FilePath $Exe -ArgumentList @('--model', ('"{0}"' -f $path), '--compute', 'gpu', '--gpu-weight-mode', 'packed', '--context-size', '1024', '--host', '127.0.0.1', '--port', $Port) -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
            try {
                $up = $false
                for ($i = 0; $i -lt 300 -and !$proc.HasExited; $i++) {
                    Start-Sleep -Seconds 1
                    try { $up = (Invoke-RestMethod "$rootUrl/health" -TimeoutSec 2).status -eq 'ok' } catch {}
                    if ($up) { break }
                }
                if (!$up) { throw "Server did not start: $errLog" }
                $enabled = Select-String -Path $errLog -SimpleMatch 'packed fp16 activations enabled' -Quiet
                if ($enabled -ne ($mode -eq 'fp16')) { throw "Wrong activation mode: $errLog" }
                # Run 0 warms up the server. Keep all logs, but measure runs 1..Runs.
                for ($run = 0; $run -le $Runs; $run++) {
                    $resp = Invoke-RestMethod "$rootUrl/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 180
                    $choice = $resp.choices[0]
                    if (!$choice -or $resp.usage.completion_tokens -ne 64 -or $choice.finish_reason -ne 'length') {
                        throw "Expected 64 generated tokens and finish_reason=length: $errLog"
                    }
                    $text = [string]$choice.message.reasoning_content + "`n" + [string]$choice.message.content
                    $hash = (Get-FileHash -InputStream ([System.IO.MemoryStream]::new([Text.Encoding]::UTF8.GetBytes($text))) -Algorithm SHA256).Hash
                    $done = (Get-Content $errLog -Tail 12 | Select-String '^\[done\]' | Select-Object -Last 1).Line
                    if ($done -notmatch '\(([0-9.]+) tok/s\)') { throw "Missing decode timing: $errLog" }
                    if ($run -eq 0) { continue }
                    $row = [PSCustomObject]@{ model = $model; mode = $mode; run = $run; decode_tps = $Matches[1]; sha256 = $hash }
                    $row | Export-Csv (Join-Path $logDir 'results.csv') -Append -NoTypeInformation
                    Write-Output "$model $mode run=$run decode=$($row.decode_tps) tok/s sha256=$hash"
                }
            } finally {
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                $null = Wait-Process -Id $proc.Id -Timeout 10 -ErrorAction SilentlyContinue
            }
        }
    }
} finally {
    foreach ($flag in $saved.Keys) { [Environment]::SetEnvironmentVariable($flag, $saved[$flag]) }
    Write-Output "Logs and results: $logDir"
}
