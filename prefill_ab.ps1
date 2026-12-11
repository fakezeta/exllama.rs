# Matched long-prompt GPU prefill A/B (one warmup plus measured requests per mode).
param(
    [string] $ModelsRoot = 'D:\Apps\AI\llama-swap\exllama.rs',
    [string[]] $Models = @('qwen3.8_27B_3bpw'),
    [ValidateSet('packed', 'f16')] [string] $GpuWeightMode = 'packed',
    [string] $Exe = "$PSScriptRoot\target\release\exllama-server.exe",
    [string] $PromptPath,
    [int] $Port = 18096,
    [ValidateRange(1, 10)] [int] $Runs = 3,
    [ValidateRange(512, 32768)] [int] $ContextSize = 2048,
    [switch] $BatchFirst,
    [switch] $FlashAttention,
    [switch] $FlashLinearAttention,
    [switch] $CaptureLogprobs
)
$ErrorActionPreference = 'Stop'
if ($FlashAttention -and $FlashLinearAttention) { throw 'Select only one attention kernel comparison' }
$matchedKernel = $FlashAttention -or $FlashLinearAttention
$flags = 'EXLLAMA_FLASH_ATTN', 'EXLLAMA_FLASH_LINEAR_ATTN', 'EXLLAMA_BATCHED_PREFILL', 'EXLLAMA_PACKED_BATCHED_PREFILL', 'EXLLAMA_CUDA_GRAPH', 'EXLLAMA_PACKED_EXACT', 'EXLLAMA_PACKED_INT8', 'EXLLAMA_PACKED_F16', 'EXLLAMA_PACKED_GEMV_CFG', 'EXLLAMA_DISABLE_FUSED', 'EXLLAMA_PACKED_DP4A', 'EXLLAMA_PACKED_FP16_ACTIVATIONS'
$saved = @{}
$prefix = if ($FlashLinearAttention) { 'flash-linear-attn-ab-' } elseif ($FlashAttention) { 'flash-attn-ab-' } else { 'prefill-ab-' }
$logDir = Join-Path $PSScriptRoot ($prefix + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$null = New-Item -ItemType Directory -Path $logDir
$rootUrl = "http://127.0.0.1:$Port"
# Windows PowerShell may serialize Get-Content's extra properties instead of
# a bare string when the result is nested in ConvertTo-Json.
$prompt = if ($PromptPath) {
    [IO.File]::ReadAllText((Resolve-Path -LiteralPath $PromptPath).Path, [Text.Encoding]::UTF8)
} else {
    $paragraph = 'A bicycle transmits power from the pedals through a chain to the rear wheel. Changing gears adjusts the ratio between pedal rotation and wheel rotation. Brakes convert kinetic energy into heat, while tire pressure changes the contact patch. The frame, fork, steering geometry and rider position all affect stability, especially when climbing or carrying a load.'
    ((1..19 | ForEach-Object { "Observation ${_}: $paragraph" }) -join "`n") + "`nSummarize these observations in a practical maintenance guide."
}
$request = @{
    messages = @(@{ role = 'user'; content = $prompt })
    max_tokens = 32
    enable_thinking = $false
    temperature = 0.0
    seed = 42
}
if ($CaptureLogprobs) {
    $request.logprobs = $true
    $request.top_logprobs = 3
}
$body = $request | ConvertTo-Json -Depth 5 -Compress
[IO.File]::WriteAllText((Join-Path $logDir 'request.json'), $body)
function Get-Median([double[]] $Values) {
    $sorted = @($Values | Sort-Object)
    $middle = [int][Math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2 -eq 1) { return $sorted[$middle] }
    return ($sorted[$middle - 1] + $sorted[$middle]) / 2
}
try {
    foreach ($flag in $flags) {
        $saved[$flag] = [Environment]::GetEnvironmentVariable($flag)
        Remove-Item "Env:$flag" -ErrorAction SilentlyContinue
    }
    # Hold the decode lane fixed to reproduce the original prefill-only A/B.
    $env:EXLLAMA_CUDA_GRAPH = '0'
    $env:EXLLAMA_PACKED_FP16_ACTIVATIONS = '0'
    # Preserve the original recurrence in unrelated prefill comparisons.
    $env:EXLLAMA_FLASH_LINEAR_ATTN = '0'
    $modes = if ($matchedKernel) {
        $smi = (Get-Command nvidia-smi.exe).Source
        & $smi --id=0 --query-gpu=name,driver_version,memory.total --format=csv |
            Set-Content (Join-Path $logDir 'gpu.csv')
        $optimized = if ($FlashLinearAttention) { 'fla' } else { 'fa2' }
        if ($BatchFirst) { $optimized, 'reference' } else { 'reference', $optimized }
    } elseif ($BatchFirst) { 'batched', 'eager' } else { 'eager', 'batched' }
    foreach ($model in $Models) {
        $path = Join-Path $ModelsRoot $model
        $reference = $null
        foreach ($mode in $modes) {
            if ($FlashAttention) {
                # Both arms use the same batched projections and eager decode.
                if ($mode -eq 'reference') { $env:EXLLAMA_FLASH_ATTN = '0' }
                else { Remove-Item Env:EXLLAMA_FLASH_ATTN -ErrorAction SilentlyContinue }
            } elseif ($FlashLinearAttention) {
                # Leave FA2 and projection batching enabled in both arms.
                if ($mode -eq 'fla') { Remove-Item Env:EXLLAMA_FLASH_LINEAR_ATTN -ErrorAction SilentlyContinue }
                else { $env:EXLLAMA_FLASH_LINEAR_ATTN = '0' }
            } elseif ($mode -eq 'batched') {
                Remove-Item Env:EXLLAMA_BATCHED_PREFILL -ErrorAction SilentlyContinue
            } else {
                $env:EXLLAMA_BATCHED_PREFILL = '0'
            }
            $sampler = $null
            $vramLog = Join-Path $logDir "$model-$mode.vram.csv"
            $idleMiB = $null
            $measured = @()
            $errLog = Join-Path $logDir "$model-$mode.stderr.log"
            $outLog = Join-Path $logDir "$model-$mode.stdout.log"
            $proc = Start-Process -FilePath $Exe -ArgumentList @('--model', ('"{0}"' -f $path), '--compute', 'gpu', '--gpu-weight-mode', $GpuWeightMode, '--context-size', $ContextSize, '--host', '127.0.0.1', '--port', $Port) -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
            try {
                $up = $false
                for ($i = 0; $i -lt 300 -and !$proc.HasExited; $i++) {
                    Start-Sleep -Seconds 1
                    try { $up = (Invoke-RestMethod "$rootUrl/health" -TimeoutSec 2).status -eq 'ok' } catch {}
                    if ($up) { break }
                }
                if (!$up) { throw "Server did not start: $errLog" }
                $enabled = Select-String -Path $errLog -SimpleMatch 'packed batched prefill enabled' -Quiet
                if ($enabled -ne ($GpuWeightMode -eq 'packed' -and ($matchedKernel -or $mode -eq 'batched'))) {
                    throw "Unexpected packed prefill mode: $errLog"
                }
                if (!(Select-String -Path $errLog -SimpleMatch 'device-resident forward active' -Quiet)) {
                    throw "GPU forward not confirmed: $errLog"
                }
                for ($run = 0; $run -le $Runs; $run++) {
                    $resp = Invoke-RestMethod "$rootUrl/v1/chat/completions" -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 300
                    if ($CaptureLogprobs) {
                        $resp | ConvertTo-Json -Depth 20 | Set-Content -Encoding UTF8 (Join-Path $logDir "$model-$mode-$run.response.json")
                    }
                    $choice = $resp.choices[0]
                    $promptTokens = $resp.usage.prompt_tokens
                    $generated = $resp.usage.completion_tokens
                    if (!$choice -or $promptTokens -lt 512 -or $generated -lt 1 -or $promptTokens + 32 -gt $ContextSize) {
                        throw "Expected at least 512 prompt tokens and room to generate 32 tokens: $errLog"
                    }
                    $text = [string]$choice.message.reasoning_content + "`n" + [string]$choice.message.content
                    $stream = [IO.MemoryStream]::new([Text.Encoding]::UTF8.GetBytes($text))
                    try { $hash = (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash } finally { $stream.Dispose() }
                    $tail = Get-Content $errLog -Tail 16
                    $prefill = ($tail | Select-String '^\[prompt\]' | Select-Object -Last 1).Line
                    if ($prefill -notmatch "^\[prompt\] $promptTokens/$promptTokens tokens\s+\(([0-9.]+) tok/s\)") { throw "Missing final prefill timing: $errLog" }
                    $prefillTps = $Matches[1]
                    $done = ($tail | Select-String '^\[done\]' | Select-Object -Last 1).Line
                    if ($done -notmatch '\(([0-9.]+) tok/s\)') { throw "Missing decode timing: $errLog" }
                    $decodeTps = $Matches[1]
                    if ($run -eq 0) {
                        if ($matchedKernel) {
                            $marker = if ($FlashLinearAttention) { 'Flash Linear Attention prefill active' } else { 'FlashAttention 2 prefill active' }
                            $active = Select-String -Path $errLog -SimpleMatch $marker -Quiet
                            if ($active -ne ($mode -eq $optimized)) { throw "Unexpected attention backend: $errLog" }
                            $idle = (& $smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | Out-String).Trim()
                            if ($LASTEXITCODE -ne 0 -or $idle -notmatch '^\d+$') { throw 'Cannot sample warm idle VRAM' }
                            $idleMiB = [int]$idle
                            $sampler = Start-Process $smi -ArgumentList @('--id=0', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-lms', '50') -PassThru -RedirectStandardOutput $vramLog -RedirectStandardError "$vramLog.stderr.log"
                            Start-Sleep -Milliseconds 150
                        }
                        continue
                    }
                    $key = "$promptTokens/$generated/$($choice.finish_reason)/$hash"
                    if ($null -eq $reference) { $reference = $key }
                    $row = [PSCustomObject]@{ model = $model; weights = $GpuWeightMode; mode = $mode; run = $run; prompt_tokens = $promptTokens; completion_tokens = $generated; prefill_tps = $prefillTps; decode_tps = $decodeTps; sha256 = $hash; parity = ($key -eq $reference) }
                    $row | Export-Csv (Join-Path $logDir 'results.csv') -Append -NoTypeInformation
                    $measured += $row
                    Write-Output "$model $mode run=$run prefill=$prefillTps tok/s decode=$decodeTps tok/s parity=$($row.parity) sha256=$hash"
                }
            } finally {
                if ($sampler -and !$sampler.HasExited) { Stop-Process -Id $sampler.Id -Force; $sampler.WaitForExit() }
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                $null = Wait-Process -Id $proc.Id -Timeout 10 -ErrorAction SilentlyContinue
            }
            if ($matchedKernel) {
                $memory = @(Get-Content $vramLog | ForEach-Object { if ($_ -match '^\s*(\d+)\s*$') { [int]$Matches[1] } })
                if (!$memory.Count) { throw "No GPU memory samples: $vramLog" }
                $summary = [PSCustomObject]@{
                    model = $model; weights = $GpuWeightMode; mode = $mode
                    median_prefill_tps = Get-Median $measured.prefill_tps
                    median_decode_tps = Get-Median $measured.decode_tps
                    warm_idle_board_mib = $idleMiB
                    peak_sampled_board_mib = ($memory | Measure-Object -Maximum).Maximum
                    memory_samples = $memory.Count
                }
                $summary | Export-Csv (Join-Path $logDir 'summary.csv') -Append -NoTypeInformation
                Write-Output "$model $mode median prefill=$($summary.median_prefill_tps) tok/s decode=$($summary.median_decode_tps) tok/s; board VRAM idle=$idleMiB MiB sampled peak=$($summary.peak_sampled_board_mib) MiB (50 ms)"
            }
        }
    }
    if (Import-Csv (Join-Path $logDir 'results.csv') | Where-Object { $_.parity -eq 'False' }) {
        throw 'Greedy A/B parity failed (see results.csv)'
    }
} finally {
    foreach ($flag in $saved.Keys) { [Environment]::SetEnvironmentVariable($flag, $saved[$flag]) }
    Write-Output "Logs and results: $logDir"
}
