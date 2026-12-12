# G1.1 determinism probe (IMPROVEMENT_PLAN.md Priority 4 / G1 item 1).
# Sends the same greedy chat request repeatedly on the eager packed decode
# path and records per-run output SHA, token IDs and top logprobs, so the
# recorded FP32-baseline SHA variability can be located and root-caused.
# Follows the packed_fp16_ab.ps1 conventions (eager flags, health wait,
# [done] timing parse). Arms:
#   baseline = EXLLAMA_PACKED_FP16_ACTIVATIONS=0 (the recorded variable arm)
#   fp16     = EXLLAMA_PACKED_FP16_ACTIVATIONS=1 (recorded 6/6 stable control)
#   nofused  = baseline + EXLLAMA_DISABLE_FUSED=1 (fused-reduction suspect;
#              opt-in: the 2026-12-12 probe hung its warmup request on packed
#              CUDA, see diag_nofused)
param(
    [string] $ModelsRoot = 'D:\Apps\AI\llama-swap\exllama.rs',
    [string[]] $Models = @('qwen3.8_2', 'qwen3.5_2_4bpw'),
    [string] $Exe = "$PSScriptRoot\target\release\exllama-server.exe",
    [int] $Port = 18095,
    [ValidateRange(2, 50)] [int] $Runs = 8,
    [int] $RequestTimeout = 180,
    [ValidateSet('baseline', 'fp16', 'nofused')] [string[]] $Arms = @('baseline', 'fp16')
)
$ErrorActionPreference = 'Stop'
if (!(Test-Path $Exe)) { throw "Server executable not found: $Exe" }
$flags = 'EXLLAMA_BATCHED_PREFILL', 'EXLLAMA_CUDA_GRAPH', 'EXLLAMA_PACKED_EXACT', 'EXLLAMA_PACKED_INT8', 'EXLLAMA_PACKED_F16', 'EXLLAMA_PACKED_GEMV_CFG', 'EXLLAMA_DISABLE_FUSED', 'EXLLAMA_PACKED_DP4A', 'EXLLAMA_PACKED_FP16_ACTIVATIONS'
$saved = @{}
$logDir = Join-Path $PSScriptRoot ('g1-determinism-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$null = New-Item -ItemType Directory -Path $logDir
$rootUrl = "http://127.0.0.1:$Port"
# Same prompt/params as the recorded packed_fp16_ab A/B, plus logprobs.
$params = @{
    messages = @(@{ role = 'user'; content = 'Write a detailed, step-by-step explanation of how a bicycle works. Cover the frame, gearing, braking, and steering in at least 300 words.' })
    max_tokens = 64
    enable_thinking = $false
    temperature = 0.0
    seed = 42
    logprobs = $true
    top_logprobs = 3
}
$body = $params | ConvertTo-Json -Depth 5 -Compress

function Get-FirstDiff([int[]]$a, [int[]]$b) {
    $n = [Math]::Min($a.Count, $b.Count)
    for ($i = 0; $i -lt $n; $i++) { if ($a[$i] -ne $b[$i]) { return $i } }
    if ($a.Count -ne $b.Count) { return $n }
    return -1
}

try {
    foreach ($flag in $flags) {
        $saved[$flag] = [Environment]::GetEnvironmentVariable($flag)
        Remove-Item "Env:$flag" -ErrorAction SilentlyContinue
    }
    # Reproduce the eager A/B path, independent of server defaults.
    $env:EXLLAMA_BATCHED_PREFILL = '0'
    $env:EXLLAMA_CUDA_GRAPH = '0'
    foreach ($model in $Models) {
        $path = Join-Path $ModelsRoot $model
        foreach ($arm in $Arms) {
            # Arm-specific vars are presence/value sensitive; reset per arm.
            foreach ($f in 'EXLLAMA_PACKED_FP16_ACTIVATIONS', 'EXLLAMA_DISABLE_FUSED') {
                Remove-Item "Env:$f" -ErrorAction SilentlyContinue
            }
            switch ($arm) {
                'baseline' { $env:EXLLAMA_PACKED_FP16_ACTIVATIONS = '0' }
                'fp16'     { $env:EXLLAMA_PACKED_FP16_ACTIVATIONS = '1' }
                'nofused'  { $env:EXLLAMA_PACKED_FP16_ACTIVATIONS = '0'; $env:EXLLAMA_DISABLE_FUSED = '1' }
            }
            $errLog = Join-Path $logDir "$model-$arm.stderr.log"
            $outLog = Join-Path $logDir "$model-$arm.stdout.log"
            $proc = $null
            $rows = @()
            try {
                $proc = Start-Process -FilePath $Exe -ArgumentList @('--model', ('"{0}"' -f $path), '--compute', 'gpu', '--gpu-weight-mode', 'packed', '--context-size', '1024', '--host', '127.0.0.1', '--port', $Port) -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
                $up = $false
                for ($i = 0; $i -lt 300 -and !$proc.HasExited; $i++) {
                    Start-Sleep -Seconds 1
                    try { $up = (Invoke-RestMethod "$rootUrl/health" -TimeoutSec 2).status -eq 'ok' } catch {}
                    if ($up) { break }
                }
                if (!$up) { throw "Server did not start: $errLog" }
                $enabled = Select-String -Path $errLog -SimpleMatch 'packed fp16 activations enabled' -Quiet
                if ($enabled -ne ($arm -eq 'fp16')) { throw "Wrong activation mode for arm $arm : $errLog" }
                # Run 0 warms up the server. Record runs 1..Runs.
                for ($run = 0; $run -le $Runs; $run++) {
                    $resp = Invoke-WebRequest "$rootUrl/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec $RequestTimeout -UseBasicParsing
                    $jsonPath = Join-Path $logDir "$model-$arm.run$run.json"
                    [IO.File]::WriteAllText($jsonPath, $resp.Content, (New-Object Text.UTF8Encoding($false)))
                    $obj = $resp.Content | ConvertFrom-Json
                    $choice = $obj.choices[0]
                    if (!$choice -or $obj.usage.completion_tokens -ne 64 -or $choice.finish_reason -ne 'length') {
                        throw "Expected 64 generated tokens and finish_reason=length: $jsonPath"
                    }
                    $text = [string]$choice.message.reasoning_content + "`n" + [string]$choice.message.content
                    $hash = (Get-FileHash -InputStream ([System.IO.MemoryStream]::new([Text.Encoding]::UTF8.GetBytes($text))) -Algorithm SHA256).Hash
                    $done = (Get-Content $errLog -Tail 12 | Select-String '^\[done\]' | Select-Object -Last 1).Line
                    if ($done -notmatch '\(([0-9.]+) tok/s\)') { throw "Missing decode timing: $errLog" }
                    $tokens = @($choice.logprobs.content | ForEach-Object { [int]$_.token_id })
                    if ($run -eq 0) { continue }
                    $row = [PSCustomObject]@{ model = $model; arm = $arm; run = $run; decode_tps = $Matches[1]; sha256 = $hash; tokens = $tokens }
                    $rows += $row
                    Write-Output "$model $arm run=$run decode=$($row.decode_tps) tok/s sha256=$($hash.Substring(0, 12))"
                }
                # Per-arm summary: SHA groups and first-divergence detail vs the majority.
                # @() keeps .Count = group count even when every run shares one SHA
                # (a scalar GroupInfo's .Count would report the group size instead).
                $groups = @($rows | Group-Object sha256 | Sort-Object Count -Descending)
                $major = $groups[0]
                $majorJson = Get-Content (Join-Path $logDir "$model-$arm.run$($major.Group[0].run).json") -Raw | ConvertFrom-Json
                $majorTokens = @($majorJson.choices[0].logprobs.content | ForEach-Object { [int]$_.token_id })
                $lines = @()
                $lines += "model=$model arm=$arm timed_runs=$Runs distinct_shas=$($groups.Count) majority=$($major.Count)/$($Runs)"
                foreach ($g in ($groups | Select-Object -Skip 1)) {
                    foreach ($r in $g.Group) {
                        $idx = Get-FirstDiff $majorTokens $r.tokens
                        $oj = Get-Content (Join-Path $logDir "$model-$arm.run$($r.run).json") -Raw | ConvertFrom-Json
                        $mc = $majorJson.choices[0].logprobs.content
                        $oc = $oj.choices[0].logprobs.content
                        if ($idx -ge 0 -and $idx -lt 64) {
                            $mAt = $mc[$idx]; $oAt = $oc[$idx]
                            $gapM = [math]::Round($mAt.top_logprobs[0].logprob - $mAt.top_logprobs[1].logprob, 4)
                            $gapO = [math]::Round($oAt.top_logprobs[0].logprob - $oAt.top_logprobs[1].logprob, 4)
                            $detail = "first_diff_idx=$idx majority(tok=$($mAt.token_id),lp=$([math]::Round($mAt.logprob, 4)),gap=$gapM) outlier(tok=$($oAt.token_id),lp=$([math]::Round($oAt.logprob, 4)),gap=$gapO)"
                        } else {
                            $detail = "first_diff_idx=$idx (prefix/length mismatch)"
                        }
                        $lines += "run=$($r.run) sha256=$($g.Name.Substring(0, 12)) $detail"
                    }
                }
                $analysisPath = Join-Path $logDir "$model-$arm.analysis.txt"
                $lines | Set-Content -Path $analysisPath -Encoding UTF8
                $rows | Select-Object model, arm, run, decode_tps, sha256 | Export-Csv (Join-Path $logDir 'results.csv') -Append -NoTypeInformation
                Write-Output ($lines -join "`n")
                Write-Output "Analysis: $analysisPath"
            } catch {
                # A failed arm (e.g. the hung fused-disabled path) must not
                # abort the remaining models/arms of the sweep.
                $errText = $_.Exception.Message
                Write-Output "ARM-FAILED model=$model arm=$arm : $errText"
                $failLines = @("model=$model arm=$arm timed_runs=$Runs ARM-FAILED $errText")
                if ($rows.Count -gt 0) {
                    foreach ($r in $rows) { $failLines += "run=$($r.run) sha256=$($r.sha256.Substring(0, 12))" }
                    $rows | Select-Object model, arm, run, decode_tps, sha256 | Export-Csv (Join-Path $logDir 'results.csv') -Append -NoTypeInformation
                }
                $failLines | Set-Content -Path (Join-Path $logDir "$model-$arm.analysis.txt") -Encoding UTF8
            } finally {
                if ($proc) {
                    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                    $null = Wait-Process -Id $proc.Id -Timeout 10 -ErrorAction SilentlyContinue
                }
            }
        }
    }
} finally {
    foreach ($flag in $saved.Keys) { [Environment]::SetEnvironmentVariable($flag, $saved[$flag]) }
    Write-Output "Logs and results: $logDir"
}