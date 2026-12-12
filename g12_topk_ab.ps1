# G1.2 old-vs-new sampling A/B (IMPROVEMENT_PLAN.md Priority 4 / G1 item 2).
# Compares stochastic-decode throughput, per-build determinism and output
# divergence between the pre-G1.2 release build (repeated-argmax device
# top-k, capped at 1024) and the new shared-host-core build, plus a
# top_k=4096 capability check on the new build only. One server per
# model x build; every eligible profile runs on it. Same request/env for
# both builds. Follows the g1_determinism.ps1 conventions.
param(
    [string] $ModelsRoot = 'D:\Apps\AI\llama-swap\exllama.rs',
    [string[]] $Models = @('qwen3.8_2', 'qwen3.5_2_4bpw'),
    [string] $OldExe = 'C:\Users\fakez\exllama-ab\exllama-server-v0.15.2-pre-g12.exe',
    [string] $NewExe = "$PSScriptRoot\target\release\exllama-server.exe",
    [int] $Port = 18097,
    [ValidateRange(2, 50)] [int] $Runs = 5,
    [int] $RequestTimeout = 300
)
$ErrorActionPreference = 'Stop'
foreach ($e in @($OldExe, $NewExe)) { if (!(Test-Path $e)) { throw "Executable not found: $e" } }
$flags = 'EXLLAMA_BATCHED_PREFILL', 'EXLLAMA_CUDA_GRAPH', 'EXLLAMA_PACKED_EXACT', 'EXLLAMA_PACKED_INT8', 'EXLLAMA_PACKED_F16', 'EXLLAMA_PACKED_GEMV_CFG', 'EXLLAMA_DISABLE_FUSED', 'EXLLAMA_PACKED_DP4A', 'EXLLAMA_PACKED_FP16_ACTIVATIONS'
$saved = @{}
$logDir = Join-Path $PSScriptRoot ('g12-topk-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$null = New-Item -ItemType Directory -Path $logDir
$rootUrl = "http://127.0.0.1:$Port"
$prompt = 'Write a detailed, step-by-step explanation of how a bicycle works. Cover the frame, gearing, braking, and steering in at least 300 words.'

function New-Body([int] $TopK) {
    $params = @{
        messages        = @(@{ role = 'user'; content = $prompt })
        max_tokens      = 64
        enable_thinking = $false
        temperature     = 0.8
        top_k           = $TopK
        seed            = 42
        logprobs        = $true
        top_logprobs    = 0
    }
    $params | ConvertTo-Json -Depth 5 -Compress
}

function Get-Median([double[]]$values) {
    $s = @($values | Sort-Object)
    $n = $s.Count
    if ($n % 2 -eq 1) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 }
}

function Get-FirstDiff([int[]]$a, [int[]]$b) {
    $n = [Math]::Min($a.Count, $b.Count)
    for ($i = 0; $i -lt $n; $i++) { if ($a[$i] -ne $b[$i]) { return $i } }
    if ($a.Count -ne $b.Count) { return $n }
    return -1
}

# name, top_k, builds that run it (the old parse rejects top_k > 1024).
$profiles = @(
    [PSCustomObject]@{ name = 'k0';    top_k = 0;    builds = @('old', 'new') }
    [PSCustomObject]@{ name = 'k1024'; top_k = 1024; builds = @('old', 'new') }
    [PSCustomObject]@{ name = 'k4096'; top_k = 4096; builds = @('new') }
)

$data = @{}
try {
    foreach ($flag in $flags) {
        $saved[$flag] = [Environment]::GetEnvironmentVariable($flag)
        Remove-Item "Env:$flag" -ErrorAction SilentlyContinue
    }
    # Same eager solo-decode configuration for both builds (as the G1.1 probe).
    $env:EXLLAMA_BATCHED_PREFILL = '0'
    $env:EXLLAMA_CUDA_GRAPH = '0'
    foreach ($model in $Models) {
        $path = Join-Path $ModelsRoot $model
        foreach ($build in 'old', 'new') {
            $exe = if ($build -eq 'old') { $OldExe } else { $NewExe }
            $tagBase = "$model-$build"
            $errLog = Join-Path $logDir "$tagBase.stderr.log"
            $outLog = Join-Path $logDir "$tagBase.stdout.log"
            $proc = Start-Process -FilePath $exe -ArgumentList @('--model', ('"{0}"' -f $path), '--compute', 'gpu', '--gpu-weight-mode', 'packed', '--context-size', '1024', '--host', '127.0.0.1', '--port', $Port) -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
            try {
                $up = $false
                for ($i = 0; $i -lt 300 -and !$proc.HasExited; $i++) {
                    Start-Sleep -Seconds 1
                    try { $up = (Invoke-RestMethod "$rootUrl/health" -TimeoutSec 2).status -eq 'ok' } catch {}
                    if ($up) { break }
                }
                if (!$up) { throw "Server did not start ($build): $errLog" }
                $enabled = Select-String -Path $errLog -SimpleMatch 'packed fp16 activations enabled' -Quiet
                if (!$enabled) { throw "FP16 activations marker missing ($build): $errLog" }
                foreach ($profile in $profiles) {
                    if ($profile.builds -notcontains $build) { continue }
                    $body = New-Body $profile.top_k
                    $key = "$model|$build|$($profile.name)"
                    $rows = @()
                    for ($run = 0; $run -le $Runs; $run++) {
                        $resp = Invoke-WebRequest "$rootUrl/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec $RequestTimeout -UseBasicParsing
                        $jsonPath = Join-Path $logDir "$tagBase-$($profile.name).run$run.json"
                        [IO.File]::WriteAllText($jsonPath, $resp.Content, (New-Object Text.UTF8Encoding($false)))
                        $obj = $resp.Content | ConvertFrom-Json
                        $choice = $obj.choices[0]
                        if (!$choice -or $obj.usage.completion_tokens -ne 64 -or $choice.finish_reason -ne 'length') {
                            throw "Expected 64 tokens and finish_reason=length ($key run$run): $jsonPath"
                        }
                        $text = [string]$choice.message.reasoning_content + "`n" + [string]$choice.message.content
                        $hash = (Get-FileHash -InputStream ([System.IO.MemoryStream]::new([Text.Encoding]::UTF8.GetBytes($text))) -Algorithm SHA256).Hash
                        $done = (Get-Content $errLog -Tail 12 | Select-String '^\[done\]' | Select-Object -Last 1).Line
                        if ($done -notmatch '\(([0-9.]+) tok/s\)') { throw "Missing decode timing ($key run$run): $errLog" }
                        $tokens = @($choice.logprobs.content | ForEach-Object { [int]$_.token_id })
                        if ($run -eq 0) { continue }
                        $row = [PSCustomObject]@{ model = $model; build = $build; profile = $profile.name; run = $run; decode_tps = [double]$Matches[1]; sha256 = $hash; tokens = $tokens }
                        $rows += $row
                        Write-Output "$model $build $($profile.name) run=$run decode=$($row.decode_tps) tok/s sha256=$($hash.Substring(0, 12))"
                    }
                    $data[$key] = $rows
                    $rows | Select-Object model, build, profile, run, decode_tps, sha256 | Export-Csv (Join-Path $logDir 'results.csv') -Append -NoTypeInformation
                }
            } finally {
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                $null = Wait-Process -Id $proc.Id -Timeout 10 -ErrorAction SilentlyContinue
            }
        }
    }
} finally {
    foreach ($flag in $saved.Keys) { [Environment]::SetEnvironmentVariable($flag, $saved[$flag]) }
    # ---- summary ----
    $lines = @()
    $lines += "G1.2 sampling A/B  runs-per-profile=$Runs  no-regression band: new/old median >= 0.98"
    $lines += "old exe: $OldExe ($(Get-Item $OldExe).LastWriteTime)"
    $lines += "new exe: $NewExe ($(Get-Item $NewExe).LastWriteTime)"
    $regressions = @()
    foreach ($model in $Models) {
        foreach ($profile in $profiles) {
            $oldKey = "$model|old|$($profile.name)"
            $newKey = "$model|new|$($profile.name)"
            $hasOld = $data.ContainsKey($oldKey) -and $data[$oldKey].Count -gt 0
            $hasNew = $data.ContainsKey($newKey) -and $data[$newKey].Count -gt 0
            if (!$hasOld -and !$hasNew) { continue }
            $line = "$model $($profile.name):"
            $medOld = $null; $medNew = $null; $oRows = $null; $nRows = $null
            if ($hasOld) {
                $oRows = $data[$oldKey]
                $medOld = Get-Median @($oRows.decode_tps)
                $oShas = @($oRows | Group-Object sha256).Count
                $line += " old med=$([math]::Round($medOld, 2)) tok/s shas=$($oShas.Count)/$($oRows.Count)"
            }
            if ($hasNew) {
                $nRows = $data[$newKey]
                $medNew = Get-Median @($nRows.decode_tps)
                $nShas = @($nRows | Group-Object sha256).Count
                $line += " new med=$([math]::Round($medNew, 2)) tok/s shas=$($nShas.Count)/$($nRows.Count)"
            }
            if ($hasOld -and $hasNew) {
                $ratio = $medNew / $medOld
                if ($ratio -ge 0.98) {
                    $line += " ratio=$([math]::Round($ratio, 3)) NO-REGRESSION"
                } else {
                    $line += " ratio=$([math]::Round($ratio, 3)) REGRESSION"
                    $regressions += "$model/$($profile.name)"
                }
                # Cross-build output comparison. Divergence is expected for
                # top_k/top_p profiles: the device CDF walk order changed
                # from token-id order to sorted order (distribution parity,
                # not token identity). The k0 profile should stay identical.
                $oMajor = ($oRows | Group-Object sha256 | Sort-Object Count -Descending)[0]
                $nMajor = ($nRows | Group-Object sha256 | Sort-Object Count -Descending)[0]
                if ($oMajor.Name -eq $nMajor.Name) {
                    $line += ' outputs=identical'
                } else {
                    $idx = Get-FirstDiff $oMajor.Group[0].tokens $nMajor.Group[0].tokens
                    $line += " outputs=differ first_diff_idx=$idx (expected: CDF order change)"
                }
            }
            $lines += "  $line"
        }
    }
    if ($regressions.Count -gt 0) {
        $lines += "VERDICT: regression flagged: $($regressions -join ', ')"
    } else {
        $lines += 'VERDICT: no throughput regression in any compared profile'
    }
    $summaryPath = Join-Path $logDir 'summary.txt'
    $lines | Set-Content -Path $summaryPath -Encoding UTF8
    Write-Output ($lines -join "`n")
    Write-Output "Logs and results: $logDir"
}