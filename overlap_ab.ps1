# Two-request overlap A/B for the concurrent threadpool dispatch.
# Usage:  powershell -File overlap_ab.ps1 -Model <dir> -Port <p> [-MaxTokens 64] [-WeightMode f16|packed] [-Threads 0] [-Instances 2]
# NOTE: 2B checkpoints fit f16 on a 16 GB card. Quantized-linear VRAM is ~2x for f16.
param(
    [Parameter(Mandatory)] [string] $Model,
    [Parameter(Mandatory)] [int] $Port,
    [int] $MaxTokens = 64,
    [string] $WeightMode = "f16",
    [int] $Threads = 0,
    [int] $Instances = 2
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$exe = "$Root\target\release\exllama-server.exe"
$log = "$Root\overlap_ab_server.log"
$errLog = "$Root\overlap_ab_server.err.log"
if (Test-Path $log) { Remove-Item $log -Force }
if (Test-Path $errLog) { Remove-Item $errLog -Force }
$args = @("--model", $Model, "--tokenizer", "$Model\tokenizer.json", "--context-size", "4096", "--port", "$Port", "--max-tokens", "$MaxTokens", "--gpu-weight-mode", $WeightMode, "--instances", "$Instances")
if ($Threads -gt 0) { $args += @("--threads", "$Threads") }
$proc = Start-Process -FilePath $exe -ArgumentList $args -RedirectStandardOutput $log -RedirectStandardError $errLog -PassThru
$up = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 5
    try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3; if ($h.status -eq "ok") { $up = $true; break } } catch {}
}
if (-not $up) { "HEALTH_FAILED - see $errLog"; Get-Content $errLog -Tail 40 -ErrorAction SilentlyContinue; Get-Process -Name exllama-server -ErrorAction SilentlyContinue | Stop-Process -Force; return }
function SendRequest($port, $prompt, $maxTokens) {
    $body = "{`"messages`":[{`"role`":`"user`",`"content`":`"$prompt`"}],`"max_tokens`":$maxTokens,`"temperature`":0.0,`"seed`":42}"
    return Invoke-RestMethod -Uri "http://127.0.0.1:$port/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 900
}
function Digest($text) {
    $stream = [System.IO.MemoryStream]::new([System.Text.Encoding]::UTF8.GetBytes($text))
    return (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash
}
$promptA = "Explain how a CPU thread pool balances work across a fixed set of workers."
$promptB = "Describe the steps of a CPU context switch."
# --- sequential: two requests in one process, back to back ---
$seqStart = Get-Date
$respA = SendRequest $Port $promptA $MaxTokens
$respB = SendRequest $Port $promptB $MaxTokens
$seqElapsed = ((Get-Date) - $seqStart).TotalSeconds
# --- concurrent: two independent client processes, same server ---
$concStart = Get-Date
$jobA = Start-Job -ScriptBlock { param($p, $prompt, $maxTok)
    $body = "{`"messages`":[{`"role`":`"user`",`"content`":`"$prompt`"}],`"max_tokens`":$maxTok,`"temperature`":0.0,`"seed`":42}"
    return Invoke-RestMethod -Uri "http://127.0.0.1:$p/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 900
} -ArgumentList $Port, $promptA, $MaxTokens
$jobB = Start-Job -ScriptBlock { param($p, $prompt, $maxTok)
    $body = "{`"messages`":[{`"role`":`"user`",`"content`":`"$prompt`"}],`"max_tokens`":$maxTok,`"temperature`":0.0,`"seed`":42}"
    return Invoke-RestMethod -Uri "http://127.0.0.1:$p/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 900
} -ArgumentList $Port, $promptB, $MaxTokens
$respA2 = Receive-Job $jobA -Wait
$respB2 = Receive-Job $jobB -Wait
$concElapsed = ((Get-Date) - $concStart).TotalSeconds
Remove-Job $jobA, $jobB -Force -ErrorAction SilentlyContinue
# --- report ---
$textA = $respA.choices[0].message.content
$textB = $respB.choices[0].message.content
$textA2 = $respA2.choices[0].message.content
$textB2 = $respB2.choices[0].message.content
$seqShaA = Digest $textA
$seqShaB = Digest $textB
$concShaA = Digest $textA2
$concShaB = Digest $textB2
"=== OVERLAP A/B  model=$($Model)  weight-mode=$($WeightMode) instances=$Instances max_tokens=$MaxTokens ==="
"sequential pair: $([math]::Round($seqElapsed,1))s   A=$($textA.Length)ch B=$($textB.Length)ch"
"concurrent pair: $([math]::Round($concElapsed,1))s   A=$($textA2.Length)ch B=$($textB2.Length)ch"
"speedup (sequential/concurrent) = $([math]::Round($seqElapsed / $concElapsed, 3))x"
"shaA: sequential=$seqShaA  concurrent=$concShaA  identical=$($seqShaA -eq $concShaA)"
"shaB: sequential=$seqShaB  concurrent=$concShaB  identical=$($seqShaB -eq $concShaB)"
"---- server log ([prompt] / [decode] / [done]) ----"
Get-Content $errLog | Select-String -Pattern "\[prompt\]|\[decode\]|\[done\]" | Select-Object -Last 24
Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
$null = Wait-Process -Id $proc.Id -Timeout 10 -ErrorAction SilentlyContinue
