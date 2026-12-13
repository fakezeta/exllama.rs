# Matched Windows CUDA packed-MTP A/B. The server's real VRAM guard stays on.
param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$Server,
    [ValidateSet('eager','packed','graph')][string]$Mode = 'packed',
    [ValidateSet('counting','story')][string]$Prompt = 'counting',
    [int]$Runs = 4,
    [int]$Tokens = 256,
    [int]$Context = 512,
    [int]$Port = 18904,
    [string]$Output = 'packed-mtp-bench',
    [ValidatePattern('^(fp16|[2-8](:[2-8])?)$')][string]$KvCacheQuant = 'fp16',
    [switch]$FixedDraft,
    [switch]$LmHeadGraph
)
$ErrorActionPreference = 'Stop'
if ($Mode -eq 'graph' -and $KvCacheQuant -ne 'fp16') { throw 'Quantized KV does not support target layer graphs' }
if ($LmHeadGraph -and $Mode -eq 'eager') { throw 'The LM-head graph requires batched verification' }
$Model = (Resolve-Path $Model).Path
$Server = (Resolve-Path $Server).Path
New-Item -ItemType Directory -Force $Output | Out-Null
$kvTag = if ($KvCacheQuant -eq 'fp16') { '' } else { '-kv' + $KvCacheQuant.Replace(':', '_') }
$tailTag = if ($LmHeadGraph) { '-lmhead-graph' } else { '' }
$name = Join-Path (Resolve-Path $Output).Path "$(Split-Path -Leaf $Model)-$Mode-$Prompt-fixed$FixedDraft$kvTag$tailTag"
$env:EXLLAMA_DEBUG = '1'
$env:EXLLAMA_BATCHED_PREFILL = '0'
$env:EXLLAMA_CUDA_GRAPH = '0'
$env:EXLLAMA_MTP_BATCHED_VERIFY = if ($Mode -eq 'eager') { '0' } else { '1' }
$env:EXLLAMA_MTP_PACKED_VERIFY = $env:EXLLAMA_MTP_BATCHED_VERIFY
$env:EXLLAMA_MTP_PACKED_TILE = 'auto'
$env:EXLLAMA_MTP_VERIFY_INDEXED = '0'
$env:EXLLAMA_MTP_VERIFY_GRAPH = if ($LmHeadGraph) { '1' } else { '0' }
$env:EXLLAMA_MTP_VERIFY_TARGET_GRAPH = if ($Mode -eq 'graph') { '1' } else { '0' }
$env:EXLLAMA_MTP_GRAPH_MEMORY_PROFILE = '0'
$env:EXLLAMA_MTP_ADAPTIVE = if ($FixedDraft) { '0' } else { '1' }
$env:EXLLAMA_MTP_PROFILE = '0'
$env:EXL3_GEMV = '1'
$env:EXL3_GEMV_SMEM = '0'
$base = "http://127.0.0.1:$Port"
$opts = @('--model', ('"' + $Model + '"'), '--compute', 'gpu', '--gpu-weight-mode', 'packed',
    '--host', '127.0.0.1', '--port', "$Port", '--context-size', "$Context",
    '--threads', '4', '--mtp', '--draft-tokens', '3', '--instances', '1', '--kv-cache-quant', $KvCacheQuant)
$gpu = Get-Command nvidia-smi.exe
$mem = Start-Process $gpu.Source -ArgumentList @('--id=0','--query-gpu=memory.free',
    '--format=csv,noheader,nounits','-lms','50') -PassThru -RedirectStandardOutput "$name.vram.csv" -RedirectStandardError "$name.vram.err.log"
$p = $null
try {
    $p = Start-Process $Server -ArgumentList $opts -PassThru -RedirectStandardError "$name.err.log" -RedirectStandardOutput "$name.out.log"
    $ready = $false
    for ($i = 0; $i -lt 320; $i++) {
        if ($p.HasExited) { if (Test-Path "$name.err.log") { Get-Content "$name.err.log" -Tail 16 }; throw "server exited: $($p.ExitCode)" }
        try { Invoke-RestMethod "$base/health" -TimeoutSec 2 | Out-Null; $ready = $true; break }
        catch { Start-Sleep -Milliseconds 500 }
    }
    if (!$ready) { throw 'readiness timeout' }
    $startup = Get-Content "$name.err.log" -Raw
    if ($startup -notmatch 'device-resident forward active' -or $startup -notmatch 'MTP enabled on GPU') {
        throw 'GPU MTP backend not confirmed'
    }
    $query = if ($Prompt -eq 'story') {
        'Write a 500-word fantasy story about a clockmaker who discovers that one of her clocks is counting backward. Start directly with the story.'
    } else {
        'Count from 1 to 200, using numerals separated by commas. Output only the numbers.'
    }
    $body = @{messages=@(@{role='user';content=$query});temperature=0;seed=42;enable_thinking=$false;max_tokens=$Tokens} |
        ConvertTo-Json -Depth 6 -Compress
    for ($i = 1; $i -le $Runs; $i++) {
        $before = @(Get-Content "$name.err.log").Count
        $r = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 180
        $r | ConvertTo-Json -Depth 12 | Set-Content "$name.$i.response.json" -Encoding UTF8
        $text = $r.choices[0].message.content
        if (!$text) { throw 'missing completion text' }
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $hash = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text))) }
        finally { $sha.Dispose() }
        $new = Get-Content "$name.err.log" | Select-Object -Skip $before
        $done = $new | Select-String -SimpleMatch '[done]' | Select-Object -Last 1 -ExpandProperty Line
        $stats = $new | Select-String -SimpleMatch '[mtp]' | Select-Object -Last 1 -ExpandProperty Line
        $new | Select-String -Pattern '\[mtp-memory\]|CUDA graph captured \(MTP (target layers|verification tail)|graph disabled' |
            ForEach-Object { "$(Split-Path -Leaf $name)/$i $($_.Line)" }
        "$(Split-Path -Leaf $name)/$i prompt=$($r.usage.prompt_tokens) requested=$Tokens hash=$hash $done $stats"
    }
    if ($LmHeadGraph -and !(Select-String -Path "$name.err.log" -SimpleMatch 'CUDA graph captured (MTP verification tail' -Quiet)) {
        throw 'Verification tail graph did not capture; not a valid tail-graph comparison'
    }
    if ($LmHeadGraph -and (Select-String -Path "$name.err.log" -SimpleMatch 'MTP verification tail graph disabled' -Quiet)) {
        throw 'Verification tail graph fell back; not a valid tail-graph comparison'
    }
} catch {
    if (Test-Path "$name.err.log") { Get-Content "$name.err.log" -Tail 16 }
    throw
} finally {
    if ($p -and !$p.HasExited) { Stop-Process -Id $p.Id -Force; $p.WaitForExit() }
    if (!$mem.HasExited) { Stop-Process -Id $mem.Id -Force; $mem.WaitForExit() }
    $memory = @(Get-Content "$name.vram.csv" | ForEach-Object { if ($_ -match '^\s*(\d+)\s*$') { [int]$Matches[1] } })
    if ($memory.Count) {
        "$(Split-Path -Leaf $name) VRAM min-free=$((($memory | Measure-Object -Minimum).Minimum)) MiB samples=$($memory.Count) interval=50ms (whole-GPU, including startup and decode)"
    } else { Write-Warning "No VRAM samples; check $name.vram.err.log" }
}
