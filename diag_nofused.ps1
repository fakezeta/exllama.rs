# Diagnostic: is EXLLAMA_DISABLE_FUSED=1 a deadlock or just slow on packed CUDA?
$ErrorActionPreference = 'Stop'
$basalt = Get-Process basalt -ErrorAction SilentlyContinue
if ($basalt) { Write-Output 'BASALT-RUNNING-ABORT'; exit 0 }
$orphans = Get-Process exllama-server -ErrorAction SilentlyContinue
if ($orphans) {
    Write-Output "Killing orphan exllama-server: $($orphans.Id -join ',')"
    $orphans | Stop-Process -Force
    Start-Sleep -Seconds 2
}
$exe = 'C:\Users\fakez\exllama-ab\src-tree\target\release\exllama-server.exe'
$model = 'D:\Apps\AI\llama-swap\exllama.rs\qwen3.8_2'
$port = 18096
$env:EXLLAMA_BATCHED_PREFILL = '0'
$env:EXLLAMA_CUDA_GRAPH = '0'
$env:EXLLAMA_PACKED_FP16_ACTIVATIONS = '0'
$env:EXLLAMA_DISABLE_FUSED = '1'
$errLog = 'C:\Users\fakez\exllama-ab\diag_nofused.stderr.log'
$proc = Start-Process -FilePath $exe -ArgumentList @('--model', ('"{0}"' -f $model), '--compute', 'gpu', '--gpu-weight-mode', 'packed', '--context-size', '1024', '--host', '127.0.0.1', '--port', $port) -RedirectStandardError $errLog -RedirectStandardOutput 'C:\Users\fakez\exllama-ab\diag_nofused.stdout.log' -PassThru
try {
    $up = $false
    $i = 0
    for ($i = 0; $i -lt 300 -and !$proc.HasExited; $i++) {
        Start-Sleep -Seconds 1
        try { $up = (Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 2).status -eq 'ok' } catch {}
        if ($up) { break }
    }
    if (!$up) { Write-Output 'SERVER-FAILED-TO-START'; exit 1 }
    Write-Output "server-up-after=$i s"
    $body = @{ messages = @(@{ role = 'user'; content = 'Hi' }); max_tokens = 2; temperature = 0.0; seed = 42; enable_thinking = $false } | ConvertTo-Json -Depth 5 -Compress
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $resp = Invoke-WebRequest "http://127.0.0.1:$port/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 280 -UseBasicParsing
        $sw.Stop()
        Write-Output "TINY-REQUEST-OK elapsed=$([math]::Round($sw.Elapsed.TotalSeconds, 1))s"
        Write-Output $resp.Content.Substring(0, [Math]::Min(400, $resp.Content.Length))
    } catch {
        $sw.Stop()
        Write-Output "TINY-REQUEST-FAILED elapsed=$([math]::Round($sw.Elapsed.TotalSeconds, 1))s err=$($_.Exception.Message)"
    }
} finally {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    $null = Wait-Process -Id $proc.Id -Timeout 10 -ErrorAction SilentlyContinue
    Write-Output '--- stderr tail ---'
    Get-Content $errLog -Tail 12
}