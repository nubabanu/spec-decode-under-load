# llama.cpp ROCm build 12966 on ROCm1 (AMD Radeon RX 6950 XT).
# One POST /completion, 128 new tokens, temperature 0. Does not download models.

$srv = "C:\Users\7600X PC\.unsloth\llama.cpp\build\bin\Release\llama-server.exe"
$target = "D:\gpu-runs\models\Qwen3-8B-Q4_K_M.gguf"
$draft = "D:\gpu-runs\models\Qwen3-0.6B-Q4_K_M.gguf"
New-Item -ItemType Directory -Force -Path "D:\gpu-runs\logs" | Out-Null
$req = "D:\gpu-runs\logs\qwen3-completion-request.json"
@'
{"prompt":"The capital of France is","n_predict":128,"temperature":0,"ignore_eos":true}
'@ | Set-Content -Path $req -Encoding ascii -NoNewline

function Invoke-Run($name, $extra) {
    $log = "D:\gpu-runs\logs\$name.log"
    $out = "D:\gpu-runs\logs\$name-response.json"
    $argList = @(
        "-m", $target, "--device", "ROCm1", "--split-mode", "none",
        "-ngl", "99", "--fit", "off", "-c", "2048", "--temp", "0",
        "--reasoning", "off", "--host", "127.0.0.1", "--port", "8099",
        "-lv", "4", "--log-file", $log
    ) + $extra
    $p = Start-Process -FilePath $srv -ArgumentList $argList -PassThru -WindowStyle Hidden
    try {
        $ready = $false
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Seconds 2
            if ($p.HasExited) { throw "$name exited $($p.ExitCode)" }
            try {
                $h = Invoke-WebRequest -Uri "http://127.0.0.1:8099/health" -UseBasicParsing -TimeoutSec 2
                if ($h.StatusCode -eq 200) { $ready = $true; break }
            } catch {}
        }
        if (-not $ready) { throw "$name did not become ready" }
        curl.exe -s -X POST "http://127.0.0.1:8099/completion" -H "Content-Type: application/json" --data-binary "@$req" -o $out
        if ($LASTEXITCODE -ne 0) { throw "curl failed for $name" }
    } finally {
        if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
    }
}

Invoke-Run "qwen3-8b-alone" @()
Invoke-Run "qwen3-8b-draft" @(
    "--spec-type", "draft-simple",
    "--spec-draft-model", $draft,
    "--spec-draft-device", "ROCm1",
    "--spec-draft-n-max", "3",
    "--spec-draft-ngl", "99"
)
