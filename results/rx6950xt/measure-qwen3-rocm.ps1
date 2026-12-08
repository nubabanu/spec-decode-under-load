# llama.cpp ROCm build 12966 on an AMD Radeon RX 6950 XT (ROCm1 on the recorded host).
# One POST /completion, 128 new tokens, temperature 0. Does not download models.

param(
    [string]$Server = (Join-Path $HOME ".unsloth\llama.cpp\build\bin\Release\llama-server.exe"),
    [string]$Target = "D:\gpu-runs\models\Qwen3-8B-Q4_K_M.gguf",
    [string]$Draft = "D:\gpu-runs\models\Qwen3-0.6B-Q4_K_M.gguf",
    [string]$LogDir = "D:\gpu-runs\logs",
    [string]$Device = "ROCm1",
    [int]$Port = 8099,
    [string]$Prompt = "The capital of France is"
)

foreach ($path in @($Server, $Target, $Draft)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        Write-Error "Required file not found: $path"
        exit 1
    }
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$req = Join-Path $LogDir "qwen3-completion-request.json"
$payload = [ordered]@{
    prompt      = $Prompt
    n_predict   = 128
    temperature = 0
    ignore_eos  = $true
} | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText($req, $payload, (New-Object System.Text.UTF8Encoding($false)))

function Invoke-Run($name, $extra) {
    $log = Join-Path $LogDir "$name.log"
    $out = Join-Path $LogDir "$name-response.json"
    $argList = @(
        "-m", $Target, "--device", $Device, "--split-mode", "none",
        "-ngl", "99", "--fit", "off", "-c", "2048", "--temp", "0",
        "--reasoning", "off", "--host", "127.0.0.1", "--port", "$Port",
        "-lv", "4", "--log-file", $log
    ) + $extra
    $p = Start-Process -FilePath $Server -ArgumentList $argList -PassThru -WindowStyle Hidden
    try {
        $ready = $false
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Seconds 2
            if ($p.HasExited) { throw "$name exited $($p.ExitCode)" }
            try {
                $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2
                if ($h.StatusCode -eq 200) { $ready = $true; break }
            } catch {}
        }
        if (-not $ready) { throw "$name did not become ready" }
        curl.exe -s --fail -X POST "http://127.0.0.1:$Port/completion" -H "Content-Type: application/json" --data-binary "@$req" -o $out
        if ($LASTEXITCODE -ne 0) { throw "curl failed for $name" }
    } finally {
        if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
    }
}

Invoke-Run "qwen3-8b-alone" @()
Invoke-Run "qwen3-8b-draft" @(
    "--spec-type", "draft-simple",
    "--spec-draft-model", $Draft,
    "--spec-draft-device", $Device,
    "--spec-draft-n-max", "3",
    "--spec-draft-ngl", "99"
)
