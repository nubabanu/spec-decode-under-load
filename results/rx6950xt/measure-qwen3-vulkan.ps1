# llama.cpp Vulkan b13072 on an AMD Radeon RX 6950 XT (Vulkan0 on the recorded host).
# Prints llama-cli's eval-time tokens/s. Does not download models.

param(
    [string]$Cli = "D:\gpu-runs\llama\llama-cli.exe",
    [string]$Target = "D:\gpu-runs\models\Qwen3-8B-Q4_K_M.gguf",
    [string]$Draft = "D:\gpu-runs\models\Qwen3-0.6B-Q4_K_M.gguf",
    [string]$LogDir = "D:\gpu-runs\logs",
    [string]$Device = "Vulkan0",
    [string]$Prompt = "The capital of France is"
)

foreach ($path in @($Cli, $Target, $Draft)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        Write-Error "Required file not found: $path"
        exit 1
    }
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$common = @(
    "-m", $Target,
    "--device", $Device,
    "--split-mode", "none",
    "-ngl", "all",
    "--fit", "off",
    "-c", "2048",
    "-n", "128",
    "--temp", "0",
    "--ignore-eos",
    "--single-turn",
    "--simple-io",
    "--no-display-prompt",
    "--color", "off",
    "--reasoning", "off",
    "-p", $Prompt,
    "-lv", "3"
)

& $Cli @common --log-file (Join-Path $LogDir "qwen3-8b-alone-timed.log")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Cli @common --log-file (Join-Path $LogDir "qwen3-8b-draft-timed.log") `
    --spec-type draft-simple `
    --spec-draft-model $Draft `
    --spec-draft-device $Device `
    --spec-draft-n-max 3 `
    --spec-draft-ngl all
exit $LASTEXITCODE
