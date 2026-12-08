# llama.cpp Vulkan b13072 on Vulkan0 (AMD Radeon RX 6950 XT).
# Prints llama-cli's eval-time tokens/s. Does not download models.

$cli = "D:\gpu-runs\llama\llama-cli.exe"
$target = "D:\gpu-runs\models\Qwen3-8B-Q4_K_M.gguf"
$draft = "D:\gpu-runs\models\Qwen3-0.6B-Q4_K_M.gguf"
$prompt = "The capital of France is"
New-Item -ItemType Directory -Force -Path "D:\gpu-runs\logs" | Out-Null

$common = @(
    "-m", $target,
    "--device", "Vulkan0",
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
    "-p", $prompt,
    "-lv", "3"
)

& $cli @common --log-file "D:\gpu-runs\logs\qwen3-8b-alone-timed.log"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $cli @common --log-file "D:\gpu-runs\logs\qwen3-8b-draft-timed.log" `
    --spec-type draft-simple `
    --spec-draft-model $draft `
    --spec-draft-device Vulkan0 `
    --spec-draft-n-max 3 `
    --spec-draft-ngl all
exit $LASTEXITCODE
