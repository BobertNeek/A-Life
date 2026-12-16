param(
    [switch]$NewGame,
    [int]$Population = 1,
    [string]$Resolution = "1920x1080",
    [string]$Profile = "MinSpecComfort1080p",
    [switch]$DynamicLinking = $true,
    [switch]$PreviewCommand
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$Features = if ($DynamicLinking) {
    "production-voxel-frontend,dev-fast"
} else {
    "production-voxel-frontend,hot-reload"
}

$AppArgs = @(
    "production-voxel",
    "--profile", $Profile,
    "--resolution", $Resolution,
    "--brain-policy", "gpu-required",
    "--graphics-backend", "vulkan",
    "--run-mode", "1x"
)
if ($NewGame) {
    $Seed = [UInt64][DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $AppArgs += @("--new-game", "--seed", "$Seed")
}
if ($Population -gt 0) {
    $AppArgs += @("--population", "$Population")
}

$CargoArgs = @(
    "run", "--locked",
    "-p", "alife_game_app",
    "--profile", "dev",
    "--features", $Features,
    "--bin", "alife_game_app",
    "--"
) + $AppArgs

Write-Host "A-Life Dev Hot-Reload Launcher (features: $Features)"
Write-Host "Visual WGSL shaders (assets/shaders/*.wgsl) and compute WGSL shaders reload live."
Write-Host "Command: cargo $($CargoArgs -join ' ')"
if ($PreviewCommand) { exit 0 }

Push-Location $Root
try {
    & cargo @CargoArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
