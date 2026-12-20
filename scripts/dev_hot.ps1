param(
    [switch]$NewGame,
    [int]$Population = 1,
    [string]$Resolution = "1920x1080",
    [string]$Profile = "MinSpecComfort1080p",
    [switch]$DynamicLinking = ($env:OS -ne 'Windows_NT'),
    [switch]$PreviewCommand
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$Features = "production-voxel-frontend,dev-fast"
if ($DynamicLinking) {
    if ($env:OS -eq 'Windows_NT') {
        Write-Warning "Bevy exceeds the Windows DLL export limit. Shader reload will use static linking."
    } else {
        $Features += ",bevy/dynamic_linking"
    }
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
Write-Host "Visual WESL shaders (assets/shaders/*.wesl) and compute WGSL shaders reload live."
Write-Host "Command: cargo $($CargoArgs -join ' ')"
if ($PreviewCommand) { exit 0 }

Push-Location $Root
try {
    & cargo @CargoArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
