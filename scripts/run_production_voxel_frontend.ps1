param(
    [ValidateSet("dev", "release")]
    [string]$BuildProfile = "release",
    [string]$Manifest = "",
    [switch]$NewGame,
    [string]$Founder = "",
    [string]$UiSettings = "",
    [ValidateSet("1x", "max", "headless-max")]
    [string]$RunMode = "1x",
    [UInt64]$Seed = 0,
    [switch]$DryRun,
    [switch]$PreviewCommand,
    [ValidateRange(0, 120)]
    [int]$SmokeSeconds = 0,
    [ValidateSet("MinimumSettings30x30", "MinSpecComfort1080p", "Balanced1080p", "HighSpecScaleUp", "ResearchScale")]
    [string]$Profile = "MinSpecComfort1080p",
    [ValidateRange(0, 500)]
    [int]$Population = 0,
    [string]$Resolution = "1920x1080",
    [ValidateSet("gpu-required")]
    [string]$BrainPolicy = "gpu-required",
    [ValidateSet("auto", "dx12", "vulkan", "existing")]
    [string]$GraphicsBackend = "auto",
    [switch]$RequireGpu,
    [switch]$DeveloperOverlay,
    [switch]$RecordPerformance
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$FeatureList = "production-voxel-frontend"
if (-not [string]::IsNullOrWhiteSpace($env:ALIFE_FERRACOTTA_SKIN) -or
    -not [string]::IsNullOrWhiteSpace($env:ALIFE_FORGE_SKIN)) {
    $FeatureList += ",ferracotta-creatures"
}
if ($RecordPerformance -and $BuildProfile -ne "release") {
    throw "Performance recording requires the optimized release build."
}
# Use -DryRun to execute the application's real preflight without opening a window.
# Use -PreviewCommand to print the Cargo command without executing it.

function Format-CommandArgument {
    param([string]$Value)

    if ($Value -match "[\s'`"]") {
        return "'" + ($Value -replace "'", "''") + "'"
    }

    return $Value
}

$AppArgs = @(
    "production-voxel",
    "--profile", $Profile,
    "--resolution", $Resolution,
    "--brain-policy", $BrainPolicy,
    "--graphics-backend", $GraphicsBackend
)
$AppArgs += @("--run-mode", $RunMode)

if ($Manifest) {
    $AppArgs += @("--manifest", $Manifest)
}

if ($NewGame) {
    if ($DryRun) {
        throw "New Game needs a live launch; -DryRun only checks an existing save."
    }
    if ($Seed -eq 0) {
        $Seed = [UInt64][DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    }
    $AppArgs += @("--new-game", "--seed", "$Seed")
} elseif ($Seed -ne 0) {
    throw "-Seed requires -NewGame."
}

if ($Founder) {
    if (-not $NewGame) { throw "-Founder requires -NewGame." }
    $AppArgs += @("--founder", $Founder)
}

if ($UiSettings) {
    $AppArgs += @("--ui-settings", $UiSettings)
}

if ($Population -gt 0) {
    $AppArgs += @("--population", "$Population")
}

if ($SmokeSeconds -gt 0) {
    $AppArgs += @("--smoke-seconds", "$SmokeSeconds")
}

if ($DryRun) {
    $AppArgs += "--dry-run"
}

if ($RequireGpu) {
    $AppArgs += "--require-gpu"
}

if ($DeveloperOverlay) {
    $AppArgs += "--developer-overlay"
}

if ($RecordPerformance) {
    $AppArgs += "--record-performance"
}

$CargoArgs = @(
    "run", "--locked",
    "-p", "alife_game_app",
    "--profile", $BuildProfile,
    "--features", $FeatureList,
    "--bin", "alife_game_app",
    "--"
) + $AppArgs

$CommandPreview = "cargo " + (($CargoArgs | ForEach-Object { Format-CommandArgument $_ }) -join " ")

Write-Host "A-Life Voxel Frontend"
Write-Host "Build: $BuildProfile"
Write-Host "Profile: $Profile"
Write-Host "Minimum profile: MinimumSettings30x30"
Write-Host "Features: $FeatureList"
Write-Host "Save directory policy: fixture saves stay under the selected environment; UI/profile settings are written under target/artifacts/fvr05 unless --ui-settings overrides them."
Write-Host "Brain policy: $BrainPolicy; GPU failure stops learned actions."
Write-Host "Command: $CommandPreview"

if ($PreviewCommand) {
    Write-Host "Command preview only; production-voxel command was not executed."
    exit 0
}

Push-Location $Root
try {
    & cargo @CargoArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
