param(
    [switch]$DryRun,
    [switch]$Preflight,
    [switch]$Play,
    [UInt64]$ResumeSeed = 0,
    [ValidateSet("1x", "2x", "4x", "max", "headless-max")]
    [string]$RunMode,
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
    [switch]$RecordPerformance,
    [switch]$NewGame,
    [UInt64]$Seed = 0,
    [string]$Founder = "",
    [string]$UiSettings = ""
)

$ErrorActionPreference = "Stop"
$PackageRoot = Split-Path -Parent $PSCommandPath
$Exe = Join-Path $PackageRoot "alife_game_app.exe"
$Manifest = Join-Path $PackageRoot "crates/alife_game_app/environment_manifest.json"
$MetadataPath = Join-Path $PackageRoot "package_metadata.json"
$ProfileLabel = $null
$Metadata = if (Test-Path -LiteralPath $MetadataPath -PathType Leaf) {
    Get-Content -Raw -LiteralPath $MetadataPath | ConvertFrom-Json
}
$FallbackProfile = if ($Metadata.minimum_fallback_profile) {
    $Metadata.minimum_fallback_profile
} else {
    "MinimumSettings30x30"
}
$CrashRoot = Join-Path $PackageRoot "diagnostics/fvr08_acceptance"
$CrashSummaryPath = Join-Path $CrashRoot "crash_summary.md"
$EffectiveGraphicsBackend = $GraphicsBackend

function Get-PlayProfileLockName {
    param([string]$ProfileRoot)

    $Full = [IO.Path]::GetFullPath($ProfileRoot)
    $Root = [IO.Path]::GetPathRoot($Full)
    if ($Full.Length -gt $Root.Length) {
        $Full = $Full.TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    }
    $IsWindowsPlatform = [System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform(
        [System.Runtime.InteropServices.OSPlatform]::Windows
    )
    if ($IsWindowsPlatform) {
        $Full = $Full.ToLowerInvariant()
    }
    $Sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $HashBytes = $Sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($Full))
    } finally {
        $Sha.Dispose()
    }
    $Hash = [System.BitConverter]::ToString($HashBytes).Replace("-", "").ToLowerInvariant()
    if ($IsWindowsPlatform) {
        return "Local\Qualia.Play.$Hash"
    }
    return "Qualia.Play.$Hash"
}

function Convert-ToFvr08SafeText {
    param([AllowNull()][string]$Text)

    if ($null -eq $Text) {
        return ""
    }

    $Safe = $Text.Replace($PackageRoot, "<package-root>")
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $Safe = $Safe.Replace($env:USERPROFILE, "<local-path>")
    }
    return $Safe
}

function Write-Fvr08CrashSummary {
    param(
        [int]$ExitCode,
        [string[]]$CommandParts
    )

    New-Item -ItemType Directory -Force -Path $CrashRoot | Out-Null
    $SafeCommand = Convert-ToFvr08SafeText ($CommandParts -join " ")
    @"
# A-Life FVR08 Crash Summary

Schema: alife.fvr08.windows_production_crash_summary.v1
Stage: production-voxel
Exit code: $ExitCode
Commit media/log artifacts: false
Profile: $ProfileLabel
Minimum fallback profile: $FallbackProfile
GPU authority diagnostics: failure stops learned actions

## Command

Command:

$SafeCommand

## Operator Note

Keep screenshots, logs, captures, target artifacts, model files, and caches out
of git. Reference local or external evidence paths in acceptance receipts.
"@ | Set-Content -Encoding UTF8 -LiteralPath $CrashSummaryPath
    Write-Host "FVR08 crash summary written: $CrashSummaryPath"
}

if ($DryRun -and $Preflight) {
    throw "Use -DryRun to preview the command or -Preflight to run the GPU checks."
}
if ($RunMode -eq "headless-max" -and $RecordPerformance) {
    throw "Graphical performance recording is unavailable in headless mode."
}
$DataRoot = Join-Path $PackageRoot "target/artifacts/fvr05"
$PlayerSettings = Join-Path $PackageRoot "config/player_settings.json"
if ($UiSettings) {
    if (-not [IO.Path]::IsPathRooted($UiSettings)) {
        $UiSettings = Join-Path $PackageRoot $UiSettings
    }
    $UiSettings = [IO.Path]::GetFullPath($UiSettings)
    $DataRoot = Split-Path -Parent $UiSettings
    $PlayerSettings = Join-Path $DataRoot "config/player_settings.json"
}
if ($PSBoundParameters.ContainsKey("ResumeSeed") -and $ResumeSeed -eq 0) {
    throw "-ResumeSeed must be nonzero."
}
$PlayAlreadyRunningExitCode = 75
$PlayerLaunch = $false
$InteractivePlay = $false
if ($Play) {
    if ($NewGame -or $ResumeSeed -or $Seed -or $Founder -or $Population) {
        throw "-Play automatically selects the last Island. Use -NewGame or -ResumeSeed separately."
    }
    $InteractivePlay = -not $Preflight -and -not $RecordPerformance -and
        $SmokeSeconds -eq 0 -and $RunMode -ne 'headless-max' -and
        -not $env:ALIFE_RENDER_BENCHMARK_PATH -and -not $env:ALIFE_GRAPHICS_CAPTURE_DIR -and
        $env:ALIFE_BACKGROUND_RENDER -ne '1' -and
        -not ([Environment]::GetCommandLineArgs() -match '^([-/]noni(nteractive)?|Hidden)$')
}
$PlayLock = $null
$PlayLockOwned = $false
if ($InteractivePlay -and -not $DryRun) {
    # Guard the entire interactive Play lifecycle before scanning saves or
    # choosing a New Game seed so a second double-click cannot race startup.
    $PlayLockName = Get-PlayProfileLockName -ProfileRoot $DataRoot
    try {
        $PlayLock = New-Object System.Threading.Mutex($false, $PlayLockName)
        try {
            $PlayLockOwned = $PlayLock.WaitOne(0)
        } catch [System.Threading.AbandonedMutexException] {
            # A previous Play launcher terminated abnormally; the OS granted ownership here.
            $PlayLockOwned = $true
        }
    } catch [System.UnauthorizedAccessException] {
        $PlayLockOwned = $false
    }
    if (-not $PlayLockOwned) {
        if ($null -ne $PlayLock) {
            $PlayLock.Dispose()
            $PlayLock = $null
        }
        Write-Host "Qualia"
        Write-Host "Qualia is already opening or running for this profile."
        Write-Host "Return to the existing Qualia window, or wait for it to appear before launching again."
        exit $PlayAlreadyRunningExitCode
    }
}

$AppExitCode = 0
try {
    if ($Play) {
        # Match canonical worlds only. Receipts, staged saves and the demo are not player slots.
        $HasData = Test-Path -LiteralPath $DataRoot -PathType Container
        $LastWorld = if ($HasData) {
            Get-ChildItem -LiteralPath $DataRoot -Force -Filter 'phase3-new-game-*.json' |
                Where-Object { $_.Name -cmatch '^phase3-new-game-[1-9][0-9]*\.json$' } |
                Sort-Object LastWriteTimeUtc, Name -Descending | Select-Object -First 1
        }
        if ($LastWorld) {
            if (-not [UInt64]::TryParse(($LastWorld.BaseName -replace '^phase3-new-game-', ''), [ref]$ResumeSeed)) {
                Write-Warning "Invalid launcher Island name: $($LastWorld.Name)"
            }
        } else {
            # Only an unused profile should automatically create an Island. If a
            # pointer disappeared, leave its generations, lineage and Worlds alone.
            $PriorIsland = if ($HasData) {
                Get-ChildItem -LiteralPath $DataRoot -Force -Filter '.phase3-new-game-*' |
                    Where-Object { $_.Name -cmatch '^\.phase3-new-game-[1-9][0-9]*\.(lineage$|assets$|json\.)' } |
                    Select-Object -First 1
            }
            $NewGame = -not $PriorIsland -and -not (Test-Path -LiteralPath (Join-Path $DataRoot 'world-slots'))
        }
        $PlayerLaunch = $InteractivePlay -and -not $NewGame
        if (-not $NewGame -and -not $ResumeSeed -and -not $PlayerLaunch) {
            throw "Launcher Island is missing. Use interactive Play to choose a saved World."
        }
    }
    if ($ResumeSeed -and ($NewGame -or $Seed -or $Population -or $Founder)) {
        throw "A resumed Island owns its population and founders. Use -ResumeSeed alone."
    }

    $AppArgs = @("production-voxel")
    if ($PlayerLaunch) {
        $AppArgs += "--play"
    }
    $AppArgs += @(
        "--manifest",
        $Manifest,
        "--scenario",
        "production-voxel",
        "--resolution",
        $Resolution,
        "--brain-policy",
        $BrainPolicy,
        "--graphics-backend",
        $EffectiveGraphicsBackend
    )

    # Explicit --profile overrides the player's saved choice. Supply the package
    # default on first launch only, unless the player asked for an override.
    if ($PSBoundParameters.ContainsKey("Profile")) {
        $AppArgs += @("--profile", $Profile)
    } elseif (-not (Test-Path -LiteralPath $PlayerSettings -PathType Leaf)) {
        if ($Metadata) {
            $Profile = $Metadata.default_profile
        }
        $AppArgs += @("--profile", $Profile)
    } else {
        $ProfileLabel = "saved preference"
    }
    if ($NewGame) {
        if ($Seed -eq 0) {
            $Seed = [UInt64][DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
        }
        $AppArgs += @("--new-game", "--seed", "$Seed")
        # The game selects the founding pairs. Only forward an explicit population.
    } elseif ($ResumeSeed) {
        $AppArgs += @("--resume-seed", "$ResumeSeed")
    } elseif ($Seed -ne 0 -or $Founder) {
        throw "-Seed and -Founder require -NewGame."
    }
    if ($Founder) {
        $AppArgs += @("--founder", $Founder)
    }
    if ($UiSettings) {
        $AppArgs += @("--ui-settings", $UiSettings)
    }
    if ($RunMode) {
        $AppArgs += @("--run-mode", $RunMode)
    }
    if ($Population -gt 0) {
        $AppArgs += @("--population", "$Population")
    }
    if ($SmokeSeconds -gt 0) {
        $AppArgs += @("--smoke-seconds", "$SmokeSeconds")
    }
    if ($RequireGpu) {
        $AppArgs += "--require-gpu"
    }
    if ($RecordPerformance) {
        $AppArgs += "--record-performance"
    }
    if ($Preflight) {
        $AppArgs += "--dry-run"
    }

    if (-not $ProfileLabel) { $ProfileLabel = $Profile }
    if ($InteractivePlay -and -not $DryRun) {
        Write-Host "Qualia"
        if ($NewGame) {
            Write-Host "Creating your first Island with four creatures..."
        } elseif ($ResumeSeed) {
            Write-Host "Opening your last saved Island..."
        } else {
            Write-Host "Looking for saved Worlds..."
        }
        Write-Host "Keep this window open while you play. The game opens in a separate window."
        if ($NewGame -or $ResumeSeed) {
            Write-Host "Choose Play to enter the Island. Press ? for the field guide."
        }
    } else {
        Write-Host "Qualia - private Windows candidate"
        Write-Host "Executable: $Exe"
        Write-Host "Manifest: $Manifest"
        Write-Host "Profile: $ProfileLabel"
        Write-Host "Minimum fallback profile: $FallbackProfile"
        Write-Host "Brain policy requested: $BrainPolicy"
        Write-Host "GPU authority diagnostics: failure stops learned actions"
        Write-Host "Island save directory: $DataRoot"
        Write-Host "Player settings: $PlayerSettings"
        Write-Host "Crash summary path on failure: $CrashSummaryPath"
        Write-Host "Package command:"
        $Quoted = (@($Exe) + $AppArgs) | ForEach-Object {
            if ($_ -match "[\s'`"]") { "'" + ($_ -replace "'", "''") + "'" } else { $_ }
        }
        Write-Host ("& " + ($Quoted -join " "))
    }

    if ($DryRun) {
        if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) {
            Write-Host "Dry run note: package executable is not present yet: $Exe"
        }
        if (-not (Test-Path -LiteralPath $Manifest -PathType Leaf)) {
            Write-Host "Dry run note: package environment manifest is not present yet: $Manifest"
        }
        exit 0
    }

    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) {
        throw "A-Life package executable is missing: $Exe"
    }
    if (-not (Test-Path -LiteralPath $Manifest -PathType Leaf)) {
        throw "A-Life package environment manifest is missing: $Manifest"
    }
    if (-not $Metadata -or $Metadata.schema -ne "alife.fvr08.windows_production_package.v1") {
        throw "Missing package_metadata.json. Extract the complete ZIP before launching."
    }
    foreach ($File in $Metadata.packaged_paths) {
        if ([IO.Path]::IsPathRooted($File) -or $File -match '(^|/)\.|:|\\') { throw "Invalid package path." }
        $Path = Join-Path $PackageRoot $File
        if (-not [IO.File]::Exists($Path)) { throw "Incomplete package. Extract the ZIP again. Missing $File" }
        if ($Preflight -and $File -ne 'package_metadata.json' -and
            (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Metadata.sha256.$File) {
            throw "Package checksum mismatch for $File. Extract the ZIP again."
        }
    }
    if ($ResumeSeed -and -not $PlayerLaunch -and -not (Test-Path -LiteralPath (Join-Path $DataRoot "phase3-new-game-$ResumeSeed.json") -PathType Leaf)) {
        throw "No Island with seed $ResumeSeed exists in $DataRoot."
    }

    $PreviousBackend = $env:WGPU_BACKEND
    if ([System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform(
            [System.Runtime.InteropServices.OSPlatform]::Windows
        )) {
        if ($EffectiveGraphicsBackend -eq "existing") {
            if (-not $InteractivePlay) { Write-Host "Graphics backend: respecting existing WGPU_BACKEND=$env:WGPU_BACKEND" }
        } elseif ($EffectiveGraphicsBackend -ne "auto") {
            $env:WGPU_BACKEND = $EffectiveGraphicsBackend
            if (-not $InteractivePlay) { Write-Host "Graphics backend: WGPU_BACKEND=$EffectiveGraphicsBackend" }
        }
    }

    Push-Location -LiteralPath $PackageRoot
    try {
        & $Exe @AppArgs
        $AppExitCode = $LASTEXITCODE
    } finally {
        $env:WGPU_BACKEND = $PreviousBackend
        Pop-Location
    }
    if ($AppExitCode -ne 0) {
        Write-Fvr08CrashSummary -ExitCode $AppExitCode -CommandParts (@($Exe) + $AppArgs)
    }
} finally {
    if ($PlayLockOwned -and $null -ne $PlayLock) {
        $PlayLock.ReleaseMutex()
    }
    if ($null -ne $PlayLock) {
        $PlayLock.Dispose()
    }
}
exit $AppExitCode
