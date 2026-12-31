param(
    [switch]$DryRun,
    [switch]$SkipBuild,
    [switch]$NoZip,
    [ValidateSet("MinimumSettings30x30", "MinSpecComfort1080p", "Balanced1080p", "HighSpecScaleUp", "ResearchScale")]
    [string]$Profile = "MinSpecComfort1080p",
    [ValidateSet("MinimumSettings30x30", "MinSpecComfort1080p", "Balanced1080p", "HighSpecScaleUp", "ResearchScale")]
    [string]$FallbackProfile = "MinimumSettings30x30",
    [ValidateSet("gpu-required")]
    [string]$BrainPolicy = "gpu-required",
    [string]$OutputRoot = "target/artifacts/fvr08_windows_production",
    [string]$PackageName = "alife-production-voxel-windows"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$ProductionFeatures = "production-voxel-frontend"

function Resolve-InWorkspacePath {
    param([string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $Root $Path))
}

function Assert-NoReparseAncestor {
    param(
        [string]$FullPath,
        [string]$WorkspaceRoot
    )

    $Current = $FullPath
    while (-not [string]::IsNullOrWhiteSpace($Current)) {
        if (Test-Path -LiteralPath $Current) {
            $Item = Get-Item -LiteralPath $Current -Force
            if (($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Refusing to use a reparse-point package path: $Current"
            }
        }
        if ([System.String]::Equals(
                $Current,
                $WorkspaceRoot,
                [System.StringComparison]::OrdinalIgnoreCase
            )) {
            return
        }
        $Parent = Split-Path -Parent $Current
        if ([string]::IsNullOrWhiteSpace($Parent) -or $Parent -eq $Current) {
            break
        }
        $Current = $Parent
    }
    throw "Package path is not rooted in the workspace: $FullPath"
}

function Assert-TargetArtifactPath {
    param([string]$Path)
    $FullPath = Resolve-InWorkspacePath $Path
    $AllowedRoot = [System.IO.Path]::GetFullPath((Join-Path $Root "target/artifacts"))
    $AllowedRootWithSeparator = $AllowedRoot.TrimEnd(
        [System.IO.Path]::DirectorySeparatorChar,
        [System.IO.Path]::AltDirectorySeparatorChar
    ) + [System.IO.Path]::DirectorySeparatorChar
    $IsAllowedChild = $FullPath.StartsWith(
        $AllowedRootWithSeparator,
        [System.StringComparison]::OrdinalIgnoreCase
    )
    if (-not $IsAllowedChild) {
        throw "Refusing to write outside target/artifacts: $FullPath"
    }
    Assert-NoReparseAncestor -FullPath $FullPath -WorkspaceRoot ([System.IO.Path]::GetFullPath($Root))
    return $FullPath
}

function Assert-PackageName {
    param([string]$Name)

    if ([string]::IsNullOrWhiteSpace($Name) -or $Name -in @('.', '..')) {
        throw "PackageName must be a non-empty directory name."
    }
    if ($Name.IndexOfAny([System.IO.Path]::GetInvalidFileNameChars()) -ge 0 `
        -or $Name.Contains([System.IO.Path]::DirectorySeparatorChar) `
        -or $Name.Contains([System.IO.Path]::AltDirectorySeparatorChar)) {
        throw "PackageName must be one directory name, not a path: $Name"
    }
}

function Copy-PackageFile {
    param(
        [string]$RelativePath,
        [string]$DestinationRoot
    )
    $Source = Join-Path $Root $RelativePath
    $Destination = Join-Path $DestinationRoot $RelativePath
    $Parent = Split-Path -Parent $Destination
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    Copy-Item -LiteralPath $Source -Destination $Destination -Force
}

function Get-EmbeddedAsset {
    param([string]$Path, $Pin)
    $Source = Join-Path $Root $Path
    $Bytes = (Get-Item -LiteralPath $Source).Length
    $Sha = (Get-FileHash -LiteralPath $Source -Algorithm SHA256).Hash.ToLowerInvariant()
    $Record = [ordered]@{ path = $Path; bytes = $Bytes; sha256 = $Sha }
    if ($Pin) {
        if ($Bytes -ne $Pin.bytes -or $Sha -cne $Pin.sha256) {
            throw "R86 byte or SHA-256 mismatch for $Path. Check out the pinned JSON with LF endings."
        }
        $Record.blake3 = $Pin.blake3
    }
    return $Record
}

function Get-WindowsDependencyNotices {
    # Cargo uses local paths in package IDs. Keep only names, versions and licenses.
    $Tree = & cargo tree --locked --offline -p alife_game_app --features $ProductionFeatures `
        --target x86_64-pc-windows-msvc --edges normal --prefix none --format '{p}|{l}'
    if ($LASTEXITCODE -ne 0) { throw "Cannot collect Windows dependency notices." }
    $Notices = foreach ($Line in $Tree) {
        $Fields = ($Line -replace ' \(\*\)$', '') -split '\|', 2
        if ($Fields.Count -ne 2 -or $Fields[0] -notmatch '^([\w-]+) v([^ ]+)') {
            throw "Unexpected Windows dependency record."
        }
        if ($Matches[1] -notlike 'alife_*') {
            "$($Matches[1]) $($Matches[2])    $($Fields[1])"
        }
    }
    "Windows production dependencies and Cargo license declarations"
    "See package_metadata.json for bundled notice files."
    ""
    $Notices | Sort-Object -Unique
}

Assert-PackageName $PackageName
$PackageRoot = Assert-TargetArtifactPath (Join-Path $OutputRoot $PackageName)
$ZipPath = Assert-TargetArtifactPath ((Join-Path $OutputRoot "$PackageName.zip"))
$CargoTarget = if ($env:CARGO_TARGET_DIR) { Resolve-InWorkspacePath $env:CARGO_TARGET_DIR } else { Join-Path $Root "target" }
$ReleaseExe = Join-Path $CargoTarget "release/alife_game_app.exe"
$PackageExe = Join-Path $PackageRoot "alife_game_app.exe"
$PackageRunScript = Join-Path $PackageRoot "run_windows_production_voxel_package.ps1"
$PackageManifest = Join-Path $PackageRoot "crates/alife_game_app/environment_manifest.json"
$PackageCrashSummary = Join-Path $PackageRoot "diagnostics/fvr08_acceptance/crash_summary.md"

$BuildCommand = @(
    "cargo",
    "build",
    "--locked",
    "-p",
    "alife_game_app",
    "--bin",
    "alife_game_app",
    "--features",
    $ProductionFeatures,
    "--release"
)

$ProductionManifestPath = "crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json"
$ProductionManifest = Get-Content -Raw -LiteralPath (Join-Path $Root $ProductionManifestPath) | ConvertFrom-Json
$BundleManifestPath = "crates/alife_game_app/app_bundle_manifest.json"
$BundleManifest = Get-Content -Raw -LiteralPath (Join-Path $Root $BundleManifestPath) | ConvertFrom-Json
$FounderRoot = "assets/founders/standard-n2048-r86"
$Founder = Get-Content -Raw -LiteralPath (Join-Path $Root "$FounderRoot/manifest.json") | ConvertFrom-Json
$Embedded = @(
    foreach ($Name in "compiler-inputs.json", "inherited-wiring.json", "donor-genome.json") {
        if (-not $Founder.files.$Name) { throw "Missing R86 digest for $Name" }
        Get-EmbeddedAsset "$FounderRoot/$Name" $Founder.files.$Name
    }
    Get-EmbeddedAsset "crates/alife_game_app/assets/creatures/kilnkin.json"
    Get-EmbeddedAsset "crates/bevy_ferracotta/src/editor/fonts/FiraSans-Regular.ttf"
    Get-EmbeddedAsset "crates/bevy_ferracotta/src/editor/fonts/FiraSans-Bold.ttf"
)
$Notices = @(
    "crates/alife_game_app/assets/production_voxel_v1/models/ATTRIBUTION.md"
    "crates/alife_game_app/assets/production_voxel_v1/models/GENEFORGE_LICENSE_RECEIPT.md"
    "crates/bevy_ferracotta/src/editor/fonts/FiraSans-License.txt"
    foreach ($Crate in "ferracotta", "ferracotta_core", "bevy_ferracotta") {
        "crates/$Crate/LICENSE-APACHE"
        "crates/$Crate/LICENSE-MIT"
    }
    $ProductionManifest.entries | ForEach-Object { $_.license_ref }
) | Sort-Object -Unique
$LaunchFiles = [ordered]@{
    "run_windows_production_voxel_package.ps1" = "scripts/run_windows_production_voxel_package.ps1"
    "Play Qualia.cmd" = "scripts/windows_package/Play Qualia.cmd"
    "README_PACKAGE.md" = "scripts/windows_package/README_PACKAGE.md"
}

# Include the full registered art inventory, its notices and the startup UI.
# Copy individual paths so user saves and learned brains stay out of the package.
$CopyFiles = @(
    "crates/alife_game_app/environment_manifest.json"
    "crates/alife_game_app/assets/landscape/island-v2/first-light.png"
    # The Shaper loads these thumbnails by catalog key, separately from
    # each registered glTF model. Keep the package allowlist explicit.
    foreach ($Kind in @(
        "hearth_pavilion", "lineage_shrine", "egg_incubator_cradle", "studio",
        "celestial_sundial_ring", "wind_chime_arch", "rope_swing", "wooden_bridge",
        "stepping_stones", "woven_nest_bed", "camp_lantern", "singing_stone_plate",
        "trail_cairn", "hearth_oak", "silver_birch", "autumn_maple", "highland_pine",
        "river_willow", "coastal_cypress", "lantern_pear_tree", "golden_peach_tree",
        "sun_fig_tree", "sunberry_bush", "honey_melon_vine", "sweet_root_tuft",
        "woodland_fern", "wildflower_patch", "salve_moss_cushion", "meadow_seed_grass",
        "coastal_shrub", "marsh_reeds", "lotus_pad_bloom"
    )) {
        "crates/alife_game_app/assets/care/shaper/$Kind.png"
    }
    $BundleManifestPath
    $ProductionManifestPath
    $Notices
    "crates/ferracotta/assets/creatures/Nova.png"
    foreach ($Entry in $ProductionManifest.entries) {
        $Entry.local_path
    }
    foreach ($Entry in $BundleManifest.entries) {
        if (-not $Entry.required) { continue }
        $Entry.relative_path
        if ($Entry.kind -eq "asset-manifest") {
            $Assets = Get-Content -Raw -LiteralPath (Join-Path $Root $Entry.relative_path) | ConvertFrom-Json
            foreach ($Asset in $Assets.entries) {
                if ($Asset.presence -eq "Required") {
                    Join-Path (Split-Path -Parent $Entry.relative_path) $Asset.relative_path
                }
            }
        }
    }
    foreach ($Shader in $BundleManifest.shader_assets) {
        if ($Shader.required) { $Shader.relative_path }
    }
) | ForEach-Object { $_.Replace('\', '/') } | Sort-Object -Unique

# Check the inputs even on a dry run, before building or replacing an existing package.
foreach ($File in @($LaunchFiles.Values) + $CopyFiles) {
    if ([IO.Path]::IsPathRooted($File) -or $File -match '(^|/)\.|:|\\') {
        throw "Invalid package path: $File"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Root $File) -PathType Leaf)) {
        throw "Required package file is missing: $File"
    }
}
foreach ($ShaderDir in "crates/alife_game_app/assets/shaders", "crates/alife_gpu_backend/shaders") {
    foreach ($Shader in Get-ChildItem -LiteralPath (Join-Path $Root $ShaderDir) -File) {
        if ($Shader.Extension -notin ".wesl", ".wgsl" -or $Shader.Name -eq "training_rollout.wgsl") { continue }
        if ($CopyFiles -cnotcontains "$ShaderDir/$($Shader.Name)") {
            throw "Runtime shader is not registered in $BundleManifestPath : $($Shader.Name)"
        }
    }
}
foreach ($Model in "studio.glb", "egg_incubator_cradle.glb") {
    if ($CopyFiles -cnotcontains "crates/alife_game_app/assets/landscape/island-v2/props/$Model") {
        throw "Required Studio or Kiln asset is absent from $ProductionManifestPath : $Model"
    }
}

Write-Host "Qualia private Windows production voxel package builder"
Write-Host "Package root: $PackageRoot"
Write-Host "Zip path: $ZipPath"
Write-Host "Default profile: $Profile"
Write-Host "Minimum fallback profile: $FallbackProfile"
Write-Host "Brain policy default: $BrainPolicy"
Write-Host "Features: $ProductionFeatures"
foreach ($Asset in $Embedded) { Write-Host "Embedded input: $($Asset.path) SHA256=$($Asset.sha256)" }
Write-Host "Licensing notices: crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json and referenced notices"
Write-Host "GPU authority diagnostics: failure stops learned actions"
Write-Host "Crash summary path: $PackageCrashSummary"
Write-Host "Cargo build command: $($BuildCommand -join ' ')"

if ($DryRun) {
    Write-Host "Dry run: no build, copy, zip, or artifact writes will occur."
    foreach ($File in $LaunchFiles.Keys) { Write-Host "Would copy file: $File" }
    foreach ($File in $CopyFiles) {
        Write-Host "Would copy file: $File"
    }
    Write-Host "Would write metadata: package_metadata.json"
    Write-Host "Would write dependency notices: WINDOWS_DEPENDENCIES.txt"
    exit 0
}

Push-Location $Root
try {
    if (-not $SkipBuild) {
        & $BuildCommand[0] @($BuildCommand[1..($BuildCommand.Length - 1)])
        if ($LASTEXITCODE -ne 0) {
            throw "Release build failed with exit code $LASTEXITCODE"
        }
    }

    if (-not (Test-Path -LiteralPath $ReleaseExe -PathType Leaf)) {
        throw "Release binary not found: $ReleaseExe. Run without -SkipBuild or build release first."
    }

    $Dependencies = Get-WindowsDependencyNotices
    $Payload = @("alife_game_app.exe", "WINDOWS_DEPENDENCIES.txt") + @($LaunchFiles.Keys) + $CopyFiles
    if (Test-Path -LiteralPath $PackageRoot) {
        # Only replace a previous, untouched package. This also protects settings,
        # in-game slots, hidden lineage stores, custom skins and future save formats.
        $PriorPath = Join-Path $PackageRoot "package_metadata.json"
        if (-not (Test-Path -LiteralPath $PriorPath -PathType Leaf)) {
            throw "Unrecognized output at $PackageRoot. Choose another -OutputRoot."
        }
        $Prior = Get-Content -Raw -LiteralPath $PriorPath | ConvertFrom-Json
        if ($Prior.package_id -cne $PackageName -or -not $Prior.sha256) {
            throw "Package ownership cannot be verified. Choose a different -OutputRoot to preserve $PackageRoot."
        }
        foreach ($Item in Get-ChildItem -LiteralPath $PackageRoot -Force -Recurse) {
            $Relative = $Item.FullName.Substring($PackageRoot.Length + 1).Replace('\', '/')
            if ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Refusing to replace a linked package entry: $Relative"
            }
            if ($Item.PSIsContainer -or $Relative -ceq "package_metadata.json") { continue }
            if ($Payload -cnotcontains $Relative -or
                (Get-FileHash -LiteralPath $Item.FullName -Algorithm SHA256).Hash -ne $Prior.sha256.$Relative) {
                throw "Found saved data or a changed file at $Relative. Choose a different -OutputRoot."
            }
        }
        Remove-Item -LiteralPath $PackageRoot -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $PackageRoot | Out-Null

    Copy-Item -LiteralPath $ReleaseExe -Destination $PackageExe -Force
    foreach ($File in $LaunchFiles.Keys) {
        Copy-Item -LiteralPath (Join-Path $Root $LaunchFiles[$File]) -Destination (Join-Path $PackageRoot $File)
    }
    $Dependencies | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $PackageRoot "WINDOWS_DEPENDENCIES.txt")

    foreach ($File in $CopyFiles) {
        Copy-PackageFile -RelativePath $File -DestinationRoot $PackageRoot
    }

    $Digests = [ordered]@{}
    foreach ($File in $Payload) {
        $Digests[$File] = (Get-FileHash -LiteralPath (Join-Path $PackageRoot $File) -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $Commit = (git rev-parse HEAD 2>$null)
    if ([string]::IsNullOrWhiteSpace($Commit)) {
        $Commit = "unknown"
    }
    $Branch = (git branch --show-current 2>$null)
    if ([string]::IsNullOrWhiteSpace($Branch)) {
        $Branch = "unknown"
    }
    $WorkingTreeDirty = @(git status --short 2>$null).Count -gt 0

    $Metadata = [ordered]@{
        schema = "alife.fvr08.windows_production_package.v1"
        schema_version = 1
        package_id = $PackageName
        branch = $Branch.Trim()
        commit = $Commit.Trim()
        working_tree_dirty = $WorkingTreeDirty
        built_at_utc = [DateTime]::UtcNow.ToString("o")
        executable = "alife_game_app.exe"
        launcher = "Play Qualia.cmd"
        runner = "run_windows_production_voxel_package.ps1"
        build_skipped = [bool]$SkipBuild
        features = $ProductionFeatures
        embedded_assets = $Embedded
        default_founder = $Founder.candidate_id
        founder_checkpoint_sha256 = $Founder.source_checkpoint_sha256
        environment_manifest = "crates/alife_game_app/environment_manifest.json"
        production_asset_manifest = "crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json"
        production_asset_root = "crates/alife_game_app/assets/production_voxel_v1"
        license_bundle = @($ProductionManifestPath, "WINDOWS_DEPENDENCIES.txt") + $Notices
        default_profile = $Profile
        minimum_fallback_profile = $FallbackProfile
        default_brain_policy = $BrainPolicy
        default_resolution = "1920x1080"
        save_directory_policy = "Keep target/artifacts/fvr05, config and crates/alife_world/tests/fixtures/production_voxel/gpu-brain together. See README_PACKAGE.md."
        gpu_authority_diagnostics = [ordered]@{
            policy = $BrainPolicy
            visible = $true
            require_gpu_supported = $true
            failure_stops_learned_actions = $true
        }
        crash_summary = "diagnostics/fvr08_acceptance/crash_summary.md"
        release_tag_created = $false
        artifacts_must_remain_untracked = $true
        packaged_paths = $Payload + @("package_metadata.json")
        sha256 = $Digests
    }
    $Metadata | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $PackageRoot "package_metadata.json")

    if (-not $NoZip) {
        # Archive only the declared inputs, even if the staging folder changes.
        Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
        $Pending = Assert-TargetArtifactPath "$ZipPath.$([guid]::NewGuid()).tmp"
        try {
            $Zip = [IO.Compression.ZipFile]::Open($Pending, [IO.Compression.ZipArchiveMode]::Create)
            try {
                foreach ($File in $Metadata.packaged_paths) {
                    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                        $Zip, (Join-Path $PackageRoot $File), $File, [IO.Compression.CompressionLevel]::Optimal
                    ) | Out-Null
                }
            } finally {
                $Zip.Dispose()
            }
            Move-Item -LiteralPath $Pending -Destination $ZipPath -Force
        } finally {
            if (Test-Path -LiteralPath $Pending) { Remove-Item -LiteralPath $Pending -Force }
        }
    }

    Write-Host "Package complete."
    Write-Host "Package root: $PackageRoot"
    if (-not $NoZip) {
        Write-Host "Zip path: $ZipPath"
    }
    Write-Host "Run script: $PackageRunScript"
    Write-Host "Manifest: $PackageManifest"
    Write-Host "Release tag: not created"
    exit 0
} finally {
    Pop-Location
}
