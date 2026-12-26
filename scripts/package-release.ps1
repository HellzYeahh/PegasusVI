<#
.SYNOPSIS
    Auditable, fail-closed PegasusVI release packager for GitHub Actions and local reproduction.

.DESCRIPTION
    Packages PegasusVI core portable binaries + verified official upstream redistributables into:
      1. PegasusVI-<Tag>-core-win64-portable.zip   (Plug-and-play Core w/ NVIDIA DLSS SR/FG/RR + F5 Trainer, < 100 MiB)
      2. PegasusVI-<Tag>-optional-dlss-sr-fg.zip   (NVIDIA DLSS v310.9.16 SR + FG)
      3. PegasusVI-<Tag>-optional-dlss-rr.zip      (NVIDIA DLSS v310.9.16 Ray Reconstruction)
      4. PegasusVI-<Tag>-optional-dlss-nr.zip      (NVIDIA DLSS 5 Neural Rendering v310.8.0.0)
      5. PegasusVI-<Tag>-optional-amd-fsr.zip      (AMD FidelityFX SDK v2.4.0 FSR 3.1/4 + FG)
      6. PegasusVI-<Tag>-optional-intel-xess.zip   (Intel XeSS SDK v3.0.2 SR + FG + XeLL)
      7. SHA256SUMS.txt                            (UTF-8 no BOM, LF line endings, two-space delimiter)

    Every pinned third-party DLL is fail-closed verified against its exact 64-character SHA-256
    digest and, for all vendor-signed binaries (Microsoft, NVIDIA, AMD, Intel), checked with
    Get-AuthenticodeSignature (Status == Valid).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Tag,

    [Parameter(Mandatory = $true)]
    [string]$StagingDir,

    [Parameter(Mandatory = $true)]
    [string]$OutDir,

    [switch]$SkipNetwork,

    [string]$VendorCacheDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if ($Tag -notmatch '^v\d+\.\d+\.\d+$') {
    throw "Tag must match canonical SemVer form 'vX.Y.Z' (got '$Tag')."
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$stagingRoot = [System.IO.Path]::GetFullPath($StagingDir)
$outRoot = [System.IO.Path]::GetFullPath($OutDir)
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

# Validate staged build artifacts from build.ps1.
$reqStaged = @(
    (Join-Path $stagingRoot "pegasus-launcher.exe"),
    (Join-Path $stagingRoot "bin\pegasus.exe"),
    (Join-Path $stagingRoot "bin\pegasus_runtime.dll"),
    (Join-Path $stagingRoot "mods\pegasus_trainer.dll"),
    (Join-Path $stagingRoot "bin\prepare.recipes")
)
foreach ($p in $reqStaged) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
        throw "Missing required staged build artifact: $p"
    }
}
$shaderReplaceDir = Join-Path $stagingRoot "bin\shader-replace"
if (-not (Test-Path -LiteralPath $shaderReplaceDir -PathType Container)) {
    throw "Missing staged shader-replace directory: $shaderReplaceDir"
}
$dxilCount = @(Get-ChildItem -LiteralPath $shaderReplaceDir -Filter "*.dxil" -Recurse).Count
if ($dxilCount -lt 46) {
    throw "Expected at least 46 compiled .dxil shaders in '$shaderReplaceDir', found $dxilCount."
}

$recipesSha = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $stagingRoot "bin\prepare.recipes")).Hash.ToLowerInvariant()
$expectedRecipesSha = "72d1e335323ac39804343d162644e0ff620d34ea2f71504c01cd8998c553f844"
if ($recipesSha -ne $expectedRecipesSha) {
    throw "bin\prepare.recipes SHA-256 mismatch: expected $expectedRecipesSha, got $recipesSha"
}
Write-Host "[verify] OK  bin\prepare.recipes  sha256=$recipesSha"

# Working directory for downloaded/verified redistributables and generated READMEs.
$workDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pegasus-pkg-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $workDir | Out-Null

function Get-Sha256Lower([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

function Assert-FileIntegrity {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Label,
        [string]$ExpectedSha256 = "",
        [bool]$RequireSigned = $true
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing file for integrity check ($Label): $Path"
    }
    $actualSha = Get-Sha256Lower $Path
    if (-not [string]::IsNullOrWhiteSpace($ExpectedSha256)) {
        if ($ExpectedSha256 -notmatch '^[0-9a-f]{64}$') {
            throw "Internal error: pinned SHA-256 for $Label is not 64 lowercase hex chars."
        }
        if ($actualSha -ne $ExpectedSha256) {
            throw "SHA-256 verification FAILED for ${Label}: expected $ExpectedSha256, got $actualSha"
        }
    }
    $sigStatus = "NotChecked"
    if ($RequireSigned) {
        $sig = Get-AuthenticodeSignature -LiteralPath $Path
        $sigStatus = [string]$sig.Status
        if ($sig.Status -ne [System.Management.Automation.SignatureStatus]::Valid) {
            throw "Authenticode signature verification FAILED for ${Label}: status=$($sig.Status) ($($sig.StatusMessage))"
        }
    } else {
        $sigStatus = "PinnedSha256"
    }
    $len = (Get-Item -LiteralPath $Path).Length
    Write-Host ("[verify] OK  {0,-44} {1,11} B  sig={2,-12} sha256={3}" -f $Label, $len, $sigStatus, $actualSha)
}

function Invoke-CheckedDownload([string]$Url, [string]$DestPath) {
    if ($SkipNetwork) {
        throw "Network access disabled (-SkipNetwork), cannot download: $Url"
    }
    $parent = Split-Path -Parent $DestPath
    if (-not [string]::IsNullOrWhiteSpace($parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $ProgressPreference = 'SilentlyContinue'
    Write-Host "[fetch]  GET $Url"
    Invoke-WebRequest -Uri $Url -OutFile $DestPath -UseBasicParsing -MaximumRedirection 5
}

function Extract-ZipMember {
    param(
        [Parameter(Mandatory = $true)][string]$ArchivePath,
        [Parameter(Mandatory = $true)][string]$DestPath,
        [string]$ExactEntry = "",
        [string]$LeafFileName = ""
    )
    $parent = Split-Path -Parent $DestPath
    if (-not [string]::IsNullOrWhiteSpace($parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $zip = [System.IO.Compression.ZipFile]::OpenRead($ArchivePath)
    try {
        $match = $null
        if (-not [string]::IsNullOrWhiteSpace($ExactEntry)) {
            $want = $ExactEntry.Replace('\', '/')
            $match = $zip.Entries | Where-Object { $_.FullName.Replace('\', '/').Equals($want, [System.StringComparison]::OrdinalIgnoreCase) } | Select-Object -First 1
        } elseif (-not [string]::IsNullOrWhiteSpace($LeafFileName)) {
            $candidates = @($zip.Entries | Where-Object {
                $norm = $_.FullName.Replace('\', '/')
                (-not $norm.EndsWith('/')) -and
                ([System.IO.Path]::GetFileName($norm).Equals($LeafFileName, [System.StringComparison]::OrdinalIgnoreCase)) -and
                ($norm -notmatch '(?i)(^|/)(x86|win32|arm64|debug)(/|$)')
            })
            if ($candidates.Count -gt 1) {
                $x64 = @($candidates | Where-Object { $_.FullName -match '(?i)(^|/)(x64|win64|x86_64|bin)(/|$)' })
                if ($x64.Count -eq 1) { $candidates = $x64 }
            }
            if ($candidates.Count -ne 1) {
                $names = ($candidates | ForEach-Object { $_.FullName }) -join ", "
                throw "Expected exactly 1 x64 match for '$LeafFileName' in '$ArchivePath', found $($candidates.Count): $names"
            }
            $match = $candidates[0]
        }
        if ($null -eq $match) {
            throw "Entry '$ExactEntry$LeafFileName' not found in '$ArchivePath'."
        }
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($match, $DestPath, $true)
    } finally {
        $zip.Dispose()
    }
}

function Resolve-CachedOrDownloadDirect {
    param(
        [string]$CacheRelPath,
        [string]$Url,
        [string]$DestPath,
        [string]$ExpectedSha256,
        [bool]$RequireSigned = $true
    )
    $parent = Split-Path -Parent $DestPath
    New-Item -ItemType Directory -Force -Path $parent | Out-Null

    $usedCache = $false
    if (-not [string]::IsNullOrWhiteSpace($VendorCacheDir)) {
        $cached = Join-Path $VendorCacheDir $CacheRelPath
        if (Test-Path -LiteralPath $cached -PathType Leaf) {
            Copy-Item -LiteralPath $cached -Destination $DestPath -Force
            $usedCache = $true
        }
    }
    if (-not $usedCache) {
        Invoke-CheckedDownload -Url $Url -DestPath $DestPath
    }
    Assert-FileIntegrity -Path $DestPath -Label $CacheRelPath -ExpectedSha256 $ExpectedSha256 -RequireSigned $RequireSigned
}

function Resolve-MsvcCrt {
    param([string]$DestDir)
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    $crtNames = @("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")

    $searchDirs = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($VendorCacheDir)) {
        $searchDirs.Add($VendorCacheDir)
    }
    foreach ($pf in @($env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if ([string]::IsNullOrWhiteSpace($pf)) { continue }
        $vsRoot = Join-Path $pf "Microsoft Visual Studio"
        if (-not (Test-Path -LiteralPath $vsRoot -PathType Container)) { continue }
        $found = Get-ChildItem -Path (Join-Path $vsRoot "*\*\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT") -Directory -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending
        foreach ($d in $found) { $searchDirs.Add($d.FullName) }
    }
    $sys32 = Join-Path $env:SystemRoot "System32"
    if (Test-Path -LiteralPath $sys32 -PathType Container) {
        $searchDirs.Add($sys32)
    }

    foreach ($dll in $crtNames) {
        $resolved = $null
        foreach ($dir in $searchDirs) {
            $cand = Join-Path $dir $dll
            if (Test-Path -LiteralPath $cand -PathType Leaf) {
                $sig = Get-AuthenticodeSignature -LiteralPath $cand
                if ($sig.Status -eq [System.Management.Automation.SignatureStatus]::Valid -and
                    $sig.SignerCertificate.Subject -match 'Microsoft') {
                    $resolved = $cand
                    break
                }
            }
        }
        if (-not $resolved) {
            throw "Could not locate Microsoft-signed MSVC CRT runtime '$dll' in Visual Studio redistributables or System32."
        }
        $dst = Join-Path $DestDir $dll
        Copy-Item -LiteralPath $resolved -Destination $dst -Force
        Assert-FileIntegrity -Path $dst -Label "crt\$dll" -ExpectedSha256 "" -RequireSigned $true
    }
}

# Creates a clean ZIP archive with forward-slash paths, zero directory entries,
# zero extra fields/comments, and deterministic timestamps. Compatible with both
# standard extractors and PegasusVI's lockstep streaming verifier (read_dlss_pack_reader).
function New-CleanZip {
    param(
        [Parameter(Mandatory = $true)][string]$ZipPath,
        [Parameter(Mandatory = $true)][hashtable]$EntryMap
    )
    $parent = Split-Path -Parent $ZipPath
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    $fixedTime = New-Object System.DateTimeOffset(2026, 1, 1, 0, 0, 0, [System.TimeSpan]::Zero)
    $fs = [System.IO.File]::Open($ZipPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    try {
        $zip = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create, $false)
        try {
            foreach ($key in ($EntryMap.Keys | Sort-Object)) {
                $entryName = $key.Replace('\', '/').TrimStart('/')
                $srcPath = $EntryMap[$key]
                $entry = $zip.CreateEntry($entryName, [System.IO.Compression.CompressionLevel]::Optimal)
                $entry.LastWriteTime = $fixedTime
                $inStream = [System.IO.File]::OpenRead($srcPath)
                try {
                    $outStream = $entry.Open()
                    try {
                        $inStream.CopyTo($outStream)
                    } finally {
                        $outStream.Dispose()
                    }
                } finally {
                    $inStream.Dispose()
                }
            }
        } finally {
            $zip.Dispose()
        }
    } finally {
        $fs.Dispose()
    }
}

try {
    $vendorDir = Join-Path $workDir "vendor"
    $dlDir = Join-Path $workDir "downloads"
    New-Item -ItemType Directory -Force -Path $vendorDir, $dlDir | Out-Null

    # 1. Microsoft DirectX 12 Agility SDK 1.621.0 (D3D12Core.dll)
    $d3d12Core = Join-Path $vendorDir "D3D12\D3D12Core.dll"
    $d3d12Sha = "156098a8827828f378fc62d1a148b44cd062429e7dec14f109540f7b5b2048df"
    if (-not [string]::IsNullOrWhiteSpace($VendorCacheDir) -and (Test-Path -LiteralPath (Join-Path $VendorCacheDir "D3D12\D3D12Core.dll") -PathType Leaf)) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $d3d12Core) | Out-Null
        Copy-Item -LiteralPath (Join-Path $VendorCacheDir "D3D12\D3D12Core.dll") -Destination $d3d12Core -Force
    } else {
        $nupkg = Join-Path $dlDir "Microsoft.Direct3D.D3D12.1.621.0.nupkg"
        Invoke-CheckedDownload -Url "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/1.621.0/microsoft.direct3d.d3d12.1.621.0.nupkg" -DestPath $nupkg
        Extract-ZipMember -ArchivePath $nupkg -ExactEntry "build/native/bin/x64/D3D12Core.dll" -DestPath $d3d12Core
    }
    Assert-FileIntegrity -Path $d3d12Core -Label "D3D12\D3D12Core.dll" -ExpectedSha256 $d3d12Sha -RequireSigned $true

    # 2. SDL3 3.4.20 (SDL3.dll — official OSS release, pinned strictly by SHA-256)
    $sdl3Dll = Join-Path $vendorDir "SDL3.dll"
    $sdl3Sha = "66844f10251cc1c10619ed5d8e4e3224f564900ee6d69ba87d63de782addae40"
    if (-not [string]::IsNullOrWhiteSpace($VendorCacheDir) -and (Test-Path -LiteralPath (Join-Path $VendorCacheDir "SDL3.dll") -PathType Leaf)) {
        Copy-Item -LiteralPath (Join-Path $VendorCacheDir "SDL3.dll") -Destination $sdl3Dll -Force
    } else {
        $sdlZip = Join-Path $dlDir "SDL3-3.4.20-win32-x64.zip"
        Invoke-CheckedDownload -Url "https://github.com/libsdl-org/SDL/releases/download/release-3.4.20/SDL3-3.4.20-win32-x64.zip" -DestPath $sdlZip
        Extract-ZipMember -ArchivePath $sdlZip -LeafFileName "SDL3.dll" -DestPath $sdl3Dll
    }
    Assert-FileIntegrity -Path $sdl3Dll -Label "SDL3.dll" -ExpectedSha256 $sdl3Sha -RequireSigned $false

    # 3. MSVC CRT (Microsoft-signed x64 VC143 CRT)
    $crtDir = Join-Path $vendorDir "crt"
    Resolve-MsvcCrt -DestDir $crtDir

    # 4. NVIDIA DLSS v310.9.16 (official NVIDIA/DLSS tag v310.9.16)
    $dlssDir = Join-Path $vendorDir "dlss"
    $nvDlss = Join-Path $dlssDir "nvngx_dlss.dll"
    $nvDlssg = Join-Path $dlssDir "nvngx_dlssg.dll"
    $nvDlssd = Join-Path $dlssDir "nvngx_dlssd.dll"
    Resolve-CachedOrDownloadDirect -CacheRelPath "dlss\nvngx_dlss.dll" `
        -Url "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll" `
        -DestPath $nvDlss -ExpectedSha256 "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e" -RequireSigned $true
    Resolve-CachedOrDownloadDirect -CacheRelPath "dlss\nvngx_dlssg.dll" `
        -Url "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlssg.dll" `
        -DestPath $nvDlssg -ExpectedSha256 "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7" -RequireSigned $true
    Resolve-CachedOrDownloadDirect -CacheRelPath "dlss\nvngx_dlssd.dll" `
        -Url "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlssd.dll" `
        -DestPath $nvDlssd -ExpectedSha256 "b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee" -RequireSigned $true

    # 5. Optional NVIDIA DLSS 5 NR (v310.8.0.0 — NVIDIA-signed, pinned release asset + DLL SHA-256)
    $nvDlssnr = Join-Path $dlssDir "nvngx_dlssnr.dll"
    $nrDllSha = "e16bcf15e16e13f527491cdf7845b2fe6521a738d8f7c9c721866a8496e1fc8e"
    if (-not [string]::IsNullOrWhiteSpace($VendorCacheDir) -and (Test-Path -LiteralPath (Join-Path $VendorCacheDir "dlss\nvngx_dlssnr.dll") -PathType Leaf)) {
        Copy-Item -LiteralPath (Join-Path $VendorCacheDir "dlss\nvngx_dlssnr.dll") -Destination $nvDlssnr -Force
    } else {
        $nrZip = Join-Path $dlDir "PegasusVI-v3.0.1-optional-dlss-nr.zip"
        Invoke-CheckedDownload -Url "https://github.com/HellzYeahh/PegasusVI/releases/download/v3.0.1/PegasusVI-v3.0.1-optional-dlss-nr.zip" -DestPath $nrZip
        Assert-FileIntegrity -Path $nrZip -Label "v3.0.1-optional-dlss-nr.zip" -ExpectedSha256 "312521c4c74f07633a987e3f55e4b4105ee786462a9ca9863ad9a275ac17cc59" -RequireSigned $false
        Extract-ZipMember -ArchivePath $nrZip -ExactEntry "bin/dlss/nvngx_dlssnr.dll" -DestPath $nvDlssnr
    }
    Assert-FileIntegrity -Path $nvDlssnr -Label "dlss\nvngx_dlssnr.dll" -ExpectedSha256 $nrDllSha -RequireSigned $true

    # 6. AMD FidelityFX SDK v2.4.0 (official GPUOpen-LibrariesAndSDKs/FidelityFX-SDK commit 7539ae8b6568ad29ed78a753404351daf3b5cca7)
    $fsrDir = Join-Path $vendorDir "fsr"
    $fsrBase = "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/signedbin"
    $fsrLoader = Join-Path $fsrDir "amd_fidelityfx_loader_dx12.dll"
    $fsrUpscaler = Join-Path $fsrDir "amd_fidelityfx_upscaler_dx12.dll"
    $fsrFg = Join-Path $fsrDir "amd_fidelityfx_framegeneration_dx12.dll"
    Resolve-CachedOrDownloadDirect -CacheRelPath "fsr\amd_fidelityfx_loader_dx12.dll" `
        -Url "$fsrBase/amd_fidelityfx_loader_dx12.dll" `
        -DestPath $fsrLoader -ExpectedSha256 "e2191d3c0828be45eb8affd4e3ec0378f2293adc345b772a7170edcf3b021ecb" -RequireSigned $true
    Resolve-CachedOrDownloadDirect -CacheRelPath "fsr\amd_fidelityfx_upscaler_dx12.dll" `
        -Url "$fsrBase/amd_fidelityfx_upscaler_dx12.dll" `
        -DestPath $fsrUpscaler -ExpectedSha256 "aad4fccccb29084a655f9a4f9f613bd22c8c03fb4a0f8840148cc6543b4ccace" -RequireSigned $true
    Resolve-CachedOrDownloadDirect -CacheRelPath "fsr\amd_fidelityfx_framegeneration_dx12.dll" `
        -Url "$fsrBase/amd_fidelityfx_framegeneration_dx12.dll" `
        -DestPath $fsrFg -ExpectedSha256 "e6843252f58b0341a0d80f6a20bc0d840643ee95bc48c22cac08745344577bb6" -RequireSigned $true

    # 7. Intel XeSS SDK v3.0.2 (official intel/xess release v3.0.2)
    $xessDir = Join-Path $vendorDir "xess"
    New-Item -ItemType Directory -Force -Path $xessDir | Out-Null
    $xessSpecs = @(
        @{ Name = "libxell.dll";    Sha = "d2030dcd694fda8f2ec7e044b13e6db8f0b56d4ba9113a5efad334e3f3ded8c7" },
        @{ Name = "libxess.dll";    Sha = "251659dd84a3e84de67c886a4186e01f3eca49b00641906fe38bb6b807e5d5b7" },
        @{ Name = "libxess_fg.dll"; Sha = "ec5e0c65e075570c6ede72618bb666d0be0c2e10b2ea9762c0fe8cb8e375ab27" }
    )
    $needXessZip = $false
    foreach ($spec in $xessSpecs) {
        $dst = Join-Path $xessDir $spec.Name
        if (-not [string]::IsNullOrWhiteSpace($VendorCacheDir) -and (Test-Path -LiteralPath (Join-Path $VendorCacheDir "xess\$($spec.Name)") -PathType Leaf)) {
            Copy-Item -LiteralPath (Join-Path $VendorCacheDir "xess\$($spec.Name)") -Destination $dst -Force
        } else {
            $needXessZip = $true
        }
    }
    if ($needXessZip) {
        $xessZip = Join-Path $dlDir "XeSS_SDK_3.0.2.zip"
        Invoke-CheckedDownload -Url "https://github.com/intel/xess/releases/download/v3.0.2/XeSS_SDK_3.0.2.zip" -DestPath $xessZip
        foreach ($spec in $xessSpecs) {
            $dst = Join-Path $xessDir $spec.Name
            if (-not (Test-Path -LiteralPath $dst -PathType Leaf)) {
                Extract-ZipMember -ArchivePath $xessZip -LeafFileName $spec.Name -DestPath $dst
            }
        }
    }
    foreach ($spec in $xessSpecs) {
        $dst = Join-Path $xessDir $spec.Name
        Assert-FileIntegrity -Path $dst -Label "xess\$($spec.Name)" -ExpectedSha256 $spec.Sha -RequireSigned $true
    }

    # Generate clean vendor folder READMEs.
    $readmeDir = Join-Path $workDir "readmes"
    New-Item -ItemType Directory -Force -Path $readmeDir | Out-Null
    $dlssReadme = Join-Path $readmeDir "dlss-README.txt"
    $fsrReadme = Join-Path $readmeDir "fsr-README.txt"
    $xessReadme = Join-Path $readmeDir "xess-README.txt"

    [System.IO.File]::WriteAllText($dlssReadme, @"
Official signed NVIDIA DLSS libraries (PegasusVI $Tag):
  - nvngx_dlss.dll   (DLSS Super Resolution  - bundled in Core and PegasusVI-$Tag-optional-dlss-sr-fg.zip)
  - nvngx_dlssg.dll  (DLSS Frame Generation  - bundled in Core and PegasusVI-$Tag-optional-dlss-sr-fg.zip)
  - nvngx_dlssd.dll  (DLSS Ray Reconstruction - bundled in Core and PegasusVI-$Tag-optional-dlss-rr.zip)
  - nvngx_dlssnr.dll (DLSS 5 Neural Rendering - optional PegasusVI-$Tag-optional-dlss-nr.zip)

Configure DLSS live in the F1 Settings Menu (Display tab), or point
PEGASUS_DLSS_PATH to an alternate directory containing NVIDIA DLSS libraries.
"@.Replace("`r`n", "`n"), $utf8NoBom)

    [System.IO.File]::WriteAllText($fsrReadme, @"
Official signed AMD FidelityFX SDK v2.4.0 libraries (PegasusVI $Tag):
Extract PegasusVI-$Tag-optional-amd-fsr.zip into your PegasusVI root folder (or drop these DLLs here):
  - amd_fidelityfx_loader_dx12.dll
  - amd_fidelityfx_upscaler_dx12.dll
  - amd_fidelityfx_framegeneration_dx12.dll

Alternatively, point PEGASUS_FSR_PATH to a directory containing these files.
"@.Replace("`r`n", "`n"), $utf8NoBom)

    [System.IO.File]::WriteAllText($xessReadme, @"
Official signed Intel XeSS SDK v3.0.2 libraries (PegasusVI $Tag):
Extract PegasusVI-$Tag-optional-intel-xess.zip into your PegasusVI root folder (or drop these DLLs here):
  - libxell.dll    (Intel XeLL Low Latency)
  - libxess.dll    (Intel XeSS Super Resolution)
  - libxess_fg.dll (Intel XeSS Frame Generation)

Alternatively, point PEGASUS_XESS_PATH to a directory containing these files.
"@.Replace("`r`n", "`n"), $utf8NoBom)

    New-Item -ItemType Directory -Force -Path $outRoot | Out-Null

    # Assemble Core archive entries (plug-and-play w/ NVIDIA DLSS SR/FG/RR + F5 Trainer).
    $coreEntries = @{
        "pegasus-launcher.exe"        = (Join-Path $stagingRoot "pegasus-launcher.exe")
        "bin/pegasus.exe"             = (Join-Path $stagingRoot "bin\pegasus.exe")
        "bin/pegasus_runtime.dll"     = (Join-Path $stagingRoot "bin\pegasus_runtime.dll")
        "mods/pegasus_trainer.dll"    = (Join-Path $stagingRoot "mods\pegasus_trainer.dll")
        "bin/D3D12/D3D12Core.dll"     = $d3d12Core
        "bin/SDL3.dll"                = $sdl3Dll
        "bin/msvcp140.dll"            = (Join-Path $crtDir "msvcp140.dll")
        "bin/vcruntime140.dll"        = (Join-Path $crtDir "vcruntime140.dll")
        "bin/vcruntime140_1.dll"      = (Join-Path $crtDir "vcruntime140_1.dll")
        "bin/prepare.recipes"         = (Join-Path $stagingRoot "bin\prepare.recipes")
        "bin/dlss/nvngx_dlss.dll"     = $nvDlss
        "bin/dlss/nvngx_dlssg.dll"    = $nvDlssg
        "bin/dlss/nvngx_dlssd.dll"    = $nvDlssd
        "bin/dlss/README.txt"         = $dlssReadme
        "bin/fsr/README.txt"          = $fsrReadme
        "bin/xess/README.txt"         = $xessReadme
        "README.md"                   = (Join-Path $repoRoot "README.md")
        "LICENSE"                     = (Join-Path $repoRoot "LICENSE")
        "NOTICE"                      = (Join-Path $repoRoot "NOTICE")
        "settings.example.ini"        = (Join-Path $repoRoot "settings.example.ini")
    }
    foreach ($sf in (Get-ChildItem -LiteralPath $shaderReplaceDir -Recurse -File)) {
        $rel = $sf.FullName.Substring($shaderReplaceDir.Length).TrimStart('\', '/').Replace('\', '/')
        $coreEntries["bin/shader-replace/$rel"] = $sf.FullName
    }
    $docsDir = Join-Path $repoRoot "docs"
    foreach ($df in (Get-ChildItem -LiteralPath $docsDir -Recurse -File)) {
        $rel = $df.FullName.Substring($docsDir.Length).TrimStart('\', '/').Replace('\', '/')
        $coreEntries["docs/$rel"] = $df.FullName
    }

    # Build all 6 release archives cleanly.
    $archives = @(
        @{
            Name = "PegasusVI-$Tag-core-win64-portable.zip"
            MaxBytes = 104857600L # Strictly < 100 MiB (works identically on GitHub & GTAHub)
            Entries = $coreEntries
        },
        @{
            Name = "PegasusVI-$Tag-optional-dlss-sr-fg.zip"
            MaxBytes = 0L
            Entries = @{
                "bin/dlss/nvngx_dlss.dll"  = $nvDlss
                "bin/dlss/nvngx_dlssg.dll" = $nvDlssg
                "bin/dlss/README.txt"      = $dlssReadme
            }
        },
        @{
            Name = "PegasusVI-$Tag-optional-dlss-rr.zip"
            MaxBytes = 0L
            Entries = @{
                "bin/dlss/nvngx_dlssd.dll" = $nvDlssd
                "bin/dlss/README.txt"      = $dlssReadme
            }
        },
        @{
            Name = "PegasusVI-$Tag-optional-dlss-nr.zip"
            MaxBytes = 0L
            Entries = @{
                "bin/dlss/nvngx_dlssnr.dll" = $nvDlssnr
                "bin/dlss/README.txt"       = $dlssReadme
            }
        },
        @{
            Name = "PegasusVI-$Tag-optional-amd-fsr.zip"
            MaxBytes = 0L
            Entries = @{
                "bin/fsr/amd_fidelityfx_loader_dx12.dll"          = $fsrLoader
                "bin/fsr/amd_fidelityfx_upscaler_dx12.dll"        = $fsrUpscaler
                "bin/fsr/amd_fidelityfx_framegeneration_dx12.dll" = $fsrFg
                "bin/fsr/README.txt"                              = $fsrReadme
            }
        },
        @{
            Name = "PegasusVI-$Tag-optional-intel-xess.zip"
            MaxBytes = 0L
            Entries = @{
                "bin/xess/libxell.dll"    = (Join-Path $xessDir "libxell.dll")
                "bin/xess/libxess.dll"    = (Join-Path $xessDir "libxess.dll")
                "bin/xess/libxess_fg.dll" = (Join-Path $xessDir "libxess_fg.dll")
                "bin/xess/README.txt"     = $xessReadme
            }
        }
    )

    $sumLines = New-Object System.Collections.Generic.List[string]
    foreach ($a in $archives) {
        $zipPath = Join-Path $outRoot $a.Name
        Write-Host "[pack]   Creating $($a.Name) ($($a.Entries.Count) files)..."
        New-CleanZip -ZipPath $zipPath -EntryMap $a.Entries
        $len = (Get-Item -LiteralPath $zipPath).Length
        if ($a.MaxBytes -gt 0 -and $len -ge $a.MaxBytes) {
            throw "$($a.Name) is $len bytes (must be strictly under $($a.MaxBytes) bytes / 100 MiB)."
        }
        $sha = Get-Sha256Lower $zipPath
        $sumLines.Add("$sha  $($a.Name)")
        $mib = [math]::Round($len / 1048576.0, 2)
        Write-Host ("[pack]   OK  {0,-44} {1,11} B ({2,6:N2} MiB)  sha256={3}" -f $a.Name, $len, $mib, $sha)
    }

    # Write SHA256SUMS.txt (UTF-8 no BOM, LF line endings — matches dlss_packs::checksum strictly).
    $sumsPath = Join-Path $outRoot "SHA256SUMS.txt"
    $sumsText = ($sumLines -join "`n") + "`n"
    [System.IO.File]::WriteAllText($sumsPath, $sumsText, $utf8NoBom)
    Write-Host "[pack]   Wrote $sumsPath ($($sumLines.Count) entries)"
} finally {
    if (Test-Path -LiteralPath $workDir) {
        Remove-Item -LiteralPath $workDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
