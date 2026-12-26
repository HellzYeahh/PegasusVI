[CmdletBinding()]
param(
    [switch]$Native,
    [switch]$Test,
    [switch]$Offline,
    [string]$OutDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path (Split-Path -Parent $repoRoot) "pegasus-public\bin"
}

$portableRoot = if ((Split-Path -Leaf $OutDir).Equals("bin", [System.StringComparison]::OrdinalIgnoreCase)) {
    Split-Path -Parent $OutDir
} else {
    $OutDir
}
$resolvedOutRoot = [System.IO.Path]::GetFullPath($portableRoot).TrimEnd('\') + '\'

$busy = Get-Process -ErrorAction SilentlyContinue | Where-Object {
    if ($_.ProcessName -notin @("pegasus", "pegasus-launcher", "game_scarlett_master")) {
        return $false
    }
    $procPath = $null
    try { $procPath = $_.Path } catch {}
    if ([string]::IsNullOrWhiteSpace($procPath)) {
        return $true
    }
    [System.IO.Path]::GetFullPath($procPath).StartsWith($resolvedOutRoot, [System.StringComparison]::OrdinalIgnoreCase)
}
if ($busy) {
    $names = ($busy | ForEach-Object { "$($_.ProcessName)($($_.Id))" }) -join ", "
    throw "Stop running PegasusVI/title processes inside '$portableRoot' before staging binaries: $names"
}

if ($Offline) {
    $env:CARGO_NET_OFFLINE = "true"
}

# Build compiler flags: portable baseline x86-64 by default (universal across all x64 CPUs),
# or local CPU tuning when -Native is passed. Always strip local machine paths and PDB paths.
$baseFlags = New-Object System.Collections.Generic.List[string]

if ($Native) {
    $baseFlags.Add("-C target-cpu=native")
}

function Add-PathRemap([string]$from, [string]$to) {
    if ([string]::IsNullOrWhiteSpace($from)) { return }
    $clean = $from.TrimEnd('\', '/')
    $baseFlags.Add("--remap-path-prefix=$clean=$to")
    # Also map drive-letter case variant on Windows (rustc may normalize drive letter casing).
    if ($clean.Length -ge 2 -and $clean[1] -eq ':') {
        $altDrive = if ([char]::IsUpper($clean[0])) { [char]::ToLowerInvariant($clean[0]) } else { [char]::ToUpperInvariant($clean[0]) }
        $alt = $altDrive + $clean.Substring(1)
        if ($alt -cne $clean) {
            $baseFlags.Add("--remap-path-prefix=$alt=$to")
        }
    }
}

function Resolve-RealPath([string]$p) {
    try {
        # Resolve Windows NTFS junctions/symlinks to their real target path via GetFinalPathNameByHandle.
        $sig = @'
[DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
public static extern IntPtr CreateFileW(string lpFileName, uint dwDesiredAccess, uint dwShareMode, IntPtr lpSecurityAttributes, uint dwCreationDisposition, uint dwFlagsAndAttributes, IntPtr hTemplateFile);
[DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
public static extern uint GetFinalPathNameByHandleW(IntPtr hFile, System.Text.StringBuilder lpszFilePath, uint cchFilePath, uint dwFlags);
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool CloseHandle(IntPtr hObject);
'@
        if (-not ('PegasusPathHelper' -as [type])) {
            Add-Type -MemberDefinition $sig -Name 'PegasusPathHelper' -Namespace 'Win32' | Out-Null
        }
        $h = [Win32.PegasusPathHelper]::CreateFileW($p, 0, 7, [IntPtr]::Zero, 3, 0x02000000, [IntPtr]::Zero)
        if ($h -ne [IntPtr](-1)) {
            try {
                $sb = New-Object System.Text.StringBuilder 1024
                $len = [Win32.PegasusPathHelper]::GetFinalPathNameByHandleW($h, $sb, 1024, 0)
                if ($len -gt 0) {
                    $res = $sb.ToString()
                    if ($res.StartsWith('\\?\')) { $res = $res.Substring(4) }
                    return $res
                }
            } finally {
                [void][Win32.PegasusPathHelper]::CloseHandle($h)
            }
        }
    } catch {}
    return $p
}

Add-PathRemap $repoRoot "/pegasusvi"
$realRepoRoot = Resolve-RealPath $repoRoot
if ($realRepoRoot -and ($realRepoRoot -ne $repoRoot)) {
    Add-PathRemap $realRepoRoot "/pegasusvi"
}
if ($env:CARGO_HOME) {
    Add-PathRemap $env:CARGO_HOME "/cargo"
}
if ($env:USERPROFILE) {
    Add-PathRemap (Join-Path $env:USERPROFILE ".cargo") "/cargo"
    Add-PathRemap (Join-Path $env:USERPROFILE ".rustup") "/rustup"
    Add-PathRemap $env:USERPROFILE "/user"
}
$sysroot = (& rustc --print sysroot 2>$null)
if ($LASTEXITCODE -eq 0 -and $sysroot) {
    Add-PathRemap ($sysroot.Trim()) "/rust"
}

$pegasusFlags = @("-C link-arg=/PDBALTPATH:pegasus.pdb") + $baseFlags.ToArray()
$runtimeFlags = @("-C link-arg=/PDBALTPATH:pegasus_runtime.pdb") + $baseFlags.ToArray()
$launcherFlags = @("-C link-arg=/PDBALTPATH:pegasus-launcher.pdb") + $baseFlags.ToArray()
$trainerFlags = @("-C link-arg=/PDBALTPATH:pegasus_trainer.pdb") + $baseFlags.ToArray()

function New-CargoBuildArgs([string]$pkg) {
    $argsList = New-Object System.Collections.Generic.List[string]
    $argsList.Add("build")
    if ($Offline) {
        $argsList.Add("--offline")
    }
    $argsList.Add("--release")
    $argsList.Add("-p")
    $argsList.Add($pkg)
    return $argsList
}

$pegasusArgs = New-CargoBuildArgs "pegasus"
$runtimeArgs = New-CargoBuildArgs "pegasus-runtime"
$launcherArgs = New-CargoBuildArgs "pegasus-launcher"
$trainerArgs = New-CargoBuildArgs "pegasus-trainer"

Write-Host "[pegasus-build] mode=$(if ($Native) { 'native' } else { 'portable-x86_64' })"
Write-Host "[pegasus-build] out=$OutDir"
Write-Host "[pegasus-build] launcher-out=$portableRoot"

Push-Location $repoRoot
try {
    $env:RUSTFLAGS = ($pegasusFlags -join " ")
    & cargo @pegasusArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build -p pegasus failed with exit code $LASTEXITCODE"
    }

    $env:RUSTFLAGS = ($runtimeFlags -join " ")
    & cargo @runtimeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build -p pegasus-runtime failed with exit code $LASTEXITCODE"
    }

    $env:RUSTFLAGS = ($launcherFlags -join " ")
    & cargo @launcherArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build -p pegasus-launcher failed with exit code $LASTEXITCODE"
    }

    $env:RUSTFLAGS = ($trainerFlags -join " ")
    & cargo @trainerArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build -p pegasus-trainer failed with exit code $LASTEXITCODE"
    }

    if ($Test) {
        Write-Host "[pegasus-build] Running workspace tests..."
        $env:RUSTFLAGS = ($pegasusFlags -join " ")
        $testArgs = @("test", "--workspace")
        if ($Offline) { $testArgs = @("test", "--offline", "--workspace") }
        & cargo @testArgs
        if ($LASTEXITCODE -ne 0) {
            throw "cargo test failed with exit code $LASTEXITCODE"
        }
    }

    $srcExe = Join-Path $repoRoot "target\release\pegasus.exe"
    if (-not (Test-Path -LiteralPath $srcExe -PathType Leaf)) {
        throw "Missing compiled binary: $srcExe"
    }

    $srcRuntime = Join-Path $repoRoot "target\release\pegasus_runtime.dll"
    if (-not (Test-Path -LiteralPath $srcRuntime -PathType Leaf)) {
        throw "Missing compiled binary: $srcRuntime"
    }

    $srcLauncher = Join-Path $repoRoot "target\release\pegasus-launcher.exe"
    if (-not (Test-Path -LiteralPath $srcLauncher -PathType Leaf)) {
        throw "Missing compiled binary: $srcLauncher"
    }

    $srcTrainer = Join-Path $repoRoot "target\release\pegasus_trainer.dll"
    if (-not (Test-Path -LiteralPath $srcTrainer -PathType Leaf)) {
        throw "Missing compiled binary: $srcTrainer"
    }

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $dstExe = Join-Path $OutDir "pegasus.exe"
    Copy-Item -LiteralPath $srcExe -Destination $dstExe -Force
    $dstRuntime = Join-Path $OutDir "pegasus_runtime.dll"
    Copy-Item -LiteralPath $srcRuntime -Destination $dstRuntime -Force

    New-Item -ItemType Directory -Force -Path $portableRoot | Out-Null
    $dstLauncher = Join-Path $portableRoot "pegasus-launcher.exe"
    Copy-Item -LiteralPath $srcLauncher -Destination $dstLauncher -Force

    $modsDir = Join-Path $portableRoot "mods"
    New-Item -ItemType Directory -Force -Path $modsDir | Out-Null
    $dstTrainer = Join-Path $modsDir "pegasus_trainer.dll"
    Copy-Item -LiteralPath $srcTrainer -Destination $dstTrainer -Force

    $srcRecipes = Join-Path $repoRoot "assets\prepare.recipes"
    $dstRecipes = Join-Path $OutDir "prepare.recipes"
    $recipesStaged = $false
    if (Test-Path -LiteralPath $srcRecipes -PathType Leaf) {
        Copy-Item -LiteralPath $srcRecipes -Destination $dstRecipes -Force
        $recipesStaged = $true
    }

    $srcShaders = Join-Path $repoRoot "target\shader-replace"
    if (-not (Test-Path -LiteralPath $srcShaders -PathType Container)) {
        throw "Missing compiled replacement shaders directory: $srcShaders"
    }
    $dstShaders = Join-Path $OutDir "shader-replace"
    New-Item -ItemType Directory -Force -Path $dstShaders | Out-Null
    Get-ChildItem -LiteralPath $dstShaders -Force -ErrorAction SilentlyContinue | Remove-Item -Force -Recurse
    Copy-Item -Path (Join-Path $srcShaders "*") -Destination $dstShaders -Force -Recurse

    $dxilCount = @(Get-ChildItem -LiteralPath $dstShaders -Filter "*.dxil" -Recurse).Count
    $vi = (Get-Item -LiteralPath $dstExe).VersionInfo
    $viLauncher = (Get-Item -LiteralPath $dstLauncher).VersionInfo
    Write-Host "[pegasus-build] Staged: $dstExe ($((Get-Item -LiteralPath $dstExe).Length) bytes)"
    Write-Host "[pegasus-build] VersionInfo: $($vi.ProductName) $($vi.FileVersion) ($($vi.OriginalFilename))"
    Write-Host "[pegasus-build] Staged: $dstRuntime ($((Get-Item -LiteralPath $dstRuntime).Length) bytes)"
    Write-Host "[pegasus-build] Staged: $dstLauncher ($((Get-Item -LiteralPath $dstLauncher).Length) bytes)"
    Write-Host "[pegasus-build] Launcher VersionInfo: $($viLauncher.ProductName) $($viLauncher.FileVersion) ($($viLauncher.OriginalFilename))"
    Write-Host "[pegasus-build] Staged: $dstTrainer ($((Get-Item -LiteralPath $dstTrainer).Length) bytes)"
    if ($recipesStaged) {
        Write-Host "[pegasus-build] Staged: $dstRecipes ($((Get-Item -LiteralPath $dstRecipes).Length) bytes)"
    }
    Write-Host "[pegasus-build] Replacement shaders: $dxilCount .dxil"
} finally {
    Pop-Location
}
