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

$busy = Get-Process -ErrorAction SilentlyContinue | Where-Object {
    $_.ProcessName -in @("pegasus", "game_scarlett_master")
}
if ($busy) {
    $names = ($busy | ForEach-Object { "$($_.ProcessName)($($_.Id))" }) -join ", "
    throw "Stop running PegasusVI/title processes before staging binaries: $names"
}

if ($Offline) {
    $env:CARGO_NET_OFFLINE = "true"
}

# Build compiler flags: portable baseline x86-64 by default (universal across all x64 CPUs),
# or local CPU tuning when -Native is passed. Always strip local machine paths and PDB paths.
$flags = New-Object System.Collections.Generic.List[string]
$flags.Add("-C link-arg=/PDBALTPATH:pegasus.pdb")

if ($Native) {
    $flags.Add("-C target-cpu=native")
}

function Add-PathRemap([string]$from, [string]$to) {
    if ([string]::IsNullOrWhiteSpace($from)) { return }
    $clean = $from.TrimEnd('\', '/')
    $flags.Add("--remap-path-prefix=$clean=$to")
    # Also map drive-letter case variant on Windows (rustc may normalize drive letter casing).
    if ($clean.Length -ge 2 -and $clean[1] -eq ':') {
        $altDrive = if ([char]::IsUpper($clean[0])) { [char]::ToLowerInvariant($clean[0]) } else { [char]::ToUpperInvariant($clean[0]) }
        $alt = $altDrive + $clean.Substring(1)
        if ($alt -cne $clean) {
            $flags.Add("--remap-path-prefix=$alt=$to")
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
}
$sysroot = (& rustc --print sysroot 2>$null)
if ($LASTEXITCODE -eq 0 -and $sysroot) {
    Add-PathRemap ($sysroot.Trim()) "/rust"
}

$env:RUSTFLAGS = ($flags -join " ")

$cargoArgs = New-Object System.Collections.Generic.List[string]
$cargoArgs.Add("build")
if ($Offline) {
    $cargoArgs.Add("--offline")
}
$cargoArgs.Add("--release")
$cargoArgs.Add("-p")
$cargoArgs.Add("pegasus")

Write-Host "[pegasus-build] mode=$(if ($Native) { 'native' } else { 'portable-x86_64' })"
Write-Host "[pegasus-build] out=$OutDir"

Push-Location $repoRoot
try {
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }

    if ($Test) {
        Write-Host "[pegasus-build] Running workspace tests..."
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

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $dstExe = Join-Path $OutDir "pegasus.exe"
    Copy-Item -LiteralPath $srcExe -Destination $dstExe -Force

    $srcShaders = Join-Path $repoRoot "target\shader-replace"
    if (-not (Test-Path -LiteralPath $srcShaders -PathType Container)) {
        throw "Missing compiled replacement shaders directory: $srcShaders"
    }
    $dstShaders = Join-Path $OutDir "shader-replace"
    New-Item -ItemType Directory -Force -Path $dstShaders | Out-Null
    Get-ChildItem -LiteralPath $dstShaders -Force -ErrorAction SilentlyContinue | Remove-Item -Force -Recurse
    Copy-Item -Path (Join-Path $srcShaders "*") -Destination $dstShaders -Force -Recurse

    $dxilCount = @(Get-ChildItem -LiteralPath $dstShaders -Filter "*.dxil").Count
    $vi = (Get-Item -LiteralPath $dstExe).VersionInfo
    Write-Host "[pegasus-build] Staged: $dstExe ($((Get-Item -LiteralPath $dstExe).Length) bytes)"
    Write-Host "[pegasus-build] VersionInfo: $($vi.ProductName) $($vi.FileVersion) ($($vi.OriginalFilename))"
    Write-Host "[pegasus-build] Replacement shaders: $dxilCount .dxil"
} finally {
    Pop-Location
}
