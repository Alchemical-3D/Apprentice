<#
.SYNOPSIS
Apprentice Windows PowerShell Installer Shim (Portable Pure Python 3.10+ Stdlib).
.DESCRIPTION
Resolves a real Python 3.10+ interpreter (skipping Microsoft Store stubs) and delegates to scripts/install.py.
#>
param(
    [ValidateSet("antigravity", "claude", "cursor", "pi", "generic", "all")]
    [string]$Client = "antigravity",
    [string]$TargetDir = "",
    [string]$PythonBin = "",
    [switch]$Uninstall,
    [switch]$DryRun,
    [switch]$Inspect,
    [switch]$SyncInstalled
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path $PSScriptRoot).Path

function Resolve-RealPython([string]$Requested) {
    $Candidates = @()
    if ($Requested) {
        $Candidates += ,@($Requested, @())
    } elseif ($env:APPRENTICE_PYTHON) {
        $Candidates += ,@($env:APPRENTICE_PYTHON, @())
    } else {
        $Candidates += ,@("py", @("-3"))
        $Candidates += ,@("python", @())
        $Candidates += ,@("python3", @())
    }

    foreach ($Cand in $Candidates) {
        $Exe = $Cand[0]
        $Prefix = $Cand[1]
        $Cmd = Get-Command $Exe -ErrorAction SilentlyContinue
        if (-not $Cmd) { continue }
        # Skip Microsoft Store alias stubs (%LOCALAPPDATA%\Microsoft\WindowsApps\python*.exe)
        if ($Cmd.Source -like "*\Microsoft\WindowsApps\python*") { continue }
        try {
            $Resolved = & $Cmd.Source @Prefix -c "import sys; print(sys.executable) if sys.version_info >= (3, 10) else sys.exit(1)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $Resolved) {
                return ($Resolved | Select-Object -First 1).Trim()
            }
        } catch {
            continue
        }
    }
    throw "[ERROR] Python 3.10+ not found (Microsoft Store stubs skipped). Install Python 3.10+ or pass -PythonBin."
}

$PyExe = Resolve-RealPython -Requested $PythonBin
$ArgsList = @("-B", (Join-Path $RepoRoot "scripts\install.py"), "--client", $Client)
if ($PythonBin) { $ArgsList += @("--python", $PyExe) }
if ($TargetDir) { $ArgsList += @("--target", $TargetDir) }
if ($Uninstall) { $ArgsList += "--uninstall" }
if ($DryRun) { $ArgsList += "--dry-run" }
if ($Inspect) { $ArgsList += "--inspect" }
if ($SyncInstalled) { $ArgsList += "--sync-installed" }

& $PyExe @ArgsList
exit $LASTEXITCODE
