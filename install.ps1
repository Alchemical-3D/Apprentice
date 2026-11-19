<#
.SYNOPSIS
Apprentice v3.0 Windows PowerShell Installer (Zero-Install Pure Python Stdlib).
#>
param(
    [string]$TargetDir = "$env:USERPROFILE\.gemini\config\plugins\apprentice",
    [string]$PythonBin = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path $PSScriptRoot).Path
$PyCmd = (Get-Command $PythonBin -ErrorAction Stop).Source

New-Item -ItemType Directory -Force -Path "$TargetDir\rules" | Out-Null
New-Item -ItemType Directory -Force -Path "$TargetDir\skills\apprentice" | Out-Null

Copy-Item "$RepoRoot\plugin\plugin.json" "$TargetDir\plugin.json" -Force
Copy-Item "$RepoRoot\plugin\rules\AGENTS.md" "$TargetDir\rules\AGENTS.md" -Force
Copy-Item "$RepoRoot\plugin\skills\apprentice\SKILL.md" "$TargetDir\skills\apprentice\SKILL.md" -Force

$RepoEsc = $RepoRoot.Replace('\', '/')
$PyEsc = $PyCmd.Replace('\', '/')

# Render Windows-safe mcp_config.json and hooks.json (using python -c for env-free PYTHONPATH)
$McpTpl = Get-Content "$RepoRoot\plugin\mcp_config.json.template" -Raw
$McpOut = $McpTpl.Replace("{{APPRENTICE_REPO_ROOT}}", $RepoEsc).Replace("{{PYTHON_BIN}}", $PyEsc)
Set-Content -Path "$TargetDir\mcp_config.json" -Value $McpOut -Encoding UTF8

$HookCmd = "$PyEsc -B -c `"import sys; sys.path.insert(0, '$RepoEsc'); from apprentice.hook import run_hook_cli; raise SystemExit(run_hook_cli())`""
$HooksObj = @{
    "apprentice-guard" = @{
        "SessionStart"  = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 })
        "PreInvocation" = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 })
        "PreToolUse"    = @(@{
            "matcher" = "run_command"
            "hooks"   = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 })
        })
    }
}
$HooksObj | ConvertTo-Json -Depth 6 | Set-Content -Path "$TargetDir\hooks.json" -Encoding UTF8
Write-Host "[OK] Installed Apprentice v3.0 plugin to: $TargetDir"
