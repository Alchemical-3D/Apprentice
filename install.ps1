<#
.SYNOPSIS
Apprentice v5.0 Windows PowerShell Installer (Portable Pure Python Stdlib).
#>
param(
    [ValidateSet("antigravity", "claude", "cursor", "generic", "all")]
    [string]$Client = "antigravity",
    [string]$TargetDir = "",
    [string]$PythonBin = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path $PSScriptRoot).Path
$PyCmd = (Get-Command $PythonBin -ErrorAction Stop).Source
$RepoEsc = $RepoRoot.Replace('\', '/')
$PyEsc = $PyCmd.Replace('\', '/')

function Install-ApprenticeBundle([string]$Kind, [string]$Dst) {
    New-Item -ItemType Directory -Force -Path "$Dst\rules" | Out-Null
    New-Item -ItemType Directory -Force -Path "$Dst\skills\apprentice" | Out-Null

    Copy-Item "$RepoRoot\plugin\plugin.json" "$Dst\plugin.json" -Force
    Copy-Item "$RepoRoot\plugin\rules\AGENTS.md" "$Dst\rules\AGENTS.md" -Force
    Copy-Item "$RepoRoot\plugin\skills\apprentice\SKILL.md" "$Dst\skills\apprentice\SKILL.md" -Force

    $McpTpl = Get-Content "$RepoRoot\plugin\mcp_config.json.template" -Raw
    $McpOut = $McpTpl.Replace("{{APPRENTICE_REPO_ROOT}}", $RepoEsc).Replace("{{PYTHON_BIN}}", $PyEsc)
    Set-Content -Path "$Dst\mcp_config.json" -Value $McpOut -Encoding UTF8

    $HookCmd = "$PyEsc -B -c `"import sys; sys.path.insert(0, '$RepoEsc'); from apprentice.hook import run_hook_cli; raise SystemExit(run_hook_cli())`""
    if ($Kind -eq "antigravity") {
        $HooksObj = @{
            "apprentice-guard" = @{
                "SessionStart"  = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 })
                "PreInvocation" = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 })
                "PreToolUse"    = @(@{ "matcher" = "run_command"; "hooks" = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 }) })
            }
        }
        $HooksObj | ConvertTo-Json -Depth 6 | Set-Content -Path "$Dst\hooks.json" -Encoding UTF8
    } elseif ($Kind -eq "claude") {
        $HooksObj = @{
            "hooks" = @{
                "SessionStart"     = @(@{ "hooks" = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 }) })
                "UserPromptSubmit" = @(@{ "hooks" = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 }) })
                "PreToolUse"       = @(@{ "matcher" = "Bash"; "hooks" = @(@{ "type" = "command"; "command" = $HookCmd; "timeout" = 5 }) })
            }
        }
        $HooksObj | ConvertTo-Json -Depth 6 | Set-Content -Path "$Dst\hooks.json" -Encoding UTF8
    } elseif ($Kind -eq "cursor") {
        $AgentsTxt = Get-Content "$Dst\rules\AGENTS.md" -Raw
        Set-Content -Path "$Dst\rules\apprentice.mdc" -Value ("---`ndescription: Apprentice v5 local sidecar gate`nalwaysApply: true`n---`n`n" + $AgentsTxt) -Encoding UTF8
    }
    Write-Host "[OK] Installed Apprentice v5.0 ($Kind) to: $Dst"
}

$Targets = @{
    "antigravity" = "$env:USERPROFILE\.gemini\config\plugins\apprentice"
    "claude"      = "$env:USERPROFILE\.claude\apprentice"
    "cursor"      = "$env:USERPROFILE\.cursor\apprentice"
    "generic"     = "$PWD\.apprentice-plugin"
}

if ($Client -eq "all") {
    foreach ($k in @("antigravity", "claude", "cursor")) {
        Install-ApprenticeBundle -Kind $k -Dst $Targets[$k]
    }
} else {
    $Dst = if ($TargetDir) { $TargetDir } else { $Targets[$Client] }
    Install-ApprenticeBundle -Kind $Client -Dst $Dst
}
