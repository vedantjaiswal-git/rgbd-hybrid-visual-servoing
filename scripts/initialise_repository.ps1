<#
Create the independent local initial commit from an ordinary PowerShell session.
This never changes permissions, creates a remote, tags a release or pushes.
#>
[CmdletBinding()]
param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$repositoryRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
Set-Location -LiteralPath $repositoryRoot

function Invoke-GitChecked {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "Git failed (exit $LASTEXITCODE): git $($args -join ' ')" }
}

# Run the concrete checks before making the commit.
foreach ($arguments in @(
    @('-B', 'scripts/reproduce_results.py'),
    @('-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'),
    @('-B', 'scripts/validate_release.py')
)) {
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) { throw 'Offline validation failed; no commit created.' }
}

if (Test-Path -LiteralPath (Join-Path $repositoryRoot '.git')) {
    $top = & git rev-parse --show-toplevel
    if ($LASTEXITCODE -ne 0 -or [System.IO.Path]::GetFullPath($top.Trim()) -ne $repositoryRoot) {
        throw 'Unexpected Git repository root; refusing to modify another repository.'
    }
    & git rev-parse --quiet --verify HEAD | Out-Null
    if ($LASTEXITCODE -eq 0) { throw 'A commit already exists; review it instead of creating another initial commit.' }
} else {
    Invoke-GitChecked init -b main
}

$authorName = & git config --get user.name
$authorEmail = & git config --get user.email
if (-not $authorName -or -not $authorEmail) {
    throw 'Set the intended Git user.name and user.email before committing; no identity is fabricated.'
}

Invoke-GitChecked add --all -- .
$staged = & git diff --cached --name-only
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect the staged file list.' }
if ($staged | Where-Object { $_ -match '^(build|\.venv|local_configuration|external_dependencies|\.aws|\.codex|\.agents)/' }) {
    throw 'Local/private/generated material was staged; review before committing.'
}
Invoke-GitChecked diff --cached --stat
Invoke-GitChecked commit -m 'Prepare RGB-D hybrid visual servoing research portfolio' `
    -m 'Preserve frozen simulation comparisons, physical UR10 research and original evidence. Add complete methodology, architecture and setup guides; reproducible common-raster results; portable validation; author-selected MIT / CC BY 4.0 licensing and scoped third-party attribution.'
Invoke-GitChecked log -1 --format=fuller
Invoke-GitChecked status --short
Write-Output 'Initial local commit created. No remote was configured or contacted.'
