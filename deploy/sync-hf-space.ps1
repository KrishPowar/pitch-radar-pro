<#
.SYNOPSIS
    Stages backend/ + Hugging Face Space frontmatter and pushes to a Hugging Face Docker Space.
.EXAMPLE
    .\deploy\sync-hf-space.ps1 -SpaceRepoUrl "https://huggingface.co/spaces/KrishPowar/pitch-radar-pro-api"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$SpaceRepoUrl
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$StageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pitchradar-hf-stage-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))

Write-Host "Staging clean Hugging Face Space bundle in $StageDir ..." -ForegroundColor Cyan
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

try {
    Copy-Item (Join-Path $RepoRoot "deploy\hf-space\README.md") (Join-Path $StageDir "README.md") -Force
    Copy-Item (Join-Path $RepoRoot "backend\Dockerfile") (Join-Path $StageDir "Dockerfile") -Force
    Copy-Item (Join-Path $RepoRoot "backend\.dockerignore") (Join-Path $StageDir ".dockerignore") -Force
    Copy-Item (Join-Path $RepoRoot "backend\requirements.txt") (Join-Path $StageDir "requirements.txt") -Force
    Copy-Item (Join-Path $RepoRoot "backend\.env.example") (Join-Path $StageDir ".env.example") -Force
    Copy-Item (Join-Path $RepoRoot "backend\app") (Join-Path $StageDir "app") -Recurse -Force

    # Strip any local __pycache__ before pushing
    Get-ChildItem -Path $StageDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

    Push-Location $StageDir
    git init -b main | Out-Null
    git add -A
    git commit -m "Deploy PitchRadar Pro FastAPI CV backend to Hugging Face Spaces" | Out-Null
    git remote add space $SpaceRepoUrl
    Write-Host "Pushing to $SpaceRepoUrl ..." -ForegroundColor Green
    git push --force space main
    Pop-Location

    Write-Host "Done! Open your Space URL on Hugging Face to watch the Docker build finish." -ForegroundColor Green
} finally {
    if (Test-Path $StageDir) {
        Remove-Item $StageDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
