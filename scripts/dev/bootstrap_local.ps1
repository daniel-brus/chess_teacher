# Start local infra and wait for Postgres, MinIO, and Redis to become healthy.
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Root

$DopplerProject = "chess-teacher"
$DopplerConfig = "dev_local"
$ComposeProject = "chess-teacher"
$composeInfra = Join-Path $Root "docker-compose.infra.yml"

# Compose re-parses the file on every `ps` and warns on unset ${VAR}s. Run via
# Doppler like `make dev_infra`. Also temporarily lower ErrorActionPreference:
# PowerShell Stop treats native stderr as terminating even with 2>$null.
function Invoke-InfraComposePs {
    param(
        [Parameter(Mandatory = $true)][string[]]$ComposeArgs
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        # stdout flows to the caller; do not return LASTEXITCODE (that would replace it).
        & doppler run --project $DopplerProject --config $DopplerConfig -- `
            docker --context desktop-linux compose -p $ComposeProject -f $composeInfra @ComposeArgs 2>$null
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

Write-Host "Starting local infra (make dev_infra)..." -ForegroundColor Cyan
& make dev_infra
if ($LASTEXITCODE -ne 0) {
    throw "make dev_infra failed"
}

$services = @("postgres", "redis")
$maxAttempts = 30

foreach ($service in $services) {
    Write-Host "Waiting for $service to be healthy..." -ForegroundColor DarkGray
    $healthy = $false
    for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
        $raw = Invoke-InfraComposePs -ComposeArgs @("ps", "--format", "json", $service)
        if (-not $raw) {
            Start-Sleep -Seconds 2
            continue
        }
        $status = $raw | ConvertFrom-Json
        $row = if ($status -is [array]) { $status[0] } else { $status }
        if ($row -and $row.Health -eq "healthy") {
            $healthy = $true
            break
        }
        Start-Sleep -Seconds 2
    }
    if (-not $healthy) {
        throw "Timed out waiting for $service to become healthy."
    }
}

Write-Host "Waiting for minio-init to complete..." -ForegroundColor DarkGray
$initDone = $false
for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
    # -a: one-shot init container exits after creating the bucket; default ps hides it.
    $initStatus = Invoke-InfraComposePs -ComposeArgs @("ps", "-a", "--format", "json", "minio-init")
    if ($initStatus) {
        $row = $initStatus | ConvertFrom-Json
        $state = if ($row -is [array]) { $row[0].State } else { $row.State }
        $exitCode = if ($row -is [array]) { $row[0].ExitCode } else { $row.ExitCode }
        if ($state -eq "exited") {
            if ($exitCode -ne 0) {
                throw "minio-init exited with code $exitCode."
            }
            $initDone = $true
            break
        }
    }
    Start-Sleep -Seconds 2
}
if (-not $initDone) {
    throw "Timed out waiting for minio-init to complete."
}

Write-Host "Local infra is ready." -ForegroundColor Green
