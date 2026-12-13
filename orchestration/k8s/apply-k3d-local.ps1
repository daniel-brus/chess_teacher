# Apply k8s manifests for local staging (k3d + Compose infra on the host).
# Uses Doppler dev_local for secrets, then overrides only what pods cannot reach via localhost.
$ErrorActionPreference = "Stop"

function Get-LanIPv4 {
    # The engine laptop downloads presigned MinIO URLs. host.k3d.internal only
    # exists inside k3d, so those URLs must use this PC's LAN address.
    $cfg = Get-NetIPConfiguration | Where-Object {
        $_.IPv4DefaultGateway -and $_.InterfaceAlias -notmatch "Tailscale|vEthernet|WSL|Loopback"
    } | Select-Object -First 1
    if ($null -eq $cfg) {
        return $null
    }
    $addr = $cfg.IPv4Address
    if ($addr -is [System.Array]) {
        return $addr[0].IPAddress
    }
    return $addr.IPAddress
}

$s3Endpoint = "http://host.k3d.internal:9000"
if ($env:ENGINE_WORKER_URL) {
    $lan = Get-LanIPv4
    if (-not $lan) {
        throw "ENGINE_WORKER_URL is set, but this PC has no LAN address for MinIO presigned URLs."
    }
    $s3Endpoint = "http://${lan}:9000"
}

$K3D_OVERRIDES = @{
    POSTGRES_HOST           = "host.k3d.internal"
    S3_ENDPOINT_URL         = $s3Endpoint
    REDIS_URL               = "redis://host.k3d.internal:6379/0"
    LOG_BUFFER_DIR          = "/tmp/chess-teacher-logs"
    STREAMLIT_REDIRECT_URI  = "http://localhost:8501/oauth2callback"
}

foreach ($key in $K3D_OVERRIDES.Keys) {
    [Environment]::SetEnvironmentVariable($key, $K3D_OVERRIDES[$key], "Process")
}

Write-Host "k3d local overrides (from dev_local + repo defaults):" -ForegroundColor Cyan
foreach ($key in ($K3D_OVERRIDES.Keys | Sort-Object)) {
    Write-Host "  $key=$($K3D_OVERRIDES[$key])" -ForegroundColor DarkGray
}

& (Join-Path $PSScriptRoot "apply.ps1")
