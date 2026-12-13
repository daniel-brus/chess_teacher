# Windows side of the engine laptop. Re-runnable.
# Does not log in to Tailscale and does not write the worker token.
$ErrorActionPreference = "Stop"

$wslConfig = Join-Path $env:USERPROFILE ".wslconfig"
# Windows 10 cannot use mirrored networking. guiApplications off avoids the
# WSLg dialog loop. 6 GB leaves the rest of an 8 GB machine for Windows.
@"
[wsl2]
memory=6GB
guiApplications=false
"@ | Set-Content -Path $wslConfig -Encoding ascii
Write-Host "Wrote $wslConfig"

powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex scheme_current sub_buttons lidaction 0
powercfg /setactive scheme_current
Write-Host "AC sleep and hibernate off, lid close does nothing."

$action = New-ScheduledTaskAction -Execute "wsl.exe" -Argument "-d Ubuntu --exec sleep infinity"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName "Start WSL Ubuntu" -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
Write-Host "Logon task 'Start WSL Ubuntu' keeps Ubuntu running. Leave its console window open."

$tailscale = Get-Command tailscale -ErrorAction SilentlyContinue
if ($tailscale) {
  & tailscale serve --bg https / http://127.0.0.1:8080
  Write-Host "tailscale serve is pointed at http://127.0.0.1:8080"
} else {
  Write-Host "Tailscale CLI is not on PATH. After the Windows health check:"
  Write-Host "  tailscale serve --bg https / http://127.0.0.1:8080"
}
