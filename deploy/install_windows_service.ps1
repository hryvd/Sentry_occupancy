<#
.SYNOPSIS
  Install or remove SENTRY Parking AI Studio as an auto-starting headless Windows Server background task.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File deploy\install_windows_service.ps1 -Port 8080 -Token "MY_SECRET"
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File deploy\install_windows_service.ps1 -Uninstall
#>
param(
    [string]$ExePath = "",
    [string]$HostAddr = "0.0.0.0",
    [int]$Port = 8080,
    [string]$Token = "",
    [string]$DataDir = "$env:ProgramData\SENTRY_Parking_Studio",
    [switch]$Uninstall
)

$TaskName = "SENTRY_Parking_Studio_Server"

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Removed scheduled server task '$TaskName'."
    exit 0
}

if (-not $ExePath) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $Candidates = @(
        (Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $ScriptDir))) "SENTRY_Parking_Studio.exe"),
        (Join-Path (Split-Path -Parent $ScriptDir) "SENTRY_Parking_Studio.exe")
    )
    foreach ($c in $Candidates) {
        if (Test-Path $c) { $ExePath = (Resolve-Path $c).Path; break }
    }
}

if (-not $ExePath -or -not (Test-Path $ExePath)) {
    Write-Error "Could not locate SENTRY_Parking_Studio.exe. Pass -ExePath explicitly."
    exit 1
}

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
$ArgsList = "--server --host $HostAddr --port $Port --data-dir `"$DataDir`""
if ($Token) { $ArgsList = "$ArgsList --token `"$Token`"" }

$Action = New-ScheduledTaskAction -Execute $ExePath -Argument $ArgsList -WorkingDirectory (Split-Path -Parent $ExePath)
$Trigger = New-ScheduledTaskTrigger -AtStartup
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Days 0)

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "SENTRY Parking AI & 3-Camera CCTV Studio Server" -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName

Write-Host "Installed & started '$TaskName' -> http://${HostAddr}:${Port}/index.html"
Write-Host "Health probe: http://127.0.0.1:${Port}/healthz"
