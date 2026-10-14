param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][ValidateSet('training-a','latency')][string]$Role,
 [string]$RunpodctlPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -ne "run075-$Role-001" -or $DeadlineUtc -le [DateTimeOffset]::UtcNow) { throw 'Invalid future owned deadline' }
$run075Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if (-not $RunpodctlPath) { $RunpodctlPath = Join-Path $run075Root 'tmp/runpodctl-v2.15.0.exe' }
$run075Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
$run075Raw = & $run075Cli pod get $PodId
if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
$run075Target = $run075Raw | ConvertFrom-Json
if ($run075Target.id -ne $PodId -or $run075Target.name -ne $ExpectedName) { throw 'Owned identity differs' }
$run075TaskName = "Run075-Stop-$Role-001-$PodId"
$run075StopFile = Join-Path $PSScriptRoot '14_stop_owned.ps1'
$run075Log = Join-Path $PSScriptRoot "prelaunch/guard-$Role.log"
$run075Args = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + $run075StopFile + '" -PodId "' + $PodId + '" -ExpectedName "' + $ExpectedName + '" -RunpodctlPath "' + $run075Cli + '" -LogPath "' + $run075Log + '"'
$run075Action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $run075Args
$run075Trigger = New-ScheduledTaskTrigger -Once -At $DeadlineUtc.LocalDateTime
$run075User = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$run075Principal = New-ScheduledTaskPrincipal -UserId $run075User -LogonType Interactive -RunLevel Limited
$run075Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$null = Register-ScheduledTask -TaskName $run075TaskName -Action $run075Action -Trigger $run075Trigger -Principal $run075Principal -Settings $run075Settings
$run075Task = Get-ScheduledTask -TaskName $run075TaskName
if ($run075Task.Actions.Arguments -ne $run075Args -or $run075Task.State -ne 'Ready') { throw 'Scheduled task read-back differs' }
Export-ScheduledTask -TaskName $run075TaskName | Set-Content -LiteralPath (Join-Path $PSScriptRoot "prelaunch/guard-$Role.xml") -Encoding UTF8
@{task_name=$run075TaskName;pod_id=$PodId;deadline_utc=$DeadlineUtc.ToString('o');state='Ready';executor='Windows Task Scheduler; independent of Codex process';limitations='Requires workstation logged on/available; WakeToRun and StartWhenAvailable enabled'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PSScriptRoot "prelaunch/guard-$Role.json") -Encoding UTF8
Write-Output "SCHEDULED $run075TaskName $($DeadlineUtc.ToString('o'))"
