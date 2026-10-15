param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][ValidateSet('training-a','latency')][string]$Role,
 [string]$RunpodctlPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -ne "run076-$Role-001" -or $DeadlineUtc -le [DateTimeOffset]::UtcNow) { throw 'Invalid future owned deadline' }
$run076Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if (-not $RunpodctlPath) { $RunpodctlPath = Join-Path $run076Root 'tmp/runpodctl-v2.15.0.exe' }
$run076Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
$run076Raw = & $run076Cli pod get $PodId
if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
$run076Target = $run076Raw | ConvertFrom-Json
if ($run076Target.id -ne $PodId -or $run076Target.name -ne $ExpectedName) { throw 'Owned identity differs' }
$run076TaskName = "Run076-Stop-$Role-001-$PodId"
$run076StopFile = Join-Path $PSScriptRoot '14_stop_owned.ps1'
$run076Log = Join-Path $PSScriptRoot "prelaunch/guard-$Role.log"
$run076Args = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + $run076StopFile + '" -PodId "' + $PodId + '" -ExpectedName "' + $ExpectedName + '" -RunpodctlPath "' + $run076Cli + '" -LogPath "' + $run076Log + '"'
$run076Action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $run076Args
$run076Trigger = New-ScheduledTaskTrigger -Once -At $DeadlineUtc.LocalDateTime
$run076User = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$run076Principal = New-ScheduledTaskPrincipal -UserId $run076User -LogonType Interactive -RunLevel Limited
$run076Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$null = Register-ScheduledTask -TaskName $run076TaskName -Action $run076Action -Trigger $run076Trigger -Principal $run076Principal -Settings $run076Settings
$run076Task = Get-ScheduledTask -TaskName $run076TaskName
if ($run076Task.Actions.Arguments -ne $run076Args -or $run076Task.State -ne 'Ready') { throw 'Scheduled task read-back differs' }
Export-ScheduledTask -TaskName $run076TaskName | Set-Content -LiteralPath (Join-Path $PSScriptRoot "prelaunch/guard-$Role.xml") -Encoding UTF8
@{task_name=$run076TaskName;pod_id=$PodId;deadline_utc=$DeadlineUtc.ToString('o');state='Ready';executor='Windows Task Scheduler; independent of Codex process';limitations='Requires workstation logged on/available; WakeToRun and StartWhenAvailable enabled'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PSScriptRoot "prelaunch/guard-$Role.json") -Encoding UTF8
Write-Output "SCHEDULED $run076TaskName $($DeadlineUtc.ToString('o'))"
