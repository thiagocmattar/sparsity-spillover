param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][ValidateSet('low-threshold')][string]$Role,
 [string]$RunpodctlPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -ne "run077-$Role-001" -or $DeadlineUtc -le [DateTimeOffset]::UtcNow) { throw 'Invalid future owned deadline' }
$run077Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if (-not $RunpodctlPath) { $RunpodctlPath = Join-Path $run077Root 'tmp/runpodctl-v3.1.0.exe' }
$run077Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
$run077Raw = & $run077Cli pod get $PodId
if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
$run077Target = $run077Raw | ConvertFrom-Json
if ($run077Target.id -ne $PodId -or $run077Target.name -ne $ExpectedName) { throw 'Owned identity differs' }
$run077TaskName = "Run077-Stop-$Role-001-$PodId"
$run077StopFile = Join-Path $PSScriptRoot '14_stop_owned.ps1'
$run077Log = Join-Path $PSScriptRoot "prelaunch/guard-$Role.log"
$run077Args = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + $run077StopFile + '" -PodId "' + $PodId + '" -ExpectedName "' + $ExpectedName + '" -RunpodctlPath "' + $run077Cli + '" -LogPath "' + $run077Log + '"'
$run077Action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $run077Args
$run077Trigger = New-ScheduledTaskTrigger -Once -At $DeadlineUtc.LocalDateTime
$run077User = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$run077Principal = New-ScheduledTaskPrincipal -UserId $run077User -LogonType Interactive -RunLevel Limited
$run077Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$null = Register-ScheduledTask -TaskName $run077TaskName -Action $run077Action -Trigger $run077Trigger -Principal $run077Principal -Settings $run077Settings
$run077Task = Get-ScheduledTask -TaskName $run077TaskName
if ($run077Task.Actions.Arguments -ne $run077Args -or $run077Task.State -ne 'Ready') { throw 'Scheduled task read-back differs' }
Export-ScheduledTask -TaskName $run077TaskName | Set-Content -LiteralPath (Join-Path $PSScriptRoot "prelaunch/guard-$Role.xml") -Encoding UTF8
@{task_name=$run077TaskName;pod_id=$PodId;deadline_utc=$DeadlineUtc.ToString('o');state='Ready';executor='Windows Task Scheduler; independent of Codex process';limitations='Requires workstation logged on/available; WakeToRun and StartWhenAvailable enabled'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PSScriptRoot "prelaunch/guard-$Role.json") -Encoding UTF8
Write-Output "SCHEDULED $run077TaskName $($DeadlineUtc.ToString('o'))"
