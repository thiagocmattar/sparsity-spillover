param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][ValidateSet('training-a','latency')][string]$Role
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -ne "run074-$Role-001" -or $DeadlineUtc -le [DateTimeOffset]::UtcNow) { throw 'Invalid future owned deadline' }
$run074Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path
$run074Cli = (Resolve-Path -LiteralPath (Join-Path $run074Root 'tmp/runpodctl-v2.15.0.exe')).Path
$run074Raw = & $run074Cli pod get $PodId
if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
$run074Target = $run074Raw | ConvertFrom-Json
if ($run074Target.id -ne $PodId -or $run074Target.name -ne $ExpectedName) { throw 'Owned identity differs' }
$run074TaskName = "Run074-Stop-$Role-003-$PodId"
$run074StopFile = Join-Path $PSScriptRoot '01_stop_owned.ps1'
$run074Log = Join-Path $PSScriptRoot "guard-$Role.log"
$run074Args = '-NoProfile -NonInteractive -WindowStyle Hidden -File "' + $run074StopFile + '" -PodId "' + $PodId + '" -ExpectedName "' + $ExpectedName + '" -RunpodctlPath "' + $run074Cli + '" -LogPath "' + $run074Log + '"'
$run074Action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $run074Args
$run074Trigger = New-ScheduledTaskTrigger -Once -At $DeadlineUtc.LocalDateTime
$run074User = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$run074Principal = New-ScheduledTaskPrincipal -UserId $run074User -LogonType Interactive -RunLevel Limited
$run074Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes 5)
$null = Register-ScheduledTask -TaskName $run074TaskName -Action $run074Action -Trigger $run074Trigger -Principal $run074Principal -Settings $run074Settings
$run074Task = Get-ScheduledTask -TaskName $run074TaskName
if ($run074Task.Actions.Arguments -ne $run074Args -or $run074Task.State -ne 'Ready') { throw 'Scheduled task read-back differs' }
Export-ScheduledTask -TaskName $run074TaskName | Set-Content -LiteralPath (Join-Path $PSScriptRoot "guard-$Role.xml") -Encoding UTF8
@{task_name=$run074TaskName;pod_id=$PodId;deadline_utc=$DeadlineUtc.ToString('o');state='Ready';executor='Windows Task Scheduler; independent of Codex process';limitations='Requires workstation logged on/available; WakeToRun and StartWhenAvailable enabled'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PSScriptRoot "guard-$Role.json") -Encoding UTF8
Write-Output "SCHEDULED $run074TaskName $($DeadlineUtc.ToString('o'))"
