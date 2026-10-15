$ErrorActionPreference = 'Stop'
$run076ProbeDir = Join-Path $PSScriptRoot 'prelaunch/guard-test'
$null = New-Item -ItemType Directory -Path $run076ProbeDir
$run076MockCli = Join-Path $run076ProbeDir 'mock-cli.ps1'
@'
param([string]$Group,[string]$Action,[string]$PodId)
$ErrorActionPreference = 'Stop'
if ($Group -ne 'pod' -or $PodId -ne 'mock76') { throw 'Mock target mismatch' }
$statePath = Join-Path $PSScriptRoot 'state.json'
$state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
if ($Action -eq 'stop') {
 $state.status = 'EXITED'
 $state | ConvertTo-Json | Set-Content -LiteralPath $statePath
} elseif ($Action -ne 'get') { throw 'Unexpected mock action' }
$global:LASTEXITCODE = 0
$state | ConvertTo-Json -Compress
'@ | Set-Content -LiteralPath $run076MockCli -Encoding UTF8
@{id='mock76';name='run076-training-a-001';status='RUNNING'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $run076ProbeDir 'state.json')
$run076Deadline = [DateTimeOffset]::UtcNow.AddSeconds(15)
& (Join-Path $PSScriptRoot '13_local_stop_guard.ps1') -PodId 'mock76' -ExpectedName 'run076-training-a-001' -DeadlineUtc $run076Deadline -Role 'training-a' -RunpodctlPath $run076MockCli
$run076TaskName = 'Run076-Stop-training-a-001-mock76'
try {
 Start-Sleep -Seconds 25
 $run076State = Get-Content -LiteralPath (Join-Path $run076ProbeDir 'state.json') -Raw | ConvertFrom-Json
 $run076Info = Get-ScheduledTaskInfo -TaskName $run076TaskName
 if ($run076State.status -ne 'EXITED' -or $run076Info.LastTaskResult -ne 0) { throw 'Independent stop/read-back failed' }
 $run076Result = @{status='passed';scope='Independent Windows Task Scheduler executes the production stop/read-back script against a local mock CLI; no RunPod mutation';deadline_utc=$run076Deadline.ToString('o');last_task_result=$run076Info.LastTaskResult;observed_mock_status=$run076State.status;limitations='Real provider stop and exact Pod guard are checked only after separately approved launch. Requires workstation logged on/available.'}
 $run076Result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/guard-probe-001.json') -Encoding UTF8
 Move-Item -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/guard-training-a.xml') -Destination (Join-Path $PSScriptRoot 'prelaunch/guard-probe-001.xml')
 Move-Item -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/guard-training-a.json') -Destination (Join-Path $PSScriptRoot 'prelaunch/guard-probe-task-001.json')
 Write-Output 'Independent scheduled stop, exact target identity and stopped-state read-back passed; no cloud mutation'
} finally {
 Unregister-ScheduledTask -TaskName $run076TaskName -Confirm:$false
}
