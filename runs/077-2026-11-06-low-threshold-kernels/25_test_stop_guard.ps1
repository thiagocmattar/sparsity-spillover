$ErrorActionPreference = 'Stop'
$run077ProbeDir = Join-Path $PSScriptRoot 'prelaunch/guard-test'
$null = New-Item -ItemType Directory -Path $run077ProbeDir
$run077MockCli = Join-Path $run077ProbeDir 'mock-cli.ps1'
@'
param([string]$Group,[string]$Action,[string]$PodId)
$ErrorActionPreference = 'Stop'
if ($Group -ne 'pod' -or $PodId -ne 'mock77') { throw 'Mock target mismatch' }
$statePath = Join-Path $PSScriptRoot 'state.json'
$state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
if ($Action -eq 'stop') {
 $state.status = 'EXITED'
 $state | ConvertTo-Json | Set-Content -LiteralPath $statePath
} elseif ($Action -ne 'get') { throw 'Unexpected mock action' }
$global:LASTEXITCODE = 0
$state | ConvertTo-Json -Compress
'@ | Set-Content -LiteralPath $run077MockCli -Encoding UTF8
@{id='mock77';name='run077-low-threshold-001';status='RUNNING'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $run077ProbeDir 'state.json')
$run077Deadline = [DateTimeOffset]::UtcNow.AddSeconds(15)
& (Join-Path $PSScriptRoot '13_local_stop_guard.ps1') -PodId 'mock77' -ExpectedName 'run077-low-threshold-001' -DeadlineUtc $run077Deadline -Role 'low-threshold' -RunpodctlPath $run077MockCli
$run077TaskName = 'Run077-Stop-low-threshold-001-mock77'
try {
 Start-Sleep -Seconds 25
 $run077State = Get-Content -LiteralPath (Join-Path $run077ProbeDir 'state.json') -Raw | ConvertFrom-Json
 $run077Info = Get-ScheduledTaskInfo -TaskName $run077TaskName
 if ($run077State.status -ne 'EXITED' -or $run077Info.LastTaskResult -ne 0) { throw 'Independent stop/read-back failed' }
 $run077Result = @{status='passed';scope='Independent Windows Task Scheduler executes the production stop/read-back script against a local mock CLI; no RunPod mutation';deadline_utc=$run077Deadline.ToString('o');last_task_result=$run077Info.LastTaskResult;observed_mock_status=$run077State.status;limitations='Real provider stop and exact Pod guard are checked only after separately approved launch. Requires workstation logged on/available.'}
 $run077Result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/guard-probe-001.json') -Encoding UTF8
 Move-Item -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/guard-low-threshold.xml') -Destination (Join-Path $PSScriptRoot 'prelaunch/guard-probe-001.xml')
 Move-Item -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/guard-low-threshold.json') -Destination (Join-Path $PSScriptRoot 'prelaunch/guard-probe-task-001.json')
 Write-Output 'Independent scheduled stop, exact target identity and stopped-state read-back passed; no cloud mutation'
} finally {
 Unregister-ScheduledTask -TaskName $run077TaskName -Confirm:$false
}
