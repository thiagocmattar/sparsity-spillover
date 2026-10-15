param(
 [Parameter(Mandatory=$true)][ValidateRange(3,100)][int]$Index,
 [ValidateRange(1,600)][int]$Seconds = 600
)
$ErrorActionPreference = 'Stop'
Start-Sleep -Seconds $Seconds
$run076Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$run076Python = Join-Path $run076Repo '.venv/Scripts/python.exe'
$env:PYTHONPATH = Join-Path $run076Repo 'src'
$run076Status = & $run076Python -u (Join-Path $PSScriptRoot '10_remote.py') command --role training-a --command-file (Join-Path $PSScriptRoot 'prelaunch/status-001.sh')
if ($LASTEXITCODE -ne 0) { throw 'Read-only status failed' }
$run076Tag = '{0:d3}' -f $Index
$run076Target = Join-Path $PSScriptRoot "prelaunch/status-$run076Tag.json"
if (Test-Path -LiteralPath $run076Target) { throw 'Refuse to replace closed status' }
[IO.File]::WriteAllText($run076Target, ($run076Status -join "`n"), [Text.UTF8Encoding]::new($false))
Write-Output $run076Status
$run076Lease = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/lease-training-a-001.json') -Raw | ConvertFrom-Json
$run076TaskName = "Run076-Stop-training-a-001-$($run076Lease.pod.id)"
$run076Guard = Get-ScheduledTask -TaskName $run076TaskName
if ($run076Guard.State -notin @('Ready','Running') -or $run076Guard.Actions.Arguments -notlike "*-PodId `"$($run076Lease.pod.id)`"*") { throw 'Independent scheduled guard is missing or differs' }
$run076GuardRead = @{task_name=$run076TaskName;state=$run076Guard.State.ToString();read_utc=[DateTimeOffset]::UtcNow.ToString('o');start_boundary=$run076Guard.Triggers[0].StartBoundary;declared_deadline_utc=$run076Lease.deadline_utc;wake_to_run=$run076Guard.Settings.WakeToRun;start_when_available=$run076Guard.Settings.StartWhenAvailable}
[IO.File]::WriteAllText((Join-Path $PSScriptRoot "prelaunch/guard-check-$run076Tag.json"), ($run076GuardRead | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
Write-Output "SCHEDULED_GUARD $($run076Guard.State) $($run076Lease.deadline_utc)"
