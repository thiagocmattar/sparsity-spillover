param(
 [Parameter(Mandatory=$true)][ValidateRange(3,100)][int]$Index,
 [ValidateRange(1,600)][int]$Seconds = 600
)
$ErrorActionPreference = 'Stop'
Start-Sleep -Seconds $Seconds
$run075Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$run075Python = Join-Path $run075Repo '.venv/Scripts/python.exe'
$env:PYTHONPATH = Join-Path $run075Repo 'src'
$run075Status = & $run075Python -u (Join-Path $PSScriptRoot '10_remote.py') command --role training-a --command-file (Join-Path $PSScriptRoot 'prelaunch/status-001.sh')
if ($LASTEXITCODE -ne 0) { throw 'Read-only status failed' }
$run075Tag = '{0:d3}' -f $Index
$run075Target = Join-Path $PSScriptRoot "prelaunch/status-$run075Tag.json"
if (Test-Path -LiteralPath $run075Target) { throw 'Refuse to replace closed status' }
[IO.File]::WriteAllText($run075Target, ($run075Status -join "`n"), [Text.UTF8Encoding]::new($false))
Write-Output $run075Status
$run075Lease = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/lease-training-a-001.json') -Raw | ConvertFrom-Json
$run075TaskName = "Run075-Stop-training-a-001-$($run075Lease.pod.id)"
$run075Guard = Get-ScheduledTask -TaskName $run075TaskName
if ($run075Guard.State -notin @('Ready','Running') -or $run075Guard.Actions.Arguments -notlike "*-PodId `"$($run075Lease.pod.id)`"*") { throw 'Independent scheduled guard is missing or differs' }
$run075GuardRead = @{task_name=$run075TaskName;state=$run075Guard.State.ToString();read_utc=[DateTimeOffset]::UtcNow.ToString('o');start_boundary=$run075Guard.Triggers[0].StartBoundary;declared_deadline_utc=$run075Lease.deadline_utc;wake_to_run=$run075Guard.Settings.WakeToRun;start_when_available=$run075Guard.Settings.StartWhenAvailable}
[IO.File]::WriteAllText((Join-Path $PSScriptRoot "prelaunch/guard-check-$run075Tag.json"), ($run075GuardRead | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
Write-Output "SCHEDULED_GUARD $($run075Guard.State) $($run075Lease.deadline_utc)"
