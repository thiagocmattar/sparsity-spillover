param(
 [Parameter(Mandatory=$true)][ValidateRange(1,30)][int]$Index,
 [ValidateRange(1,600)][int]$Seconds=600
)
$ErrorActionPreference='Stop'
Start-Sleep -Seconds $Seconds
$run076Repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$env:PYTHONPATH=Join-Path $run076Repo 'src'
$run076Python=Join-Path $run076Repo '.venv/Scripts/python.exe'
$run076Status=& $run076Python -u (Join-Path $PSScriptRoot '10_remote.py') command --role latency --command-file (Join-Path $PSScriptRoot 'prelaunch/latency-status-001.sh')
if($LASTEXITCODE -ne 0){throw 'Read-only latency status failed'}
$run076Tag='{0:d3}' -f $Index
$run076Target=Join-Path $PSScriptRoot "prelaunch/latency-status-$run076Tag.json"
if(Test-Path -LiteralPath $run076Target){throw 'Refuse to replace closed status'}
[IO.File]::WriteAllText($run076Target,($run076Status -join "`n"),[Text.UTF8Encoding]::new($false))
Write-Output $run076Status
$run076Lease=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/lease-latency-001.json') -Raw | ConvertFrom-Json
$run076Name="Run076-Stop-latency-001-$($run076Lease.pod.id)"
$run076Guard=Get-ScheduledTask -TaskName $run076Name
if($run076Guard.State -notin @('Ready','Running')){throw 'Independent latency guard missing'}
Write-Output "SCHEDULED_GUARD $($run076Guard.State) $($run076Lease.deadline_utc)"
