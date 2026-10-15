param(
 [Parameter(Mandatory=$true)][ValidateRange(1,30)][int]$Index,
 [ValidateRange(1,600)][int]$Seconds=600
)
$ErrorActionPreference='Stop'
Start-Sleep -Seconds $Seconds
$run075Repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$env:PYTHONPATH=Join-Path $run075Repo 'src'
$run075Python=Join-Path $run075Repo '.venv/Scripts/python.exe'
$run075Status=& $run075Python -u (Join-Path $PSScriptRoot '10_remote.py') command --role latency --command-file (Join-Path $PSScriptRoot 'prelaunch/latency-status-001.sh')
if($LASTEXITCODE -ne 0){throw 'Read-only latency status failed'}
$run075Tag='{0:d3}' -f $Index
$run075Target=Join-Path $PSScriptRoot "prelaunch/latency-status-$run075Tag.json"
if(Test-Path -LiteralPath $run075Target){throw 'Refuse to replace closed status'}
[IO.File]::WriteAllText($run075Target,($run075Status -join "`n"),[Text.UTF8Encoding]::new($false))
Write-Output $run075Status
$run075Lease=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'prelaunch/lease-latency-001.json') -Raw | ConvertFrom-Json
$run075Name="Run075-Stop-latency-001-$($run075Lease.pod.id)"
$run075Guard=Get-ScheduledTask -TaskName $run075Name
if($run075Guard.State -notin @('Ready','Running')){throw 'Independent latency guard missing'}
Write-Output "SCHEDULED_GUARD $($run075Guard.State) $($run075Lease.deadline_utc)"
