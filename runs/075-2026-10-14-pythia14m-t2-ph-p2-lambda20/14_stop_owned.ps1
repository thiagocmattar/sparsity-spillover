param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notin @('run075-training-a-001','run075-latency-001')) { throw 'Invalid owned identity' }
$run075Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run075Raw = & $run075Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run075Target = $run075Raw | ConvertFrom-Json
 if ($run075Target.id -ne $PodId -or $run075Target.name -ne $ExpectedName) { throw 'Identity mismatch' }
 return $run075Target
}
for ($run075Try=1; $run075Try -le 5; $run075Try++) {
 try {
  $run075Before = Read-Target
  if ($run075Before.status -notin @('EXITED','STOPPED') -and $run075Before.desiredStatus -notin @('EXITED','STOPPED')) {
   $run075Stop = & $run075Cli pod stop $PodId
   if ($LASTEXITCODE -ne 0) { throw 'Provider stop failed' }
  }
  $run075After = Read-Target
  if ($run075After.status -notin @('EXITED','STOPPED') -and $run075After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId $([DateTimeOffset]::UtcNow.ToString('o')); volume retained"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run075Try $PodId $([DateTimeOffset]::UtcNow.ToString('o'))"
  Start-Sleep -Seconds 15
 }
}
exit 1
