param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notin @('run074-training-a-001','run074-latency-001')) { throw 'Invalid owned identity' }
$run074Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run074Raw = & $run074Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run074Target = $run074Raw | ConvertFrom-Json
 if ($run074Target.id -ne $PodId -or $run074Target.name -ne $ExpectedName) { throw 'Identity mismatch' }
 return $run074Target
}
for ($run074Try=1; $run074Try -le 5; $run074Try++) {
 try {
  $run074Before = Read-Target
  if ($run074Before.status -notin @('EXITED','STOPPED') -and $run074Before.desiredStatus -notin @('EXITED','STOPPED')) {
   $run074Stop = & $run074Cli pod stop $PodId
   if ($LASTEXITCODE -ne 0) { throw 'Provider stop failed' }
  }
  $run074After = Read-Target
  if ($run074After.status -notin @('EXITED','STOPPED') -and $run074After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId $([DateTimeOffset]::UtcNow.ToString('o')); volume retained"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run074Try $PodId $([DateTimeOffset]::UtcNow.ToString('o'))"
  Start-Sleep -Seconds 15
 }
}
exit 1
