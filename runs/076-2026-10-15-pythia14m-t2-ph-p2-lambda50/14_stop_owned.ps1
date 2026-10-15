param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notin @('run076-training-a-001','run076-latency-001')) { throw 'Invalid owned identity' }
$run076Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run076Raw = & $run076Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run076Target = $run076Raw | ConvertFrom-Json
 if ($run076Target.id -ne $PodId -or $run076Target.name -ne $ExpectedName) { throw 'Identity mismatch' }
 return $run076Target
}
for ($run076Try=1; $run076Try -le 5; $run076Try++) {
 try {
  $run076Before = Read-Target
  if ($run076Before.status -notin @('EXITED','STOPPED') -and $run076Before.desiredStatus -notin @('EXITED','STOPPED')) {
   $run076Stop = & $run076Cli pod stop $PodId
   if ($LASTEXITCODE -ne 0) { throw 'Provider stop failed' }
  }
  $run076After = Read-Target
  if ($run076After.status -notin @('EXITED','STOPPED') -and $run076After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId $([DateTimeOffset]::UtcNow.ToString('o')); volume retained"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run076Try $PodId $([DateTimeOffset]::UtcNow.ToString('o'))"
  Start-Sleep -Seconds 15
 }
}
exit 1
