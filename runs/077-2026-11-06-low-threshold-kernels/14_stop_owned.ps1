param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notin @('run077-low-threshold-001')) { throw 'Invalid owned identity' }
$run077Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run077Raw = & $run077Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run077Target = $run077Raw | ConvertFrom-Json
 if ($run077Target.id -ne $PodId -or $run077Target.name -ne $ExpectedName) { throw 'Identity mismatch' }
 return $run077Target
}
for ($run077Try=1; $run077Try -le 5; $run077Try++) {
 try {
  $run077Before = Read-Target
  if ($run077Before.status -notin @('EXITED','STOPPED') -and $run077Before.desiredStatus -notin @('EXITED','STOPPED')) {
   $run077Stop = & $run077Cli pod stop $PodId
   if ($LASTEXITCODE -ne 0) { throw 'Provider stop failed' }
  }
  $run077After = Read-Target
  if ($run077After.status -notin @('EXITED','STOPPED') -and $run077After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId $([DateTimeOffset]::UtcNow.ToString('o')); volume retained"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run077Try $PodId $([DateTimeOffset]::UtcNow.ToString('o'))"
  Start-Sleep -Seconds 15
 }
}
exit 1
