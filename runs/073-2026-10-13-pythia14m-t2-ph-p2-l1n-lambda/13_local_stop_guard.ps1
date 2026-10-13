param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notlike 'run073-*') { throw 'Invalid scoped identity' }
$run073Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run073Raw = & $run073Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run073Target = $run073Raw | ConvertFrom-Json
 if ($run073Target.name -ne $ExpectedName) { throw 'Name mismatch' }
 return $run073Target
}
$null = Read-Target
Add-Content -LiteralPath $LogPath -Value "ARMED $PodId deadline $($DeadlineUtc.ToString('o'))"
while ([DateTimeOffset]::UtcNow -lt $DeadlineUtc) {
 $run073Seconds = [Math]::Min(60, [Math]::Max(1, ($DeadlineUtc-[DateTimeOffset]::UtcNow).TotalSeconds))
 Start-Sleep -Seconds $run073Seconds
}
for ($run073Try=1; $run073Try -le 5; $run073Try++) {
 try {
  $null = Read-Target
  & $run073Cli pod stop $PodId
  if ($LASTEXITCODE -ne 0) { throw 'Stop failed' }
  $run073After = Read-Target
  if ($run073After.status -notin @('EXITED','STOPPED') -and $run073After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId; volume retained for retrieval"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run073Try stop $PodId"
  Start-Sleep -Seconds 15
 }
}
exit 1
