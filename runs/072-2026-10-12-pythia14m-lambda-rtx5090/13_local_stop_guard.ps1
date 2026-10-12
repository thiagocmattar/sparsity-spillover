param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notlike 'run072-*') { throw 'Invalid scoped identity' }
$run072Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run072Raw = & $run072Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run072Target = $run072Raw | ConvertFrom-Json
 if ($run072Target.name -ne $ExpectedName) { throw 'Name mismatch' }
 return $run072Target
}
$null = Read-Target
Add-Content -LiteralPath $LogPath -Value "ARMED $PodId deadline $($DeadlineUtc.ToString('o'))"
while ([DateTimeOffset]::UtcNow -lt $DeadlineUtc) {
 $run072Seconds = [Math]::Min(60, [Math]::Max(1, ($DeadlineUtc-[DateTimeOffset]::UtcNow).TotalSeconds))
 Start-Sleep -Seconds $run072Seconds
}
for ($run072Try=1; $run072Try -le 5; $run072Try++) {
 try {
  $null = Read-Target
  & $run072Cli pod stop $PodId
  if ($LASTEXITCODE -ne 0) { throw 'Stop failed' }
  $run072After = Read-Target
  if ($run072After.status -notin @('EXITED','STOPPED') -and $run072After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId; volume retained for retrieval"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run072Try stop $PodId"
  Start-Sleep -Seconds 15
 }
}
exit 1
