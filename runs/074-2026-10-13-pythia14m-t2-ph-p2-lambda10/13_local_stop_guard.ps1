param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notlike 'run074-*') { throw 'Invalid scoped identity' }
$run074Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run074Raw = & $run074Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run074Target = $run074Raw | ConvertFrom-Json
 if ($run074Target.name -ne $ExpectedName) { throw 'Name mismatch' }
 return $run074Target
}
$null = Read-Target
Add-Content -LiteralPath $LogPath -Value "ARMED $PodId deadline $($DeadlineUtc.ToString('o'))"
while ([DateTimeOffset]::UtcNow -lt $DeadlineUtc) {
 $run074Seconds = [Math]::Min(600, [Math]::Max(1, ($DeadlineUtc-[DateTimeOffset]::UtcNow).TotalSeconds))
 Start-Sleep -Seconds $run074Seconds
}
for ($run074Try=1; $run074Try -le 5; $run074Try++) {
 try {
  $null = Read-Target
  & $run074Cli pod stop $PodId
  if ($LASTEXITCODE -ne 0) { throw 'Stop failed' }
  $run074After = Read-Target
  if ($run074After.status -notin @('EXITED','STOPPED') -and $run074After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId; volume retained for retrieval"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run074Try stop $PodId"
  Start-Sleep -Seconds 15
 }
}
exit 1
