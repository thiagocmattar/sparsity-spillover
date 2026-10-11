param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notlike 'run071-*') { throw 'Invalid scoped identity' }
$run071Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run071Raw = & $run071Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run071Target = $run071Raw | ConvertFrom-Json
 if ($run071Target.name -ne $ExpectedName) { throw 'Name mismatch' }
 return $run071Target
}
$null = Read-Target
Add-Content -LiteralPath $LogPath -Value "ARMED $PodId deadline $($DeadlineUtc.ToString('o'))"
while ([DateTimeOffset]::UtcNow -lt $DeadlineUtc) {
 $run071Seconds = [Math]::Min(60, [Math]::Max(1, ($DeadlineUtc-[DateTimeOffset]::UtcNow).TotalSeconds))
 Start-Sleep -Seconds $run071Seconds
}
for ($run071Try=1; $run071Try -le 5; $run071Try++) {
 try {
  $null = Read-Target
  & $run071Cli pod stop $PodId
  if ($LASTEXITCODE -ne 0) { throw 'Stop failed' }
  $run071After = Read-Target
  if ($run071After.status -notin @('EXITED','STOPPED') -and $run071After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId; volume retained for retrieval"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run071Try stop $PodId"
  Start-Sleep -Seconds 15
 }
}
exit 1
