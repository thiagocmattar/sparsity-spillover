param(
 [Parameter(Mandatory=$true)][string]$PodId,
 [Parameter(Mandatory=$true)][string]$ExpectedName,
 [Parameter(Mandatory=$true)][DateTimeOffset]$DeadlineUtc,
 [Parameter(Mandatory=$true)][string]$RunpodctlPath,
 [Parameter(Mandatory=$true)][string]$LogPath
)
$ErrorActionPreference = 'Stop'
if ($PodId -notmatch '^[a-z0-9]+$' -or $ExpectedName -notlike 'run070-*') { throw 'Invalid scoped identity' }
$run070Cli = (Resolve-Path -LiteralPath $RunpodctlPath).Path
function Read-Target {
 $run070Raw = & $run070Cli pod get $PodId
 if ($LASTEXITCODE -ne 0) { throw 'Pod lookup failed' }
 $run070Target = $run070Raw | ConvertFrom-Json
 if ($run070Target.name -ne $ExpectedName) { throw 'Name mismatch' }
 return $run070Target
}
$null = Read-Target
Add-Content -LiteralPath $LogPath -Value "ARMED $PodId deadline $($DeadlineUtc.ToString('o'))"
while ([DateTimeOffset]::UtcNow -lt $DeadlineUtc) {
 $run070Seconds = [Math]::Min(60, [Math]::Max(1, ($DeadlineUtc-[DateTimeOffset]::UtcNow).TotalSeconds))
 Start-Sleep -Seconds $run070Seconds
}
for ($run070Try=1; $run070Try -le 5; $run070Try++) {
 try {
  $null = Read-Target
  & $run070Cli pod stop $PodId
  if ($LASTEXITCODE -ne 0) { throw 'Stop failed' }
  $run070After = Read-Target
  if ($run070After.status -notin @('EXITED','STOPPED') -and $run070After.desiredStatus -notin @('EXITED','STOPPED')) { throw 'Stop unconfirmed' }
  Add-Content -LiteralPath $LogPath -Value "STOP_CONFIRMED $PodId; volume retained for retrieval"
  exit 0
 } catch {
  Add-Content -LiteralPath $LogPath -Value "RETRY $run070Try stop $PodId"
  Start-Sleep -Seconds 15
 }
}
exit 1
