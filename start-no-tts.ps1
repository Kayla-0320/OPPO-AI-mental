# start-no-tts.ps1 -- thin PowerShell launcher (ASCII only, safe for UTF-8/ANSI console).
# The actual implementation lives in start-no-tts.mjs so that both entry points behave the same.
#
#   .\start-no-tts.ps1
#   .\start-no-tts.ps1 -Status
#   .\start-no-tts.ps1 -Stop
#   .\start-no-tts.ps1 -Force
#   .\start-no-tts.ps1 -DryRun

param(
    [switch]$Status,
    [switch]$Stop,
    [switch]$Force,
    [switch]$DryRun,
    [switch]$SkipDb
)

$forward = @()
if ($Status) { $forward += '--status' }
if ($Stop) { $forward += '--stop' }
if ($Force) { $forward += '--force' }
if ($DryRun) { $forward += '--dry-run' }
if ($SkipDb) { $forward += '--skip-db' }

$script = Join-Path $PSScriptRoot 'start-no-tts.mjs'
& node $script @forward
exit $LASTEXITCODE
