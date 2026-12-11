param(
    [string]$PythonPath = 'D:/Users/anaconda_ts/python.exe',
    [switch]$Replay
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $PythonPath -X utf8 -m unittest `
        hotpot_improvements_20261211.test_evidence_state_features `
        hotpot_improvements_20261211.test_short_guidance `
        hotpot_improvements_20261211.test_offline_replay -v
    if ($LASTEXITCODE -ne 0) { throw 'Offline checks failed.' }
    if ($Replay) {
        & $PythonPath -X utf8 -m hotpot_improvements_20261211.offline_replay
        if ($LASTEXITCODE -ne 0) { throw 'Public trajectory replay failed.' }
    }
} finally {
    Pop-Location
}
