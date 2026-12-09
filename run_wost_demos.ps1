param(
    [Parameter(Position = 0)]
    [ValidateSet(
        'lunar_dust',
        'lightning_rod',
        'sss_bunny',
        'sss_dragon',
        'sss_candle',
        'microfluidics',
        'porous_dye', 'anymal_maze'
    )]
    [string]$Demo = 'sss_bunny',
    [ValidateSet('gl', 'null')]
    [string]$Viewer = 'gl',
    [string]$Device = 'cuda:0',
    [int]$Frames = 0,
    [string]$PythonExe = 'python'
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Viewer -eq 'null' -and $Frames -eq 0) { $Frames = 30 }
    $extra = @()
    switch ($Demo) {
        'lunar_dust'    { $example = 'wost_lunar_dust' }
        'lightning_rod' { $example = 'wost_lightning_rod' }
        'sss_bunny'     { $example = 'wost_sss_statue'; $extra = @('--mesh', 'bunny') }
        'sss_dragon'    { $example = 'wost_sss_statue'; $extra = @('--mesh', 'dragon') }
        'sss_candle'    { $example = 'wost_sss_candle' }
        'microfluidics' { $example = 'wost_microfluidics' }
        'porous_dye', 'anymal_maze'    { $example = 'wost_porous_dye' }
    }
    $runArgs = @('-m', 'newton.examples', $example, '--viewer', $Viewer, '--device', $Device, '--num-frames', "$Frames") + $extra
    & $PythonExe @runArgs
    if ($LASTEXITCODE -ne 0) { throw "Demo '$Demo' failed (exit $LASTEXITCODE)" }
}
finally {
    Pop-Location
}
