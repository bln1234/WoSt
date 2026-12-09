param(
    [ValidateSet('gl', 'null')][string]$Viewer = 'gl',
    [ValidateSet('decomposed', 'wavefront')][string]$Solver = 'decomposed',
    [string]$Device = 'cuda:0',
    [int]$Frames = 0,
    [int]$ThermalWidth = 640,
    [int]$ThermalHeight = 480,
    [int]$DecompGrid = 28,
    [int]$WalksPerFrame = 2,
    [int]$StepsPerFrame = 4,
    [double]$Rpm = 16,
    [double]$SunElevation = 14,
    [double]$SunAzimuth = -108,
    [switch]$Show3DThermal,
    [switch]$AutoDrive,
    [switch]$FreeCamera,
    [switch]$RunBenchmarks,
    [string]$PythonExe = 'python'
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Viewer -eq 'null' -and $Frames -eq 0) { $Frames = 60 }
    $runArgs = @(
        '-m', 'newton.examples', 'robot_walkin_robin_lunar',
        '--viewer', $Viewer,
        '--solver', $Solver,
        '--device', $Device,
        '--num-frames', "$Frames",
        '--thermal-width', "$ThermalWidth",
        '--thermal-height', "$ThermalHeight",
        '--decomp-grid', "$DecompGrid",
        '--walks-per-frame', "$WalksPerFrame",
        '--steps-per-frame', "$StepsPerFrame",
        '--rpm', "$Rpm",
        '--sun-elevation', "$SunElevation",
        '--sun-azimuth', "$SunAzimuth"
    )
    if ($Show3DThermal) { $runArgs += '--show-3d-thermal' }
    if ($AutoDrive) { $runArgs += '--auto-drive' }
    if ($FreeCamera) { $runArgs += '--free-camera' }
    if ($RunBenchmarks) { $runArgs += '--run-benchmarks' }
    & $PythonExe @runArgs
    if ($LASTEXITCODE -ne 0) { throw "Walkin' Robin Lunar Rover scene failed (exit $LASTEXITCODE)" }
}
finally {
    Pop-Location
}
