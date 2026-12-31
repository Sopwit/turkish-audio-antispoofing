#requires -Version 5.1
# TUBITAK Turkce ses sahteciligi projesi - Windows tek giris betigi.
#
# Etkilesimli menu (varsayilan, terminal aciksa):
#   Set-ExecutionPolicy -Scope Process Bypass
#   .\setup-windows.ps1
#
# Parametreli kullanim (soru sormadan calisir):
#   .\setup-windows.ps1 -Mode Setup
#   .\setup-windows.ps1 -Mode All -MlaadLimit 20
#   .\setup-windows.ps1 -Mode Datasets -Cv28Archive C:\path\to\cv28_tr
[CmdletBinding()]
param(
    [ValidateSet('All','Setup','Datasets','MLAAD','Check')]
    [string]$Mode = 'Setup',
    [string]$Root,
    [string]$Cv28Archive,
    [ValidateRange(1,10000)]
    [int]$MlaadLimit = 20,
    [switch]$MlaadFull,
    [switch]$IncludeASR,
    [switch]$SkipCommonVoice,
    [switch]$SkipFleurs,
    [switch]$SkipGirenit,
    [switch]$SkipAnilosan,
    [switch]$SkipTurnTurk,
    [switch]$SkipMlaad,
    [switch]$SkipSystemTools,
    [switch]$CpuOnly,
    [switch]$Interactive,
    [switch]$NonInteractive
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not $Root) {
    $Root = (Resolve-Path -LiteralPath $PSScriptRoot).Path
}
$installer = Join-Path $PSScriptRoot 'scripts\install-windows.ps1'
if (-not (Test-Path -LiteralPath $installer -PathType Leaf)) {
    throw "Kurulum betigi bulunamadi: $installer"
}

$arguments = @{
    Root = $Root
}
if ($PSBoundParameters.ContainsKey('Mode')) {
    $arguments['Mode'] = $Mode
}
if ($PSBoundParameters.ContainsKey('MlaadLimit')) {
    $arguments['MlaadLimit'] = $MlaadLimit
}
if ($Cv28Archive) {
    $arguments['Cv28Archive'] = $Cv28Archive
}
foreach ($name in @(
    'MlaadFull', 'IncludeASR', 'SkipCommonVoice', 'SkipFleurs',
    'SkipGirenit', 'SkipAnilosan', 'SkipTurnTurk', 'SkipMlaad', 'SkipSystemTools',
    'CpuOnly', 'Interactive', 'NonInteractive'
)) {
    if ((Get-Variable -Name $name -ValueOnly)) {
        $arguments[$name] = $true
    }
}

# If invoked with no explicit flags in an interactive shell, enable menu mode
$hasExplicit = ($PSBoundParameters.Count -gt 0)
$isInputRedirected = try { [Console]::IsInputRedirected } catch { $true }
if (-not $NonInteractive -and -not $Interactive -and -not $hasExplicit -and [Environment]::UserInteractive -and -not $isInputRedirected) {
    $arguments['Interactive'] = $true
}

$global:LASTEXITCODE = 0
& $installer @arguments
$exitCode = if (Test-Path variable:global:LASTEXITCODE) { [int]$global:LASTEXITCODE } else { 0 }
if ($exitCode -ne 0) {
    throw "Windows kurulum betigi basarisiz oldu (kod=$exitCode)."
}
