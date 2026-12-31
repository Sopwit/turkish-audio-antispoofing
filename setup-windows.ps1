#requires -Version 5.1
# TUBITAK Turkce ses sahteciligi projesi - Windows tek giris betigi.
#
# PowerShell:
#   Set-ExecutionPolicy -Scope Process Bypass
#   .\setup-windows.ps1
#
# Istege bagli parametreler mevcut ayrintili betige aktarilir:
#   .\setup-windows.ps1 -Mode Setup
#   .\setup-windows.ps1 -Mode All -MlaadLimit 20
[CmdletBinding()]
param(
    [ValidateSet('All','Setup','Datasets','MLAAD','Check')]
    [string]$Mode = 'All',
    [string]$Root,
    [ValidateRange(1,10000)]
    [int]$MlaadLimit = 20,
    [switch]$MlaadFull,
    [switch]$IncludeASR,
    [switch]$SkipCommonVoice,
    [switch]$SkipFleurs,
    [switch]$SkipGirenit,
    [switch]$SkipAnilosan,
    [switch]$SkipMlaad,
    [switch]$SkipSystemTools,
    [switch]$CpuOnly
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
    Mode = $Mode
    Root = $Root
    MlaadLimit = $MlaadLimit
}
foreach ($name in @(
    'MlaadFull', 'IncludeASR', 'SkipCommonVoice', 'SkipFleurs',
    'SkipGirenit', 'SkipAnilosan', 'SkipMlaad', 'SkipSystemTools', 'CpuOnly'
)) {
    if ((Get-Variable -Name $name -ValueOnly)) {
        $arguments[$name] = $true
    }
}

$global:LASTEXITCODE = 0
& $installer @arguments
$exitCode = if (Test-Path variable:global:LASTEXITCODE) { [int]$global:LASTEXITCODE } else { 0 }
if ($exitCode -ne 0) {
    throw "Windows kurulum betigi basarisiz oldu (kod=$exitCode)."
}
