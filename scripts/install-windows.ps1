#requires -Version 5.1
<#
TUBITAK 2209-A | Windows 10/11 x64 | Python 3.14 | AASIST + Turkish datasets

PowerShell (normal user session):
  .\setup-windows.ps1
  For a standalone copy, pass -Root with the desired project folder.
Default non-interactive mode: Setup (environment + AASIST models).
Interactive menu offers Setup, All, Datasets, MLAAD, and Check.
Large optional sources are explicit:
  -MlaadFull       All Turkish MLAAD files (potentially large / slow)
  -IncludeASR      TurkicASR Google Drive archive (optional, not a deepfake detector)
  -CpuOnly         Force CPU PyTorch even if NVIDIA GPU is present

Other examples:
  -Mode Setup
  -Mode Datasets -SkipMlaad
  -Mode MLAAD -MlaadFull
  -Mode Check
  -Mode All -MlaadLimit 30

Rerunnable: existing datasets/files/venv are not removed. Does not install
CUDA Toolkit; CUDA-capable PyTorch wheels bundle necessary CUDA runtime pieces.

Dataset use, permissions and redistribution must be reviewed separately.
#>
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
$ProgressPreference = 'Continue'
$AasistCommit = 'a04c9863f63d44471dde8a6abcb3b082b07cd1d1'

function Normalize-RootPath([string]$PathValue) {
    $resolved = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PathValue)
    $full = [System.IO.Path]::GetFullPath($resolved)
    $pathRoot = [System.IO.Path]::GetPathRoot($full)
    if ($full.Length -gt $pathRoot.Length) {
        $full = $full.TrimEnd('\', '/')
    }
    return $full
}

function Join-NormalizedPath([string]$Base, [string]$Child) {
    $joined = Join-Path $Base $Child
    $full = [System.IO.Path]::GetFullPath($joined)
    $pathRoot = [System.IO.Path]::GetPathRoot($full)
    if ($full.Length -gt $pathRoot.Length) {
        $full = $full.TrimEnd('\', '/')
    }
    return $full
}

if (-not $Root) {
    $repoRoot = Split-Path -Parent $PSScriptRoot
    if (-not $repoRoot -or -not (Test-Path -LiteralPath (Join-Path $repoRoot 'setup-windows.ps1') -PathType Leaf)) {
        throw 'Bagimsiz kurulum icin -Root ile proje klasorunu belirtin.'
    }
    $Root = $repoRoot
}
$Root = Normalize-RootPath $Root
$SourceDir = Join-Path $Root 'aasist-source'
$RuntimeDir = $Root
$DataDir = Join-Path $Root 'dataset'
$RawDir = $DataDir
$ManifestDir = $DataDir
$WeightDir = Join-Path $SourceDir 'models\weights'
$RunDir = Join-Path $Root 'experiments\turkish'
$layoutFile = Join-Path $Root 'project-layout.json'
$repoParent = Split-Path -Parent $Root
$workspaceLayouts = @{'kod' = 'workspace'; '01-kod' = 'legacy_workspace'}
$layoutName = 'standalone'
if ($repoParent) {
    $parentLeaf = Split-Path -Leaf $repoParent
    if ($parentLeaf -and $workspaceLayouts.ContainsKey($parentLeaf)) {
        $layoutName = $workspaceLayouts[$parentLeaf]
    }
}
if (Test-Path -LiteralPath $layoutFile -PathType Leaf) {
    $layouts = Get-Content -Raw -LiteralPath $layoutFile | ConvertFrom-Json
    $layout = $layouts.$layoutName
    $baseDir = if ($layoutName -eq 'standalone') { $Root } else { Split-Path -Parent $repoParent }
    if ($layout -and $baseDir) {
        $RuntimeDir = Join-NormalizedPath $baseDir $layout.runtime
        $DataDir = Join-NormalizedPath $baseDir $layout.data
        $RawDir = Join-NormalizedPath $baseDir $layout.raw
        $ManifestDir = Join-NormalizedPath $baseDir $layout.manifests
        $WeightDir = Join-NormalizedPath $baseDir $layout.weights
        $RunDir = Join-NormalizedPath $baseDir $layout.runs
    }
}
$Venv = Join-Path $RuntimeDir '.venv-aasist-win-py314'
foreach ($legacyName in @('.venv-aasist-py314', '.venv')) {
    $legacyVenv = Join-Path $RuntimeDir $legacyName
    if ((-not (Test-Path -LiteralPath $Venv)) -and
        (Test-Path -LiteralPath (Join-Path $legacyVenv 'pyvenv.cfg') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $legacyVenv 'Scripts\python.exe') -PathType Leaf) -and
        (-not (Test-Path -LiteralPath (Join-Path $legacyVenv 'bin')))) {
        $Venv = $legacyVenv
        break
    }
}
$Py = Join-Path $Venv 'Scripts\python.exe'
$HF = Join-Path $Venv 'Scripts\hf.exe'
$ToolDir = Join-Path $RuntimeDir 'tools'
$LogDir = Join-Path $RuntimeDir 'logs'
$MlaadDest = Join-Path $DataDir 'MLAAD'
$script:DatasetErrors = New-Object System.Collections.Generic.List[string]

$osArch = try {
    ([System.Runtime.InteropServices.RuntimeInformation,mscorlib]::OSArchitecture).ToString()
} catch {
    $rawArch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    switch ($rawArch) {
        'AMD64' { 'X64' }
        'ARM64' { 'Arm64' }
        default { $rawArch }
    }
}
if ($osArch -ne 'X64') {
    throw "Bu kurulum Windows x64 icindir (algilanan=$osArch); Windows ARM64/UTM icin CUDA paketleri uygun degildir."
}

function Info([string]$Message)  { Write-Host "[BILGI] $Message" -ForegroundColor Cyan }
function Good([string]$Message)  { Write-Host "[TAMAM] $Message" -ForegroundColor Green }
function Warn([string]$Message)  { Write-Host "[UYARI] $Message" -ForegroundColor Yellow }
function Prompt-YesNo([string]$Question, [bool]$DefaultYes = $false) {
    $reply = Read-Host $Question
    if ([string]::IsNullOrWhiteSpace($reply)) { return $DefaultYes }
    $norm = $reply.Trim().ToLowerInvariant()
    return ($norm -eq 'e' -or $norm -eq 'evet' -or $norm -eq 'y' -or $norm -eq 'yes')
}
function Export-Cv28Archive([string]$SourceArchive) {
    if (-not (Test-Path -LiteralPath $SourceArchive -PathType Container)) {
        throw "CV28 arsiv klasoru bulunamadi: $SourceArchive"
    }
    foreach ($req in @('train.tsv','dev.tsv','test.tsv','clips')) {
        if (-not (Test-Path -LiteralPath (Join-Path $SourceArchive $req))) {
            throw "CV28 arsiv klasorunde eksik oge: $(Join-Path $SourceArchive $req)"
        }
    }
    $outDir = Join-Path $DataDir 'commonvoice_28_tr_full'
    $manifest = Join-Path $ManifestDir 'protokol-v5\commonvoice_28_full_manifest.jsonl'
    $provenance = Join-Path $ManifestDir 'protokol-v5\commonvoice_28_full_provenance.jsonl'
    if ((Test-Path -LiteralPath $manifest) -or (Test-Path -LiteralPath $provenance)) {
        Info "CV28 tam manifesti zaten mevcut; uzerine yazilmadi: $manifest"
        return
    }
    Ensure-Directory $outDir
    Ensure-Directory (Split-Path -Parent $manifest)
    $dlScript = Join-Path $PSScriptRoot 'download_commonvoice_tr.py'
    if (-not (Test-Path -LiteralPath $dlScript -PathType Leaf)) {
        $dlScript = Join-Path $Root 'scripts\download_commonvoice_tr.py'
    }
    if (-not (Test-Path -LiteralPath $dlScript -PathType Leaf)) {
        throw "download_commonvoice_tr.py bulunamadi: $PSScriptRoot veya $(Join-Path $Root 'scripts')"
    }
    Info 'Common Voice 28.0 TR tam export calistiriliyor (QUOTE_NONE + speaker_id)...'
    Invoke-Checked $Py @($dlScript,'--source-dir',$SourceArchive,'--output',$outDir,'--manifest',$manifest,'--provenance',$provenance,'--all','--require-speaker-id')
}
function Ensure-Directory([string]$DirPath) {
    if ([string]::IsNullOrWhiteSpace($DirPath)) { return }
    [void][System.IO.Directory]::CreateDirectory($DirPath)
}

function Enable-Tls12 {
    $current = [Net.ServicePointManager]::SecurityProtocol
    [Net.ServicePointManager]::SecurityProtocol = $current -bor [Net.SecurityProtocolType]::Tls12
}

function Invoke-Native([string]$File, [string[]]$Arguments = @(), [switch]$Capture) {
    $prev = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $global:LASTEXITCODE = 0
        if ($Capture) {
            $output = & $File @Arguments 2>&1
            $code = if (Test-Path variable:global:LASTEXITCODE) { [int]$global:LASTEXITCODE } else { 0 }
            return [pscustomobject]@{
                ExitCode = $code
                Output   = @($output)
            }
        } else {
            & $File @Arguments | Out-Host
            $code = if (Test-Path variable:global:LASTEXITCODE) { [int]$global:LASTEXITCODE } else { 0 }
            return [pscustomobject]@{
                ExitCode = $code
                Output   = @()
            }
        }
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Invoke-Checked([string]$File, [string[]]$Arguments) {
    $result = Invoke-Native $File $Arguments
    if ($result.ExitCode -ne 0) {
        throw "Komut basarisiz (kod=$($result.ExitCode)): $File $($Arguments -join ' ')"
    }
}

function Refresh-Path {
    $entries = New-Object System.Collections.Generic.List[string]
    $seen = New-Object System.Collections.Generic.HashSet[string] ([System.StringComparer]::OrdinalIgnoreCase)
    $sources = @(
        $env:Path,
        [Environment]::GetEnvironmentVariable('Path', 'Machine'),
        [Environment]::GetEnvironmentVariable('Path', 'User'),
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links'),
        'C:\Program Files\Git\cmd'
    )
    foreach ($source in $sources) {
        if (-not $source) { continue }
        foreach ($part in ($source -split ';')) {
            $trimmed = $part.Trim()
            if (-not $trimmed) { continue }
            if ($trimmed -match 'WinGet\\Links$' -or $trimmed -eq 'C:\Program Files\Git\cmd') {
                if (-not (Test-Path -LiteralPath $trimmed -PathType Container)) { continue }
            }
            if ($seen.Add($trimmed)) { $entries.Add($trimmed) }
        }
    }
    $env:Path = ($entries -join ';')
}

function Find-CommandPath([string]$Name) {
    $cmd = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $cmd) { return [string]$cmd.Source }
    return $null
}

function Install-WinGetPackage([string]$Id) {
    $winget = Find-CommandPath 'winget.exe'
    if (-not $winget) {
        throw "winget bulunamadi. App Installer kurun veya $Id paketini elle kurun: https://learn.microsoft.com/windows/package-manager/winget/"
    }
    Info "winget ile kuruluyor: $Id"
    $res = Invoke-Native $winget @('install','--id',$Id,'--exact','--source','winget','--accept-package-agreements','--accept-source-agreements')
    # -1978335189 (0x8A15002B): no applicable upgrade / already installed
    # -1978335212 (0x8A150014): package not found / already present in some winget builds
    # -1978335135 (0x8A150061): package already installed (WinGet 1.7+)
    if ($res.ExitCode -ne 0 -and $res.ExitCode -ne -1978335189 -and $res.ExitCode -ne -1978335212 -and $res.ExitCode -ne -1978335135) {
        throw "winget komutu basarisiz (kod=$($res.ExitCode)): $Id"
    }
    if ($res.ExitCode -ne 0) {
        Warn "winget sifir disi dondu (kod=$($res.ExitCode)); paket varligi yeniden kontrol edilecek: $Id"
    }
    Refresh-Path
}

function Find-Python314 {
    $candidates = @()
    $pyLauncher = Find-CommandPath 'py.exe'
    if ($pyLauncher) {
        $candidates += ,@($pyLauncher, '-3.14-64')
        $candidates += ,@($pyLauncher, '-3.14')
    }
    $paths = New-Object System.Collections.Generic.List[string]
    foreach ($p in @(
        (Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python314\python.exe'),
        'C:\Program Files\Python314\python.exe',
        'C:\Python314\python.exe'
    )) {
        if ($p) { $paths.Add($p) }
    }
    $foundPys = @(Get-Command 'python.exe' -CommandType Application -All -ErrorAction SilentlyContinue)
    foreach ($cmd in $foundPys) {
        $src = [string]$cmd.Source
        if (-not $src) { continue }
        if ($src -like '*\WindowsApps\python*.exe') { continue }
        $paths.Add($src)
    }
    $seen = New-Object System.Collections.Generic.HashSet[string] ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($candidate in $paths) {
        if (-not $seen.Add($candidate)) { continue }
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $candidates += ,@($candidate) }
    }
    $probe = 'import struct, sys; print(str(sys.version_info.major) + chr(46) + str(sys.version_info.minor) + chr(58) + str(struct.calcsize(chr(80))*8))'
    foreach ($c in $candidates) {
        $exe = [string]$c[0]
        $prefix = @()
        if ($c.Count -gt 1) { $prefix = @([string]$c[1]) }
        try {
            $res = Invoke-Native $exe ($prefix + @('-c', $probe)) -Capture
            $text = (($res.Output | Where-Object { $_ -is [string] }) -join '').Trim()
            if ($res.ExitCode -eq 0 -and $text -eq '3.14:64') { return ,$c }
        } catch { }
    }
    return $null
}

function Test-VenvHealth {
    if (-not (Test-Path -LiteralPath $Venv)) { return }
    if (-not (Test-Path -LiteralPath $Venv -PathType Container)) {
        throw "Sanal ortam yolu bir klasor degil: $Venv. Otomatik silinmedi; farkli bir ada tasiyip tekrar calistirin."
    }
    $cfg = Join-Path $Venv 'pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $cfg -PathType Leaf)) {
        throw "Sanal ortam klasoru bozuk (pyvenv.cfg yok): $Venv. Otomatik silinmedi; farkli bir ada tasiyip tekrar calistirin."
    }
    if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) {
        throw "Sanal ortam klasoru var ama python.exe yok: $Venv. Otomatik silinmedi; farkli bir ada tasiyip tekrar calistirin."
    }
    $checkCode = 'import pathlib, struct, sys; expected = pathlib.Path(sys.argv[1]).resolve(); actual = pathlib.Path(sys.prefix).resolve(); ' +
        'sys.version_info[:2] == (3, 14) or sys.exit(f''Beklenen Python 3.14, bulunan: {sys.version}''); ' +
        'struct.calcsize(''P'') == 8 or sys.exit(''64-bit Python 3.14 gerekiyor.''); ' +
        'actual == expected or sys.exit(f''Sanal ortam tasinmis gorunuyor (beklenen={expected}, bulunan={actual}).'')'
    $res = Invoke-Native $Py @('-c', $checkCode, $Venv) -Capture
    if ($res.ExitCode -ne 0) {
        $detail = ($res.Output -join ' ').Trim()
        throw "Mevcut sanal ortam gecersiz veya tasinmis: $Venv. $detail Otomatik silinmedi; farkli bir ada tasiyip tekrar calistirin."
    }
    $pipCheck = Invoke-Native $Py @('-m', 'pip', '--version') -Capture
    if ($pipCheck.ExitCode -ne 0) {
        throw "Sanal ortamda pip calismiyor: $Venv. Otomatik silinmedi; farkli bir ada tasiyip tekrar calistirin."
    }
    $pipExe = Join-Path $Venv 'Scripts\pip.exe'
    if (Test-Path -LiteralPath $pipExe -PathType Leaf) {
        $pipExeCheck = Invoke-Native $pipExe @('--version') -Capture
        if ($pipExeCheck.ExitCode -ne 0) {
            throw "Sanal ortamdaki pip.exe baslatilamadi (tasinmis venv olabilir): $pipExe. Otomatik silinmedi; farkli bir ada tasiyip tekrar calistirin."
        }
    }
    if (Test-Path -LiteralPath $HF -PathType Leaf) {
        $hfCheck = Invoke-Native $HF @('--version') -Capture
        if ($hfCheck.ExitCode -ne 0) {
            throw "Sanal ortamdaki hf.exe baslatilamadi (tasinmis venv olabilir): $HF. Otomatik silinmedi; farkli bir ada tasiyip tekrar calistirin."
        }
    }
}

function Ensure-Python {
    if (Test-Path -LiteralPath $Venv) {
        Test-VenvHealth
        Info "Mevcut Python 3.14 sanal ortami dogrulandi: $Venv"
        return
    }
    $base = Find-Python314
    if (-not $base) {
        if ($SkipSystemTools) { throw '64-bit Python 3.14 bulunamadi. -SkipSystemTools kaldirin veya Python 3.14 (x64) kurun.' }
        Install-WinGetPackage 'Python.Python.3.14'
        $base = Find-Python314
    }
    if (-not $base) {
        throw '64-bit Python 3.14 dogrulanamadi. Yeni PowerShell acip betigi tekrar calistirin.'
    }
    Info 'Python 3.14 (x64) sanal ortami olusturuluyor...'
    $exe = [string]$base[0]
    $argv = @()
    if ($base.Count -gt 1) { $argv += [string]$base[1] }
    $argv += @('-m','venv',$Venv)
    Invoke-Checked $exe $argv
    Test-VenvHealth
}

function Ensure-Tools {
    if (-not (Find-CommandPath 'git.exe')) {
        if ($SkipSystemTools) { throw 'Git eksik; -SkipSystemTools olmadan tekrar calistirin.' }
        Install-WinGetPackage 'Git.Git'
    }
    if (-not (Find-CommandPath 'ffmpeg.exe')) {
        if ($SkipSystemTools) { Warn 'FFmpeg bulunamadi; telefon kodek testleri icin gerekir.' }
        else { Install-WinGetPackage 'Gyan.FFmpeg' }
    }
    if (-not (Find-CommandPath 'git.exe')) { throw 'Git hala bulunamadi. PowerShell yeniden acip tekrar deneyin.' }
    if (-not (Find-CommandPath 'ffmpeg.exe')) {
        Warn 'FFmpeg PATH uzerinde gorunmuyor. PowerShell yeniden acilirsa duzelebilir.'
    }
}

function Nvidia-Present {
    $nvidia = Find-CommandPath 'nvidia-smi.exe'
    if (-not $nvidia) {
        foreach ($candidate in @(
            (Join-Path $env:WINDIR 'System32\nvidia-smi.exe'),
            'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'
        )) {
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $nvidia = $candidate; break }
        }
    }
    if (-not $nvidia) { return $false }
    try {
        $res = Invoke-Native $nvidia @('--query-gpu=name','--format=csv,noheader') -Capture
        $text = (($res.Output | Where-Object { $_ -is [string] }) -join '').Trim()
        return [bool]($res.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($text))
    } catch {
        return $false
    }
}

function Ensure-PyDeps {
    Info 'Pip ve Python paketleri kurulum/kontrol asamasi...'
    Invoke-Checked $Py @('-m','pip','install','--upgrade','pip','setuptools','wheel')
    $hasNvidia = if ($CpuOnly) { $false } else { Nvidia-Present }
    if ($hasNvidia) {
        Info 'NVIDIA algilandi: CUDA 13.0 destekli PyTorch + torchaudio kurulacak.'
        # Windows x64 + CPython 3.14 wheels verified on official PyTorch index.
        # Pass -CpuOnly if your NVIDIA driver does not support CUDA 13.0.
        Invoke-Checked $Py @('-m','pip','install','--upgrade','torch>=2.11','torchaudio>=2.11','--index-url','https://download.pytorch.org/whl/cu130')
    } else {
        if ($CpuOnly) {
            Info '-CpuOnly secildi: CPU PyTorch kurulacak.'
        } else {
            Warn 'NVIDIA GPU surucusu algilanmadi: CPU PyTorch kurulacak. CUDA icin surucu yukleyip tekrar kurulum yapin.'
        }
        Invoke-Checked $Py @('-m','pip','install','--upgrade','torch>=2.11','torchaudio>=2.11','--index-url','https://download.pytorch.org/whl/cpu')
    }
    Info 'Ses isleme, yapay zeka ve veri kutuphaneleri kuruluyor.'
    $pkgList = @(
        'numpy','scipy','soundfile','librosa','soxr',
        'scikit-learn','pandas','pyarrow','datasets','huggingface_hub>=0.34',
        'matplotlib','tqdm','pyyaml','tensorboard',
        'transformers','accelerate','evaluate'
    )
    if ($IncludeASR) { $pkgList += 'gdown' }
    Invoke-Checked $Py (@('-m','pip','install') + $pkgList)
    Info 'Eski AASIST egitim aracisi torchcontrib istege bagli kuruluyor.'
    $tcRes = Invoke-Native $Py @('-m','pip','install','torchcontrib')
    if ($tcRes.ExitCode -ne 0) { Warn 'torchcontrib kurulmasi basarisiz; temel AASIST inference etkilenmez.' }
}

function Test-FileSha256([string]$Path, [string]$ExpectedHash) {
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    return ($actual -eq $ExpectedHash.ToLowerInvariant()), $actual
}

function Download-WebFileAtomic([string]$Uri, [string]$DestPath, [string]$ExpectedHash) {
    Enable-Tls12
    $tmpPath = "$DestPath.download.$PID"
    try {
        for ($attempt = 1; $attempt -le 3; $attempt++) {
            try {
                if (Test-Path -LiteralPath $tmpPath) { Remove-Item -LiteralPath $tmpPath -Force }
                Invoke-WebRequest -Uri $Uri -OutFile $tmpPath -UseBasicParsing
                if (-not (Test-Path -LiteralPath $tmpPath -PathType Leaf) -or (Get-Item -LiteralPath $tmpPath).Length -le 0) {
                    throw "Indirilen dosya bos: $Uri"
                }
                break
            } catch {
                if ($attempt -eq 3) { throw }
                Warn "Indirme denemesi $attempt/3 basarisiz ($Uri); yeniden deneniyor..."
                Start-Sleep -Seconds (2 * $attempt)
            }
        }
        $ok, $actual = Test-FileSha256 $tmpPath $ExpectedHash
        if (-not $ok) {
            throw "SHA-256 dogrulamasi basarisiz: $DestPath (beklenen=$ExpectedHash, bulunan=$actual)"
        }
        Move-Item -LiteralPath $tmpPath -Destination $DestPath -Force
    } finally {
        if (Test-Path -LiteralPath $tmpPath) { Remove-Item -LiteralPath $tmpPath -Force }
    }
}

function Ensure-AASIST {
    if (Test-Path -LiteralPath (Join-Path $SourceDir 'main.py') -PathType Leaf) {
        Info 'Mevcut AASIST kaynak kodu korunuyor.'
        if (Test-Path -LiteralPath (Join-Path $SourceDir '.git')) {
            $git = Find-CommandPath 'git.exe'
            if ($git) {
                $headRes = Invoke-Native $git @('-C',$SourceDir,'rev-parse','HEAD') -Capture
                $head = (($headRes.Output | Where-Object { $_ -is [string] }) -join '').Trim()
                if ($headRes.ExitCode -eq 0 -and $head -and $head -ne $AasistCommit) {
                    Warn "Mevcut AASIST commit ($head) beklenen pin ($AasistCommit) ile farkli; otomatik degistirilmedi."
                }
            }
        }
    } elseif (Test-Path -LiteralPath (Join-Path $SourceDir '.git')) {
        throw "AASIST .git klasoru var ancak main.py eksik (yarim kalmis klon olabilir): $SourceDir. Otomatik silinmedi; farkli bir ada tasiyip tekrar calistirin."
    } elseif (Test-Path -LiteralPath $SourceDir) {
        throw "Bu klasor mevcut ama Git deposu degil: $SourceDir"
    } else {
        $git = Find-CommandPath 'git.exe'
        if (-not $git) { throw 'Git bulunamadi; once -Mode Setup calistirin.' }
        $tmpSource = "$SourceDir.tmp.$PID"
        Info "Resmi AASIST kaynak kodu indiriliyor (commit=$AasistCommit)."
        try {
            Ensure-Directory $tmpSource
            Invoke-Checked $git @('init',$tmpSource)
            Invoke-Checked $git @('-C',$tmpSource,'remote','add','origin','https://github.com/clovaai/aasist.git')
            Invoke-Checked $git @('-C',$tmpSource,'fetch','--depth','1','origin',$AasistCommit)
            Invoke-Checked $git @('-C',$tmpSource,'checkout','--detach','FETCH_HEAD')
            if (-not (Test-Path -LiteralPath (Join-Path $tmpSource 'main.py') -PathType Leaf)) {
                throw 'AASIST checkout sonrasi main.py bulunamadi.'
            }
            Move-Item -LiteralPath $tmpSource -Destination $SourceDir
        } catch {
            if (Test-Path -LiteralPath $tmpSource) {
                Remove-Item -LiteralPath $tmpSource -Recurse -Force
            }
            throw
        }
    }
    Ensure-Directory $WeightDir
    $aasistPath = Join-Path $WeightDir 'AASIST.pth'
    $aasistHash = '51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0'
    $hasAasist = (Test-Path -LiteralPath $aasistPath -PathType Leaf) -and ((Get-Item -LiteralPath $aasistPath).Length -gt 0)
    if (-not $hasAasist) {
        if (-not (Test-Path -LiteralPath $HF -PathType Leaf)) { throw "Hugging Face CLI bulunamadi: $HF. Once -Mode Setup calistirin." }
        Info 'AASIST.pth onceden egitilmis agirlik indiriliyor.'
        $tmpDir = Join-Path $WeightDir ".aasist_dl_$PID"
        try {
            Ensure-Directory $tmpDir
            Invoke-Checked $HF @('download','SpeechAntiSpoofingBenchmarks/AASIST','AASIST.pth','--local-dir',$tmpDir)
            $staged = Join-Path $tmpDir 'AASIST.pth'
            $ok, $actual = Test-FileSha256 $staged $aasistHash
            if (-not $ok) {
                throw "SHA-256 dogrulamasi basarisiz: $aasistPath (beklenen=$aasistHash, bulunan=$actual)"
            }
            Move-Item -LiteralPath $staged -Destination $aasistPath -Force
        } finally {
            if (Test-Path -LiteralPath $tmpDir) { Remove-Item -LiteralPath $tmpDir -Recurse -Force }
        }
    }
    $aasistL = Join-Path $WeightDir 'AASIST-L.pth'
    $aasistLHash = '814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a'
    $hasAasistL = (Test-Path -LiteralPath $aasistL -PathType Leaf) -and ((Get-Item -LiteralPath $aasistL).Length -gt 0)
    if (-not $hasAasistL) {
        $localCopy = Join-Path $SourceDir 'models\weights\AASIST-L.pth'
        if ((Test-Path -LiteralPath $localCopy -PathType Leaf) -and ((Get-Item -LiteralPath $localCopy).Length -gt 0)) {
            $ok, $null = Test-FileSha256 $localCopy $aasistLHash
            if ($ok) {
                Copy-Item -LiteralPath $localCopy -Destination $aasistL -Force
            }
        }
        if (-not ((Test-Path -LiteralPath $aasistL -PathType Leaf) -and ((Get-Item -LiteralPath $aasistL).Length -gt 0))) {
            Info 'AASIST-L.pth onceden egitilmis agirlik indiriliyor.'
            $aasistLUrl = "https://raw.githubusercontent.com/clovaai/aasist/$AasistCommit/models/weights/AASIST-L.pth"
            Download-WebFileAtomic $aasistLUrl $aasistL $aasistLHash
        }
    }
    $expectedHashes = @{
        $aasistPath = $aasistHash
        $aasistL    = $aasistLHash
    }
    foreach ($entry in $expectedHashes.GetEnumerator()) {
        $ok, $actual = Test-FileSha256 $entry.Key $entry.Value
        if (-not $ok) {
            throw "SHA-256 dogrulamasi basarisiz: $($entry.Key) (beklenen=$($entry.Value), bulunan=$actual)"
        }
        Good "SHA-256 OK: $(Split-Path -Leaf $entry.Key)"
    }
}

function Ensure-HfLogin {
    if (-not (Test-Path -LiteralPath $HF -PathType Leaf)) { throw 'Hugging Face CLI bulunamadi. Once -Mode Setup calistirin.' }
    $res = Invoke-Native $HF @('auth','whoami') -Capture
    if ($res.ExitCode -eq 0) {
        Info 'Hugging Face oturumu bulundu; token veri indirmelerinde kullanilacak.'
    } else {
        Warn 'Hugging Face oturumu yok; public veri setleri token olmadan deneniyor.'
        Warn 'Erisim hatasi olursa once: hf auth login'
    }
}

function Download-Dataset([string]$Repo, [string]$Folder, [string]$Include = '') {
    $dataRoot = $DataDir
    if ($Folder -eq 'Synthetic_Turkish_TTS_Data' -or $Folder -eq 'Real-TurnTurk') { $dataRoot = $RawDir }
    $target = Join-Path $dataRoot $Folder
    Ensure-Directory $target
    $argv = @('download',$Repo,'--repo-type','dataset','--local-dir',$target,'--max-workers','3')
    if ($Include) { $argv += @('--include',$Include) }
    Info "Veri seti indiriliyor: $Repo -> $target"
    Invoke-Checked $HF $argv
}

function Try-Dataset([string]$Repo, [string]$Folder, [string]$Include = '') {
    try {
        Download-Dataset $Repo $Folder $Include
        Good "Veri seti indirildi/kontrol edildi: $Repo"
    } catch {
        $script:DatasetErrors.Add("$Repo : $($_.Exception.Message)")
        Warn "Veri seti hatasi, digerlerine devam ediliyor: $Repo -> $($_.Exception.Message)"
    }
}

function Write-MlaadHelper {
    # Written from this same PS1 file: no second user-downloaded script needed.
    $code = @'
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '30')
from huggingface_hub import HfApi, RepoFile, RepoFolder, hf_hub_download

REPO = 'mueller91/MLAAD'
TR_ROOT = 'fake/tr'

def say(s):
    print(s, flush=True)

def main():
    p = argparse.ArgumentParser(description='Download Turkish MLAAD folders without listing the full repo')
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--limit', type=int, default=20)
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    api = HfApi()
    say('MLAAD TR TTS klasorleri sorgulaniyor...')
    folders = sorted((e for e in api.list_repo_tree(
        repo_id=REPO, repo_type='dataset', path_in_repo=TR_ROOT,
        recursive=False, expand=False, token=os.environ.get('HF_TOKEN') or None)
        if isinstance(e, RepoFolder)), key=lambda e: e.path)
    say(f'Bulunan TTS klasoru: {len(folders)}')
    if not folders:
        raise RuntimeError('Turkce TTS klasoru bulunamadi.')
    failed = []
    for folder in folders:
        say(f'\n{folder.path} listeleniyor...')
        try:
            files = sorted((e for e in api.list_repo_tree(
                repo_id=REPO, repo_type='dataset', path_in_repo=folder.path,
                recursive=True, expand=False, token=os.environ.get('HF_TOKEN') or None)
                if isinstance(e, RepoFile)),
                key=lambda e: (not e.path.endswith('meta.csv'), e.path))
        except Exception as exc:
            say(f'LISTE HATASI: {type(exc).__name__}: {exc}')
            failed.append(folder.path)
            continue
        if not files:
            say('Bos klasor, geciliyor.')
            continue
        bytes_total = sum(e.size or 0 for e in files)
        subset = files if args.full else files[:args.limit]
        say(f'{len(files)} dosya / toplam {bytes_total/(1024**3):.2f} GiB; '
            f'bu turda {len(subset)} dosya')
        for i, entry in enumerate(subset, 1):
            for attempt in range(3):
                try:
                    hf_hub_download(repo_id=REPO, repo_type='dataset',
                                    filename=entry.path, local_dir=str(args.dest),
                                    token=os.environ.get('HF_TOKEN') or None)
                    break
                except KeyboardInterrupt:
                    say('Durduruldu. Ayni komutla devam edilebilir.')
                    return 130
                except Exception as exc:
                    if attempt == 2:
                        say(f'INDIRME HATASI: {entry.path} {type(exc).__name__}: {exc}')
                        failed.append(entry.path)
                    else:
                        time.sleep(2*(attempt+1))
            if i == 1 or i % 20 == 0 or i == len(subset):
                say(f'{folder.path}: {i}/{len(subset)} kontrol edildi')
    say(f'\nMLAAD indirme adimi bitti. Hata sayisi: {len(failed)}')
    if failed:
        say('Ilk 10 hata: ' + '; '.join(failed[:10]))
    return 2 if failed else 0

if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        say(f'KRITIK HATA: {type(e).__name__}: {e}')
        sys.exit(1)
'@
    Ensure-Directory $ToolDir
    $dest = Join-Path $ToolDir 'mlaad_tr_download.py'
    [System.IO.File]::WriteAllText($dest,$code,[System.Text.UTF8Encoding]::new($false))
    return $dest
}

function Download-Mlaad {
    if ($SkipMlaad) { Info 'MLAAD atlandi (-SkipMlaad).'; return }
    if ($MlaadFull) {
        Warn 'MLAAD TAM TURKCE INDIRME secildi: binlerce dosya ve buyuk disk kullanimi olabilir.'
    } else {
        Info "MLAAD ilk pilot indirmesi: 7 model klasorunun her birinden en fazla $MlaadLimit dosya."
    }
    $helper = Write-MlaadHelper
    Ensure-Directory $MlaadDest
    $argv = @($helper,'--dest',$MlaadDest,'--limit',[string]$MlaadLimit)
    if ($MlaadFull) { $argv += '--full' }
    Invoke-Checked $Py $argv
}

function Download-ASR {
    $outDir = Join-Path $RawDir 'turkic_languages_model'
    Ensure-Directory $outDir
    $file = Join-Path $outDir 'turkic_languages_model.zip'
    if ((Test-Path -LiteralPath $file -PathType Leaf) -and (Get-Item -LiteralPath $file).Length -gt 1000000) {
        Info 'TurkicASR ZIP zaten mevcut; yeniden indirilmiyor.'
        return
    }
    $gdownCheck = Invoke-Native $Py @('-c','import gdown') -Capture
    if ($gdownCheck.ExitCode -ne 0) {
        Info 'gdown paketi kuruluyor (opsiyonel TurkicASR indirmesi icin)...'
        $gdInstall = Invoke-Native $Py @('-m','pip','install','gdown')
        if ($gdInstall.ExitCode -ne 0) {
            Warn 'gdown kurulamadi; ASR indirmesi atlandi.'
            return
        }
    }
    Warn 'TurkicASR arsivi Google Drive uzerinden indiriliyor; sabit SHA-256 tanimli degil, yalnizca ZIP butunlugu kontrol edilir.'
    $res = Invoke-Native $Py @('-m','gdown','1GtK-OrH3ZRYz2Zc8vf-xndp7R9dic4rV','--continue','--output',$file)
    if ($res.ExitCode -ne 0) {
        Warn 'ASR Google Drive indirmesi basarisiz; ana proje kurulumu devam eder.'
        return
    }
    $zipCheck = Invoke-Native $Py @('-c','import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); bad = z.testzip(); z.close(); sys.exit(0 if bad is None else f''Bozuk ZIP uyesi: {bad}'')',$file) -Capture
    if ($zipCheck.ExitCode -ne 0) {
        Warn "TurkicASR ZIP butunluk kontrolu basarisiz ($($zipCheck.Output -join ' ')); arsivi kullanmadan once kontrol edin."
    } else {
        Good 'TurkicASR ZIP butunluk kontrolu: OK'
    }
}

function Write-CheckScript {
    $code = @'
from pathlib import Path
import importlib
import json
import sys

root, weights_dir, data, raw = map(Path, sys.argv[1:5])
print('=== PYTHON / MODULLER ===', flush=True)
print('Python:', sys.version.split()[0])
for name in ('numpy','scipy','torch','torchaudio','librosa','soundfile',
             'sklearn','pandas','pyarrow','datasets','huggingface_hub',
             'transformers','accelerate','tensorboard'):
    m = importlib.import_module(name)
    print(name, getattr(m,'__version__','OK'))

import torch
print('CUDA derleme:', torch.version.cuda)
print('CUDA mevcut:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))

sys.path.insert(0, str(root / 'aasist-source'))
from models.AASIST import Model
last_model = None
last_model_name = None
for model_name in ('AASIST', 'AASIST-L'):
    cfg = json.loads((root / 'aasist-source/config' / f'{model_name}.conf').read_text(encoding='utf-8'))
    model = Model(cfg['model_config'])
    weights = weights_dir / f'{model_name}.pth'
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.inference_mode():
        _, logits = model(torch.zeros(1,64600,dtype=torch.float32))
    if tuple(logits.shape) != (1, 2):
        raise SystemExit(f'{model_name} beklenmeyen cikis boyutu: {tuple(logits.shape)}')
    print(f'{model_name} agirlik ve CPU ileri gecis: OK {tuple(logits.shape)}', flush=True)
    last_model = model
    last_model_name = model_name

if torch.cuda.is_available() and last_model is not None:
    try:
        last_model = last_model.cuda()
        with torch.inference_mode():
            _, logits = last_model(torch.zeros(1,64600,device='cuda'))
        print(f'{last_model_name} CUDA testi: OK', tuple(logits.shape))
    except Exception as exc:
        print(f'UYARI: CUDA algilaniyor fakat {last_model_name} CUDA testi basarisiz:', repr(exc))
        print('IPUCU: NVIDIA ekran karti surucunuzu guncelleyin veya CPU modu icin -CpuOnly ile yeniden calistirin.')
        raise

print('=== VERI KUMELERI ===')
for folder in ('girenit-tts-tr-synthetic','MLAAD','commonvoice_17_tr_fixed',
               'commonvoice_27_tr_fixed','commonvoice_28_tr_full',
               'Real-TurnTurk','FLEURS_TR','Synthetic_Turkish_TTS_Data',
               'turkic_languages_model'):
    base = raw if folder in {"Real-TurnTurk", "Synthetic_Turkish_TTS_Data", "turkic_languages_model"} else data
    path = base / folder
    if not path.exists():
        print(folder, 'YOK (opsiyonel olabilir)')
        continue
    wavs = sum(1 for _ in path.rglob('*.wav'))
    parquets = list(path.rglob('*.parquet'))
    tarballs = sum(1 for _ in path.rglob('*.tar.gz'))
    print(folder, 'wav:', wavs, 'parquet:', len(parquets), 'tar.gz:', tarballs)
    if folder == 'Synthetic_Turkish_TTS_Data' and parquets:
        import pyarrow.parquet as pq
        rows = sum(pq.ParquetFile(p).metadata.num_rows for p in parquets)
        print('Anilosan kayit:', rows)
print('=== KONTROL TAMAMLANDI ===')
'@
    Ensure-Directory $ToolDir
    $dest = Join-Path $ToolDir 'kontrol.py'
    [System.IO.File]::WriteAllText($dest,$code,[System.Text.UTF8Encoding]::new($false))
    return $dest
}

function Run-Checks {
    if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) { throw 'Sanal ortam yok. Once -Mode Setup calistirin.' }
    $test = Write-CheckScript
    Invoke-Checked $Py @($test,$Root,$WeightDir,$DataDir,$RawDir)
    $ffmpeg = Find-CommandPath 'ffmpeg.exe'
    if ($ffmpeg) {
        $ffRes = Invoke-Native $ffmpeg @('-version') -Capture
        $first = $ffRes.Output | Select-Object -First 1
        if ($first) { Write-Host $first }
    } else { Warn 'FFmpeg PATH uzerinde bulunamadi.' }
}

foreach ($dir in @($Root,$DataDir,$WeightDir,$ToolDir,$LogDir,$RunDir)) { Ensure-Directory $dir }
$savedEnv = @{
    HF_HUB_DOWNLOAD_TIMEOUT = $env:HF_HUB_DOWNLOAD_TIMEOUT
    HF_HUB_ETAG_TIMEOUT     = $env:HF_HUB_ETAG_TIMEOUT
    HF_HUB_CACHE            = $env:HF_HUB_CACHE
    HF_XET_CACHE            = $env:HF_XET_CACHE
    HF_ASSETS_CACHE         = $env:HF_ASSETS_CACHE
    HF_DATASETS_CACHE       = $env:HF_DATASETS_CACHE
    PIP_CACHE_DIR           = $env:PIP_CACHE_DIR
    PYTHONUTF8              = $env:PYTHONUTF8
}
if (-not $env:HF_HUB_DOWNLOAD_TIMEOUT) { $env:HF_HUB_DOWNLOAD_TIMEOUT = '120' }
if (-not $env:HF_HUB_ETAG_TIMEOUT) { $env:HF_HUB_ETAG_TIMEOUT = '30' }
if (-not $env:HF_HUB_CACHE) { $env:HF_HUB_CACHE = Join-Path $RuntimeDir '_hf_cache\hub' }
if (-not $env:HF_XET_CACHE) { $env:HF_XET_CACHE = Join-Path $RuntimeDir '_hf_cache\xet' }
if (-not $env:HF_ASSETS_CACHE) { $env:HF_ASSETS_CACHE = Join-Path $RuntimeDir '_hf_cache\assets' }
if (-not $env:HF_DATASETS_CACHE) { $env:HF_DATASETS_CACHE = Join-Path $RuntimeDir '_hf_cache\datasets' }
if (-not $env:PIP_CACHE_DIR) { $env:PIP_CACHE_DIR = Join-Path $RuntimeDir '.cache\pip' }
if (-not $env:PYTHONUTF8) { $env:PYTHONUTF8 = '1' }

$transcript = Join-Path $LogDir ("kurulum_{0:yyyyMMdd_HHmmss}.log" -f (Get-Date))
$recording = $false
try {
    Start-Transcript -Path $transcript -ErrorAction Stop | Out-Null
    $recording = $true
} catch { Warn "Log kaydi acilamadi: $_" }

try {
    Write-Host ''
    Write-Host '============================================' -ForegroundColor Cyan
    Write-Host ' TUBITAK 2209-A | WINDOWS TEK SCRIPT' -ForegroundColor Cyan
    Write-Host '============================================' -ForegroundColor Cyan
    $hasExplicitFlags = ($PSBoundParameters.Count -gt 0)
    $isInputRedirected = try { [Console]::IsInputRedirected } catch { $true }
    if (-not $NonInteractive -and -not $Interactive -and -not $hasExplicitFlags -and [Environment]::UserInteractive -and -not $isInputRedirected) {
        $Interactive = $true
    }
    if (-not $NonInteractive -and $Interactive) {
        Write-Host ''
        Write-Host '  1) Yalnizca ortam ve model kurulumu (Setup) [varsayilan]' -ForegroundColor White
        Write-Host '  2) Kurulum + veri setleri (All, MLAAD model basina 20 dosya)' -ForegroundColor White
        Write-Host '  3) Yalnizca veri setleri (Datasets)' -ForegroundColor White
        Write-Host '  4) Yalnizca MLAAD TR (MLAAD)' -ForegroundColor White
        Write-Host '  5) Kontrol / dogrulama (Check)' -ForegroundColor White
        $choice = Read-Host 'Seciminiz [1-5, varsayilan 1]'
        $choiceNorm = if ([string]::IsNullOrWhiteSpace($choice)) { '' } else { $choice.Trim() }
        switch ($choiceNorm) {
            ''  { $Mode = 'Setup' }
            '1' { $Mode = 'Setup' }
            '2' { $Mode = 'All' }
            '3' { $Mode = 'Datasets' }
            '4' { $Mode = 'MLAAD' }
            '5' { $Mode = 'Check' }
            default { throw "Gecersiz secim: $choice" }
        }
        if ($Mode -eq 'All' -or $Mode -eq 'Datasets') {
            Info 'Common Voice 28.0 TR notu: resmi arsiv Mozilla Data Collective uzerinden elle indirilir.'
            $cvInput = Read-Host 'Indirilmis CV28 arsiv klasor yolu (atlamak icin bos birakin)'
            if (-not [string]::IsNullOrWhiteSpace($cvInput)) {
                $cvClean = $cvInput.Trim()
                if ($cvClean.Length -ge 2 -and (
                    ($cvClean.StartsWith('"') -and $cvClean.EndsWith('"')) -or
                    ($cvClean.StartsWith("'") -and $cvClean.EndsWith("'"))
                )) {
                    $cvClean = $cvClean.Substring(1, $cvClean.Length - 2).Trim()
                }
                if (-not [string]::IsNullOrWhiteSpace($cvClean)) {
                    $Cv28Archive = $cvClean
                }
            }
            $SkipCommonVoice = -not (Prompt-YesNo 'Eski HF commonvoice_17_tr_fixed (tarihsel) indirilsin mi? [e/H]' $false)
            $SkipFleurs = -not (Prompt-YesNo 'FLEURS_TR indirilsin mi? [E/h]' $true)
            $SkipGirenit = -not (Prompt-YesNo 'girenit-tts-tr-synthetic indirilsin mi? [E/h]' $true)
            $SkipAnilosan = -not (Prompt-YesNo 'Synthetic_Turkish_TTS_Data indirilsin mi? [E/h]' $true)
            $SkipTurnTurk = -not (Prompt-YesNo 'Real-TurnTurk (Apache-2.0, harici test) indirilsin mi? [E/h]' $true)
            $SkipMlaad = -not (Prompt-YesNo 'MLAAD TR indirilsin mi? [E/h]' $true)
            if (-not $SkipMlaad) {
                $MlaadFull = (Prompt-YesNo 'MLAAD TR tum dosyalar indirilsin mi? (buyuk/yavas) [e/H]' $false)
            }
            $IncludeASR = (Prompt-YesNo 'Opsiyonel TurkicASR (Google Drive, SHA-256 sabit degil) indirilsin mi? [e/H]' $false)
        } elseif ($Mode -eq 'MLAAD') {
            $SkipMlaad = $false
            $MlaadFull = (Prompt-YesNo 'MLAAD TR tum dosyalar indirilsin mi? (buyuk/yavas) [e/H]' $false)
        }
    } else {
        $hasDatasetFlags = (
            $PSBoundParameters.ContainsKey('Cv28Archive') -or
            $PSBoundParameters.ContainsKey('MlaadFull') -or
            $PSBoundParameters.ContainsKey('IncludeASR') -or
            $PSBoundParameters.ContainsKey('MlaadLimit')
        )
        if (-not $PSBoundParameters.ContainsKey('Mode') -and $hasDatasetFlags) {
            $Mode = 'Datasets'
            Info 'Veri seti secenegi verildi ancak -Mode belirtilmedi; varsayilan olarak -Mode Datasets kullaniliyor.'
        }
    }
    Info "Mod: $Mode | Konum: $Root"
    if ($Root.Length -gt 120) {
        Warn "Proje yolu uzun ($($Root.Length) karakter); Windows LongPathsEnabled kapaliysa MAX_PATH (260) hatasi olusabilir."
    }
    if ($Mode -eq 'All' -or $Mode -eq 'Setup') {
        Ensure-Tools
        Ensure-Python
        Ensure-PyDeps
        Ensure-AASIST
    }
    if ($Mode -eq 'All' -or $Mode -eq 'Datasets' -or $Mode -eq 'MLAAD') {
        if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) { throw 'Sanal ortam yok. Once -Mode Setup calistirin.' }
        Ensure-HfLogin
        if ($Mode -ne 'MLAAD') {
            if ($Cv28Archive) {
                try { Export-Cv28Archive $Cv28Archive } catch {
                    $script:DatasetErrors.Add("CV28 : $($_.Exception.Message)")
                    Warn "CV28 export hatasi: $($_.Exception.Message)"
                }
            }
            if (-not $SkipCommonVoice) {
                Try-Dataset 'ysdede/commonvoice_17_tr_fixed' 'commonvoice_17_tr_fixed'
            }
            if (-not $SkipFleurs) {
                Try-Dataset 'google/fleurs' 'FLEURS_TR' 'data/tr_tr/**'
            }
            if (-not $SkipGirenit) {
                Try-Dataset 'girenit/girenit-tts-tr-synthetic' 'girenit-tts-tr-synthetic'
            }
            if (-not $SkipAnilosan) {
                Try-Dataset 'Anilosan15/Synthetic_Turkish_TTS_Data' 'Synthetic_Turkish_TTS_Data'
            }
            if (-not $SkipTurnTurk) {
                Try-Dataset 'tugrulbayrak/Real-TurnTurk' 'Real-TurnTurk'
            }
            if ($IncludeASR) { Download-ASR }
        }
        try { Download-Mlaad } catch {
            $script:DatasetErrors.Add("MLAAD : $($_.Exception.Message)")
            Warn "MLAAD indirmesi tamamlanamadi: $($_.Exception.Message)"
        }
    }
    if ($Mode -eq 'All' -or $Mode -eq 'Setup' -or $Mode -eq 'Check') {
        Run-Checks
    }
    if ($script:DatasetErrors.Count -gt 0) {
        foreach ($errorEntry in $script:DatasetErrors) { Warn $errorEntry }
        throw "$($script:DatasetErrors.Count) veri setinde hata var; logu kontrol edin, ayni komutla yeniden devam edebilirsiniz."
    }
    Good 'Secilen kurulum / indirme adimlari tamamlandi.'
    Info "Proje: $Root"
    Info "Log: $transcript"
    Info "Sanal ortamdaki Python: $Py"
    Info 'Alania veri seti BILEREK indirilmedi.'
    Info 'TurkicASR istege baglidir; kullanmak icin -IncludeASR secenegini ekleyin.'
    Info 'MLAAD TR tum dosyalar icin -Mode MLAAD -MlaadFull kullanin.'
    exit 0
} catch {
    Write-Host "[HATA] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "[HATA] Log: $transcript" -ForegroundColor Red
    exit 1
} finally {
    foreach ($entry in $savedEnv.GetEnumerator()) {
        if ($null -eq $entry.Value) {
            Remove-Item -LiteralPath ("Env:" + $entry.Key) -ErrorAction SilentlyContinue
        } else {
            Set-Item -LiteralPath ("Env:" + $entry.Key) -Value $entry.Value
        }
    }
    if ($recording) { Stop-Transcript -ErrorAction SilentlyContinue | Out-Null }
}
