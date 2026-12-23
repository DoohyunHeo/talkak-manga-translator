# 딸깍을 켠다. 없는 것(Python, 필요한 패키지, 번역 AI 연결 프로그램)만 받아 설치하고 바로 실행한다.
# launch.bat이 부른다. Windows에 들어 있는 PowerShell 5.1에서 돌아야 한다.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {}

# python.org가 NuGet에 올리는 설치 없는 Python 묶음 (해시는 NuGet 목록의 SHA512)
$PythonVersion = '3.13.7'
$PythonUrl = "https://api.nuget.org/v3-flatcontainer/python/$PythonVersion/python.$PythonVersion.nupkg"
$PythonSha512 = '1X7TBUVp/0x51bgfu1zKMthvYHiHt5mYaSkKSxH61fXfdgYb257Idd5rKsh0GAZ/3DOcdDH084hesuGmPJaE2g=='
$TorchIndex = 'https://download.pytorch.org/whl/cu128'
$ClaudeInstaller = 'https://claude.ai/install.ps1'
$CodexUrl = 'https://github.com/openai/codex/releases/latest/download/codex-x86_64-pc-windows-msvc.exe.zip'
$AgyInstaller = 'https://antigravity.google/cli/install.ps1'

$Runtime = Join-Path $PSScriptRoot '.runtime'
$BasePython = Join-Path $Runtime 'python\python.exe'
$Venv = Join-Path $PSScriptRoot '.venv'
$Python = Join-Path $Venv 'Scripts\python.exe'
$Stamp = Join-Path $Venv 'requirements.installed'
$Requirements = Join-Path $PSScriptRoot 'requirements.txt'
$ClaudeExe = Join-Path $env:USERPROFILE '.local\bin\claude.exe'
$CodexExe = Join-Path $Runtime 'codex\codex.exe'
$AgyExe = Join-Path $env:LOCALAPPDATA 'agy\bin\agy.exe'
$PipCache = Join-Path $Runtime 'pip-cache'
$FreeGbNeeded = 10

# 내려받는 크기(MB). 설치 목록이 바뀌면 함께 고친다.
$PythonMb = 14
$PackagesMb = 3000
$PackagesCpuMb = 230

# 번역 AI 연결 프로그램 셋 (고르는 순서대로). Mb는 내려받는 크기, Login은 로그인 창에서 돌릴 명령, Check는 로그인 확인 명령.
$Clis = [ordered]@{
    claude = @{ Menu = 'Claude'; Name = 'Claude Code'; Account = 'Claude'; Mb = 360; Login = @('auth', 'login'); Check = @('auth', 'status') }
    codex  = @{ Menu = 'ChatGPT (Codex)'; Name = 'Codex CLI'; Account = 'ChatGPT'; Mb = 190; Login = @('login'); Check = @('login', 'status') }
    agy    = @{ Menu = 'Gemini (Antigravity)'; Name = 'Antigravity CLI'; Account = '구글'; Mb = 270; Login = @(); Check = @('models') }
}

function Open-LauncherAnchor([string]$path) {
    return [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
}

function Enter-LauncherLock([string]$path) {
    $lease = Open-LauncherAnchor $path
    try {
        # 패키지 파일 끝을 넘는 고정 바이트를 잠가 일반 읽기를 막지 않는다.
        $offset = [long]1048576
        if ($lease.Length -ge $offset) { throw 'The launcher lock anchor is unexpectedly large.' }
        $lease.Lock($offset, [long]1)
        return $lease
    } catch {
        $cause = $_.Exception
        while ($null -ne $cause.InnerException) { $cause = $cause.InnerException }
        try { $lease.Dispose() } catch {}
        # ERROR_LOCK_VIOLATION은 잠금이 이미 잡혀 있음을 뜻한다. 다른 I/O 오류는 그대로 올려 실행을 막는다.
        if ($cause -is [IO.IOException] -and ($cause.HResult -band 0xffff) -eq 33) { return $null }
        throw
    }
}

function Write-Step([string]$text) {
    Write-Host ''
    Write-Host $text -ForegroundColor Cyan
}

function Write-Note([string]$text) {
    Write-Host "      $text"
}

# 조용히 돌려 보고 성공했는지만 본다 (오류 출력이 스크립트를 멈추지 않게)
function Test-Run([string]$exe, [string[]]$arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exe @arguments *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Get-File([string]$url, [string]$path) {
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source --fail --location --silent --show-error --retry 3 --output $path $url
        if ($LASTEXITCODE -eq 0) { return }
    }
    Invoke-WebRequest -Uri $url -OutFile $path -UseBasicParsing
}

function Format-Size([int]$megabytes) {
    if ($megabytes -ge 1000) { return '{0:0.0}GB' -f ($megabytes / 1000) }
    return "${megabytes}MB"
}

function Assert-FreeSpace {
    $drive = Get-PSDrive -Name ([IO.Path]::GetPathRoot($PSScriptRoot).Substring(0, 1)) -ErrorAction SilentlyContinue
    if ($drive -and $drive.Free -lt $FreeGbNeeded * 1GB) {
        $free = [math]::Round($drive.Free / 1GB, 1)
        throw "디스크에 빈자리가 모자랍니다 (남은 공간 ${free}GB, 필요한 공간 ${FreeGbNeeded}GB). 자리를 비운 뒤 다시 실행해 주세요."
    }
}

function Install-Python {
    Write-Note "Python $PythonVersion 받는 중 ($(Format-Size $PythonMb))..."
    New-Item -ItemType Directory -Force $Runtime | Out-Null
    $archive = Join-Path $Runtime 'python.zip'
    $unpack = Join-Path $Runtime 'unpack'
    $target = Join-Path $Runtime 'python'
    Get-File $PythonUrl $archive

    $stream = [IO.File]::OpenRead($archive)
    try {
        $hash = [Convert]::ToBase64String([Security.Cryptography.SHA512]::Create().ComputeHash($stream))
    } finally {
        $stream.Dispose()
    }
    if ($hash -ne $PythonSha512) {
        Remove-Item -LiteralPath $archive -Force
        throw '받은 Python 파일이 깨졌습니다. 인터넷 연결을 확인하고 다시 실행해 주세요.'
    }

    foreach ($folder in $unpack, $target) {
        if (Test-Path -LiteralPath $folder) { Remove-Item -LiteralPath $folder -Recurse -Force }
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $unpack)
    Move-Item -LiteralPath (Join-Path $unpack 'tools') -Destination $target
    Remove-Item -LiteralPath $unpack -Recurse -Force
    Remove-Item -LiteralPath $archive -Force
}

function Initialize-Python {
    if (Test-PythonReady) { return }
    Write-Step '[1/4] Python을 준비합니다.'
    if (-not (Test-BasePythonReady)) { Install-Python }
    Write-Note '프로그램 전용 폴더(.venv)를 만드는 중...'
    & $BasePython -m venv --clear $Venv
    if ($LASTEXITCODE -ne 0) { throw '프로그램 전용 폴더(.venv)를 만들지 못했습니다.' }
}

function Test-PythonReady {
    return (Test-Path -LiteralPath $Python) -and (Test-Run $Python @('-c', 'import sys'))
}

function Test-BasePythonReady {
    return (Test-Path -LiteralPath $BasePython) -and (Test-Run $BasePython @('-c', 'import venv, ensurepip'))
}

function Test-NvidiaCard {
    if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) { return $true }
    try {
        return [bool](Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' })
    } catch {
        return $false
    }
}

function Test-PackagesInstalled {
    if (-not (Test-Path -LiteralPath $Stamp)) { return $false }
    return (Get-FileHash -LiteralPath $Stamp).Hash -eq (Get-FileHash -LiteralPath $Requirements).Hash
}

function Install-Packages {
    if (Test-PackagesInstalled) { return }
    $nvidia = Test-NvidiaCard
    $size = if ($nvidia) { $PackagesMb } else { $PackagesCpuMb }
    Write-Step "[2/4] 필요한 프로그램을 내려받아 설치합니다 ($(Format-Size $size))."
    $arguments = @('-m', 'pip', 'install', '-r', $Requirements, '--disable-pip-version-check', '--cache-dir', $PipCache)
    if ($nvidia) {
        $arguments += @('--extra-index-url', $TorchIndex)
    } else {
        Write-Note 'NVIDIA 그래픽 카드를 찾지 못해 CPU용으로 설치합니다. 번역이 많이 느립니다.'
    }
    foreach ($attempt in 1, 2) {
        & $Python @arguments
        if ($LASTEXITCODE -eq 0) {
            Copy-Item -LiteralPath $Requirements -Destination $Stamp -Force
            if (Test-Path -LiteralPath $PipCache) { Remove-Item -LiteralPath $PipCache -Recurse -Force -ErrorAction SilentlyContinue }
            return
        }
        if ($attempt -eq 1) { Write-Note '설치가 중간에 끊겨 한 번 더 시도합니다...' }
    }
    throw '필요한 프로그램을 설치하지 못했습니다. 인터넷 연결을 확인하고 다시 실행해 주세요.'
}

# 번역 AI 연결 프로그램의 실행 파일 경로. 없으면 아무것도 돌려주지 않는다.
function Find-Cli([string]$key) {
    $found = Get-Command $key -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -in '.exe', '.cmd' } | Select-Object -First 1
    if ($found) { return $found.Source }
    $places = switch ($key) {
        'claude' { $ClaudeExe, (Join-Path $env:APPDATA 'npm\claude.cmd') }
        'codex' { $CodexExe, (Join-Path $env:APPDATA 'npm\codex.cmd') }
        'agy' { $AgyExe }
    }
    return $places | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}

function Get-InstalledClis {
    return @($Clis.Keys | Where-Object { Find-Cli $_ })
}

# $keys 가운데 하나를 번호로 고르게 하고 고른 것의 이름을 돌려준다
function Select-Cli([string[]]$keys, [string]$question) {
    Write-Host ''
    Write-Host $question -ForegroundColor Yellow
    for ($i = 0; $i -lt $keys.Count; $i++) {
        Write-Host "  [$($i + 1)] $($Clis[$keys[$i]].Menu)"
    }
    while ($true) {
        $answer = Read-Host "번호를 입력하세요 (1~$($keys.Count))"
        if ($null -eq $answer) { throw '입력을 받지 못했습니다.' }
        $answer = $answer.Trim()
        if ($answer -match '^\d$' -and [int]$answer -ge 1 -and [int]$answer -le $keys.Count) {
            return $keys[[int]$answer - 1]
        }
    }
}

# 제공사가 올려 둔 설치 스크립트를 받아 돌린다. 스크립트가 내는 말은 실패했을 때만 끝부분을 보여 준다.
function Invoke-Installer([string]$url) {
    $installer = Join-Path $env:TEMP "talkak-install-$PID.ps1"
    $previous = $ErrorActionPreference
    try {
        Get-File $url $installer
        Write-Note '받아서 설치하는 중...'
        $ErrorActionPreference = 'Continue'
        $output = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installer 2>&1
        $code = $LASTEXITCODE
        $ErrorActionPreference = $previous
        if ($code -ne 0) {
            $lines = @($output | ForEach-Object { "$_".Trim() } | Where-Object { $_ }) | Select-Object -Last 3
            throw "설치 스크립트가 실패했습니다. $($lines -join ' ')"
        }
    } finally {
        $ErrorActionPreference = $previous
        if (Test-Path -LiteralPath $installer) { Remove-Item -LiteralPath $installer -Force }
    }
}

# Codex CLI는 설치 스크립트가 없어 실행 파일 묶음을 받아 이 폴더 안에 푼다. 묶음 안의 본체 이름을 codex.exe로 바꾼다.
function Install-Codex {
    $archive = Join-Path $Runtime 'codex.zip'
    $unpack = Join-Path $Runtime 'unpack'
    $target = Split-Path -Parent $CodexExe
    New-Item -ItemType Directory -Force $Runtime | Out-Null
    Write-Note '받아서 설치하는 중...'
    Get-File $CodexUrl $archive
    foreach ($folder in $unpack, $target) {
        if (Test-Path -LiteralPath $folder) { Remove-Item -LiteralPath $folder -Recurse -Force }
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $unpack)
    $exe = Get-ChildItem -LiteralPath $unpack -Filter 'codex-*-windows-msvc.exe' | Select-Object -First 1
    if (-not $exe) { throw '받은 묶음에 실행 파일이 없습니다.' }
    Rename-Item -LiteralPath $exe.FullName -NewName (Split-Path -Leaf $CodexExe)
    Move-Item -LiteralPath $unpack -Destination $target
    Remove-Item -LiteralPath $archive -Force
}

function Install-Cli([string]$key) {
    switch ($key) {
        'claude' { Invoke-Installer $ClaudeInstaller }
        'codex' { Install-Codex }
        'agy' { Invoke-Installer $AgyInstaller }
    }
    if (-not (Find-Cli $key)) { throw '설치 파일이 놓이지 않았습니다.' }
}

# 로그인돼 있지 않으면 로그인 창을 띄우고, 로그인이 끝나면 창을 닫고 넘어간다 (로그인만은 본인이 해야 한다)
function Start-CliLogin([string]$key) {
    $cli = $Clis[$key]
    $exe = Find-Cli $key
    if (Test-Run $exe $cli.Check) { return }
    Write-Note "$($cli.Name) 로그인 창을 엽니다. $($cli.Account) 계정으로 로그인하면 자동으로 다음으로 넘어갑니다."
    $window = if ($cli.Login.Count) {
        Start-Process -FilePath $exe -ArgumentList $cli.Login -PassThru
    } else {
        Start-Process -FilePath $exe -PassThru
    }
    $deadline = (Get-Date).AddMinutes(10)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        $closed = $window.HasExited
        if (Test-Run $exe $cli.Check) {
            if (-not $window.WaitForExit(5000)) { Stop-Process -Id $window.Id -Force -ErrorAction SilentlyContinue }
            Write-Note '로그인을 확인했습니다.'
            return
        }
        if ($closed) { break }
    }
    Write-Note '로그인을 확인하지 못했습니다. 다시 실행하면 로그인 창이 다시 열립니다.'
}

# 번역 AI 연결 프로그램을 준비한다. 하나도 없어 고른 것($choice)이 있으면 설치하고, 로그인된 것이 없으면 로그인 창을 띄운다.
# 실패해도 프로그램은 켠다.
function Initialize-TranslationCli([string]$choice) {
    try {
        if ($choice) {
            $cli = $Clis[$choice]
            Write-Step "[3/4] 번역 AI 연결 프로그램($($cli.Name))을 설치합니다 ($(Format-Size $cli.Mb))."
            Install-Cli $choice
            Start-CliLogin $choice
            return
        }
        $installed = @(Get-InstalledClis)
        foreach ($key in $installed) {
            if (Test-Run (Find-Cli $key) $Clis[$key].Check) { return }
        }
        Write-Step '[3/4] 번역 AI에 로그인합니다.'
        $key = if ($installed.Count -eq 1) { $installed[0] } else { Select-Cli $installed '어느 AI에 로그인할까요?' }
        Start-CliLogin $key
    } catch {
        Write-Note "번역 AI를 준비하지 못했습니다: $($_.Exception.Message)"
        Write-Note '프로그램은 그대로 켭니다. 번역하려면 다시 실행해 주세요.'
    }
}

# 처음 설치라면 필요한 디스크 공간을 알리고 설치할지 묻는다. 받을 것이 없으면 아무 말도 하지 않는다.
# 아니요를 고르면 $false.
function Confirm-Install {
    $parts = @()
    $total = 0
    $firstInstall = $false
    if (-not (Test-PythonReady) -and -not (Test-BasePythonReady)) {
        $parts += "Python $(Format-Size $PythonMb)"
        $total += $PythonMb
    }
    if (-not (Test-PythonReady) -or -not (Test-PackagesInstalled)) {
        $size = if (Test-NvidiaCard) { $PackagesMb } else { $PackagesCpuMb }
        $parts += "필요한 프로그램 $(Format-Size $size)"
        $total += $size
        $firstInstall = $true
    }
    if ($total -eq 0) { return $true }
    if (-not $firstInstall) {
        Write-Host "$($parts -join ' / ')를 내려받아 설치합니다." -ForegroundColor Yellow
        return $true
    }
    Assert-FreeSpace
    Write-Host "추가 설치가 필요합니다. 디스크 공간이 약 ${FreeGbNeeded}GB 필요합니다." -ForegroundColor Yellow
    while ($true) {
        $answer = (Read-Host '설치할까요? [Y] 예 / [N] 아니요 (Enter는 예)').Trim().ToLower()
        if ($answer -in '', 'y', 'yes', '예', 'ㅛ') { return $true }
        if ($answer -in 'n', 'no', '아니요', '아니오', 'ㅜ') { return $false }
    }
}

$installLease = $null
try {
    try {
        $installLease = Enter-LauncherLock $Requirements
        if ($null -eq $installLease) {
            Write-Host '이 설치 경로에서 프로그램이 이미 준비 또는 실행 중입니다. 기존 창을 이용해 주세요.'
            exit 2
        }
        if (-not (Confirm-Install)) {
            Write-Host '설치하지 않고 닫습니다.'
            exit 0
        }
        $choice = ''
        if (-not @(Get-InstalledClis).Count) {
            $choice = Select-Cli @($Clis.Keys) '번역에 쓸 AI를 고르세요. 고른 AI의 구독 계정이 있어야 합니다.'
        }
        Initialize-Python
        Install-Packages
        Initialize-TranslationCli $choice
    } catch {
        Write-Host ''
        Write-Host "문제가 생겨 멈췄습니다: $($_.Exception.Message)" -ForegroundColor Red
        Write-Host '다시 실행하면 끝난 단계는 건너뛰고 이어서 합니다.'
        exit 1
    }

    Write-Step '[4/4] 시작합니다. 브라우저에 화면이 열립니다.'
    Write-Note '이 창을 닫으면 프로그램도 꺼집니다.'
    Write-Host ''
    & $Python (Join-Path $PSScriptRoot 'main.py')
    exit $LASTEXITCODE
} finally {
    if ($null -ne $installLease) {
        try { $installLease.Dispose() } catch {}
    }
}
