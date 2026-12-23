<#
U1 Scan Studio setup: a private Python 3.10 environment in .venv (uv, no system Python needed), the packages,
optionally the model-building packages (NVIDIA graphics card), and a Start menu / desktop shortcut.
  powershell -ExecutionPolicy Bypass -File setup.ps1 [-Gpu auto|yes|no] [-NoShortcut]
Run again any time: it only adds what is missing.
#>
param([ValidateSet("auto", "yes", "no")][string]$Gpu = "auto", [switch]$NoShortcut)
# Windows PowerShell 5.1 turns a native program's stderr (uv's progress lines) into errors: "Stop" would abort on
# them, so cmdlets get -ErrorAction Stop and native programs are checked by exit code
$ErrorActionPreference = "Continue"
$AppDir = $PSScriptRoot
Set-Location $AppDir
New-Item -ItemType Directory -Force (Join-Path $AppDir ".tools") | Out-Null
Start-Transcript -Path (Join-Path $AppDir ".tools\setup.log") -Append | Out-Null
trap { Write-Host "Setup failed: $_" -ForegroundColor Red; Write-Host "Log: $AppDir\.tools\setup.log"; Stop-Transcript | Out-Null; exit 1 }
function Step($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Yellow }

# 1. uv (a small Python installer, kept inside the app folder)
$UvDir = Join-Path $AppDir ".tools\uv"; $Uv = Join-Path $UvDir "uv.exe"
if (-not (Test-Path $Uv)) {
    Step "Downloading uv"
    New-Item -ItemType Directory -Force $UvDir -ErrorAction Stop | Out-Null
    $zip = Join-Path $env:TEMP "uv-x86_64-pc-windows-msvc.zip"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = "SilentlyContinue"   # PowerShell 5.1's progress bar makes the download very slow
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip -UseBasicParsing -ErrorAction Stop
    Expand-Archive $zip -DestinationPath $UvDir -Force -ErrorAction Stop; Remove-Item $zip
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $AppDir ".tools\python"
$env:UV_CACHE_DIR = Join-Path $AppDir ".tools\cache"

# 2. Python 3.10 + packages
$Py = Join-Path $AppDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Step "Python 3.10"; & $Uv venv .venv --python cpython-3.10-windows-x86_64 --managed-python; if ($LASTEXITCODE) { throw "uv venv failed" } }
Step "Packages"
& $Uv pip install --python $Py -r requirements.txt -r requirements-cloud.txt; if ($LASTEXITCODE) { throw "package install failed" }

# 3. model building: NVIDIA graphics card only
$hasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$choice = Join-Path $AppDir ".tools\gpu_choice.txt"   # written by the installer (its "Build 3D models on this PC" box)
if ($Gpu -eq "auto" -and (Test-Path $choice)) { $Gpu = (Get-Content $choice -Raw).Trim() }
if ($Gpu -eq "auto") { $Gpu = $(if ($hasNvidia) { "yes" } else { "no" }) }
if ($Gpu -eq "yes" -and -not $hasNvidia) { Write-Host "No NVIDIA driver found (nvidia-smi): skipping model building. Scans can be exported and built on another PC." -ForegroundColor DarkYellow; $Gpu = "no" }
if ($Gpu -eq "yes") {
    Step "Model building (PyTorch with CUDA, about 3 GB)"
    & $Uv pip install --python $Py --index-strategy unsafe-best-match -r requirements-gpu.txt; if ($LASTEXITCODE) { throw "GPU package install failed" }
    & $Py -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
} else { Write-Host "Model building not installed: this PC scans; export scans to build them on a PC with an NVIDIA card, or build in the cloud (Build on > Cloud)." }

# 4. shortcuts
if (-not $NoShortcut) {
    Step "Shortcuts"
    $ws = New-Object -ComObject WScript.Shell
    foreach ($dir in @([Environment]::GetFolderPath("Programs"), [Environment]::GetFolderPath("Desktop"))) {
        $s = $ws.CreateShortcut((Join-Path $dir "U1 Scan Studio.lnk"))
        $s.TargetPath = Join-Path $AppDir ".venv\Scripts\pythonw.exe"; $s.Arguments = "`"$AppDir\app\desktop.py`""
        $s.WorkingDirectory = $AppDir; $s.IconLocation = "$AppDir\app\icon.ico"; $s.Save()
    }
}
Remove-Item (Join-Path $AppDir ".tools\setup_pending") -ErrorAction SilentlyContinue
Step "Done. Start U1 Scan Studio from the Start menu or the desktop."
Stop-Transcript | Out-Null
