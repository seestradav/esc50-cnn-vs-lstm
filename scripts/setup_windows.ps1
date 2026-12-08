# Entorno para Windows con GPU NVIDIA (incluye RTX serie 50 / Blackwell).
# Uso, en PowerShell desde la raiz del repo:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# Requiere Python 3.10-3.12 (python.org) y el driver NVIDIA actualizado.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path .venv)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3.12 -m venv .venv } else { python -m venv .venv }
}
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# PyTorch con CUDA 12.8: es la version que soporta la serie RTX 50.
# Un "pip install torch" normal en Windows instala la version SOLO CPU.
& $py -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt

& $py -c "import torch; ok=torch.cuda.is_available(); print('CUDA disponible:', ok); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NINGUNA - revisa driver e instalacion')"
