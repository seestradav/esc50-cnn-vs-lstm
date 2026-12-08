"""Descarga ESC-50 en data/raw/ESC-50-master (alternativa a download_data.sh que funciona en Windows).
Uso: python scripts/download_data.py
"""
import urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw"
URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
ZIP = DEST / "ESC-50-master.zip"

DEST.mkdir(parents=True, exist_ok=True)
if not (DEST / "ESC-50-master" / "audio").is_dir():
    if not ZIP.exists():
        print("Descargando ESC-50 (~600 MB)...")
        urllib.request.urlretrieve(URL, ZIP)
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(DEST)
n = len(list((DEST / "ESC-50-master" / "audio").glob("*.wav")))
print(f"Clips: {n}  (esperado: 2000)")
