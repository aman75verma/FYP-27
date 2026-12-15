"""
MediTOD (FYP-27) Self-Contained Project Setup
=============================================
Bootstraps the entire project inside this directory ("in a box"):
  1. Creates/verifies .venv and installs requirements.txt
  2. Verifies local NER & DAC checkpoints in pipeline/models/
  3. Pulls OpenBioLLM-8B GGUF into pipeline/models/ollama/

Usage:
    python setup.py              # Full setup & model download
    python setup.py --skip-llm   # Skip 4.9GB Ollama pull
    python setup.py --check-only # Verify everything is in place
"""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
MODELS_DIR = ROOT / "pipeline" / "models"
NER_CKPT = MODELS_DIR / "ner" / "best_model.pt"
DAC_CKPT = MODELS_DIR / "dac" / "best_dac_model.pt"
OLLAMA_MODELS_DIR = MODELS_DIR / "ollama"
OLLAMA_MODEL = "hf.co/bartowski/OpenBioLLM-Llama3-8B-GGUF:Q4_K_M"


def venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def ensure_venv_and_deps(check_only: bool = False) -> Path:
    py = venv_python()
    if not py.exists():
        if check_only:
            raise RuntimeError(f"Missing virtual environment at {VENV_DIR}")
        print(f"[1/3] Creating virtual environment at {VENV_DIR}...")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])

    if not check_only:
        print("[1/3] Installing/verifying Python dependencies from requirements.txt...")
        subprocess.check_call([str(py), "-m", "pip", "install", "-r", str(REQUIREMENTS), "--quiet"])
    else:
        subprocess.check_call([str(py), "-m", "pip", "check"])
    print(f"  [OK] Python environment ready: {py}")
    return py


def check_checkpoints() -> None:
    print("[2/3] Checking fine-tuned NER & DAC checkpoints...")
    for label, path in [("NER", NER_CKPT), ("DAC", DAC_CKPT)]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {label} checkpoint at {path}. "
                "Place the trained .pt file in pipeline/models/ before running."
            )
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  [OK] {label}: {path} ({size_mb:.1f} MB)")


def find_ollama_exe() -> str:
    exe = shutil.which("ollama")
    if exe:
        return exe
    if os.name == "nt":
        win_default = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if win_default.exists():
            return str(win_default)
    raise RuntimeError(
        "Ollama CLI not found. Install Ollama from https://ollama.com/download and re-run setup.py."
    )


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _server_ready(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=1) as resp:
            return resp.status == 200
    except Exception:
        return False


def _ollama_has_model(base_url: str, model_tag: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=2) as resp:
            import json
            data = json.loads(resp.read().decode("utf-8"))
            names = [m.get("name", "") for m in data.get("models", [])]
            return any(model_tag in n or n in model_tag for n in names)
    except Exception:
        return False


def ensure_ollama_model(check_only: bool = False) -> None:
    print("[3/3] Checking project-local OpenBioLLM diagnosis model...")
    OLLAMA_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ollama_exe = find_ollama_exe()

    # Use port 11435 if 11434 is already taken by another Ollama instance
    port = 11435 if _port_open(11434) else 11434
    host = f"127.0.0.1:{port}"
    base_url = f"http://{host}"

    env = os.environ.copy()
    env["OLLAMA_MODELS"] = str(OLLAMA_MODELS_DIR)
    env["OLLAMA_HOST"] = host

    server_proc = None
    try:
        if not _port_open(port):
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            server_proc = subprocess.Popen(
                [ollama_exe, "serve"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            for _ in range(30):
                if _server_ready(base_url):
                    break
                time.sleep(0.5)

        if _ollama_has_model(base_url, OLLAMA_MODEL):
            print(f"  [OK] Diagnosis model present in {OLLAMA_MODELS_DIR}")
            return

        if check_only:
            raise RuntimeError(f"Diagnosis model {OLLAMA_MODEL} not found in {OLLAMA_MODELS_DIR}")

        print(f"  Pulling {OLLAMA_MODEL} into {OLLAMA_MODELS_DIR} (this may take a few minutes)...")
        subprocess.check_call([ollama_exe, "pull", OLLAMA_MODEL], env=env)
        print(f"  [OK] Diagnosis model stored at {OLLAMA_MODELS_DIR}")
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-contained setup for MediTOD (FYP-27)")
    parser.add_argument("--skip-llm", action="store_true", help="Skip downloading the Ollama diagnosis model")
    parser.add_argument("--check-only", action="store_true", help="Verify environment and models without modifying anything")
    args = parser.parse_args()

    py = ensure_venv_and_deps(check_only=args.check_only)
    check_checkpoints()
    if not args.skip_llm:
        ensure_ollama_model(check_only=args.check_only)

    print("\nAll checks passed. Project is self-contained and ready.")
    print(f"Run the app with: {py} -m streamlit run pipeline/app.py --server.port 8501")


if __name__ == "__main__":
    main()
