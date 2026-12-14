"""
Verifie que le conteneur train est pret. Usage : python scripts/check_env.py
"""

import os
import subprocess
import urllib.request

import torch


def check_gpu():
    """PyTorch voit-il les GPU ?"""
    return torch.cuda.is_available(), f"{torch.cuda.device_count()} GPU visibles"


def check_ffmpeg_gpu():
    """FFmpeg sait-il encoder une video sur le GPU (h264_nvenc) ?"""
    cmd = "ffmpeg -loglevel error -f lavfi -i testsrc=duration=1 -c:v h264_nvenc -f null -"
    result = subprocess.run(cmd.split(), capture_output=True, text=True, check=False)
    return result.returncode == 0, result.stderr.strip() or "encodage GPU OK"


def check_dataset():
    """Le dataset est-il visible ?"""
    files = os.listdir("/datasets/bdd100k")
    return len(files) > 0, f"/datasets/bdd100k contient : {files[:5]}"


def check_mlflow():
    """Le serveur MLflow repond-il ?"""
    try:
        urllib.request.urlopen("http://mlflow:5000/health", timeout=5)
        return True, "MLflow repond"
    except OSError as err:
        return False, f"MLflow ne repond pas : {err}"


def check_work_dir():
    """Peut-on ecrire dans /work ?"""
    return os.access("/work", os.W_OK), "/work accessible en ecriture"


if __name__ == "__main__":
    for check in [check_gpu, check_ffmpeg_gpu, check_dataset, check_mlflow, check_work_dir]:
        try:
            ok, message = check()
        except Exception as err:  # une verification qui plante compte comme un echec
            ok, message = False, str(err)
        print("OK" if ok else "KO", check.__name__, ":", message)
