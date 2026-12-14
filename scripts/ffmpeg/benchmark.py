"""
Compare l'encodage et le decodage video sur GPU (NVENC/NVDEC) et sur CPU (libx264).

Usage : python scripts/ffmpeg/benchmark.py <video>
Resultat : un tableau dans le terminal et /work/ffmpeg/benchmark/benchmark.csv
"""

import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

OUT_DIR = Path("/work/ffmpeg/benchmark")


def build_configs(video: str) -> dict[str, list[str]]:
    """
    Renvoie les commandes ffmpeg a comparer : nom -> liste d'arguments.
    Chaque commande reencode `video` en H.264 vers OUT_DIR / "<nom>.mp4".
    """
    return {
        # Exemple deja rempli : encodage sur CPU, reglage par defaut
        # (toutes les configurations doivent produire la meme cadence : -r 30)
        "cpu_x264": ["ffmpeg", "-y", "-i", video, "-r", "30", "-c:v", "libx264", "-an",
                     str(OUT_DIR / "cpu_x264.mp4")],
        # TODO : CPU, libx264 avec -preset ultrafast
        # TODO : GPU, encodage h264_nvenc (decodage sur CPU)
        # TODO : GPU, decodage + encodage sur GPU (-hwaccel cuda ...)
    }


def run(command: list[str]) -> float:
    """Lance une commande et renvoie sa duree en secondes."""
    start = time.perf_counter()
    subprocess.run(command, check=True, capture_output=True)
    return time.perf_counter() - start


def main():
    video = sys.argv[1]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, command in build_configs(video).items():
        print(f"{name}...")
        seconds = run(command)
        output = Path(command[-1])
        rows.append({
            "config": name,
            "temps (s)": round(seconds, 1),
            "taille (Mo)": round(output.stat().st_size / 1e6, 1),
            # TODO : ajouter la vitesse (duree de la video / temps d'encodage)
            # TODO (bonus) : la qualite, avec le filtre ssim de ffmpeg.
            # Avant de croire les chiffres, teste ta mesure sur un encodage sans perte (-crf 0).
        })

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT_DIR / "benchmark.csv", index=False)


if __name__ == "__main__":
    main()
