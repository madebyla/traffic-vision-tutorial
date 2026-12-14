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
        "cpu_x264": ["ffmpeg", "-y", "-i", video, "-r", "30", "-c:v", "libx264", "-an",
                     str(OUT_DIR / "cpu_x264.mp4")],
        # CPU, libx264 avec -preset ultrafast
        "cpu_x264_ultrafast": ["ffmpeg", "-y", "-i", video, "-r", "30", "-c:v", "libx264", "-an",
                     "-preset", "ultrafast", str(OUT_DIR / "cpu_x264_ultrafast.mp4")],
        # GPU, encodage h264_nvenc (decodage sur CPU)
        "gpu_h264_nvenc": ["ffmpeg", "-y", "-i", video, "-r", "30", "-c:v", "h264_nvenc", "-an",
                    str(OUT_DIR / "gpu_x264.mp4")],
        # GPU, decodage + encodage sur GPU (-hwaccel cuda ...)
        "gpu_h264_fullgpu": ["ffmpeg", "-y", "-hwaccel", "cuda", "-i", video, "-r", "30", "-c:v", "h264_nvenc", "-an",
                    str(OUT_DIR / "gpu_h264_fullgpu.mp4")],
    }


def run(command: list[str]) -> float:
    """Lance une commande et renvoie sa duree en secondes."""
    start = time.perf_counter()
    subprocess.run(command, check=True, capture_output=True)
    return time.perf_counter() - start


def ssim(output: Path, video: str) -> float:
    """Compare `output` a la video d'origine et renvoie le SSIM global (1 = identique)."""
    result = subprocess.run(
        ["ffmpeg", "-i", str(output), "-i", video,
         "-lavfi", "[1:v]fps=30[ref];[0:v][ref]ssim", "-f", "null", "-"],
        capture_output=True, text=True, check=True)
    return float(result.stderr.split("All:")[1].split(" ")[0])


def main():
    video = sys.argv[1]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    reference = OUT_DIR / "reference.mp4"
    run(["ffmpeg", "-y", "-i", video, "-r", "30", "-an", "-c:v", "libx264", "-crf", "0", str(reference)])

    duration = float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", 
            "stream=duration", "-of", "csv=p=0",video],
            capture_output=True, text=True, check=True).stdout)
    
    rows = []
    for name, command in build_configs(video).items():
        print(f"{name}...")
        seconds = run(command)
        output = Path(command[-1])
        rows.append({
            "config": name,
            "temps (s)": round(seconds, 1),
            "taille (Mo)": round(output.stat().st_size / 1e6, 1),
            "vitesse (x)": round(duration / seconds, 1),
            "SSIM": round(ssim(output, reference), 3),
        })

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT_DIR / "benchmark.csv", index=False)


if __name__ == "__main__":
    main()
