"""
Prepare les extraits video du split test pour DeepStream (J4).

Usage : python scripts/ffmpeg/prepare_clips.py
"""

import subprocess
import random
from pathlib import Path

VIDEOS_DIR = Path("/datasets/bdd100k/videos/test")
CLIPS_DIR = Path("/work/clips")
NB_CLIPS = 10      # nombre d'extraits
DURATION = 15      # duree de chaque extrait, en secondes


def build_command(video: Path, clip: Path) -> list[str]:
    """
    Construit la commande ffmpeg qui transforme une video en extrait pour DeepStream.

    L'extrait doit etre : un MP4 en H.264, de DURATION secondes,
    en 1280x720 a 30 images par seconde, sans son, encode sur le GPU.
    """
    return ["ffmpeg", "-y", "-i", str(video), "-r", "30", "-an", "-t", str(DURATION), "-c:v", "h264_nvenc", str(clip)]


def main():
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(VIDEOS_DIR.iterdir())
    random.seed(0)
    videos = random.sample(videos, NB_CLIPS)

    clips = []
    for video in videos:
        clip = CLIPS_DIR / f"{video.stem}.mp4"
        subprocess.run(build_command(video, clip), check=True)
        clips.append(clip)

    # TODO : verifier chaque extrait avec ffprobe (codec, resolution, duree)
    # et afficher un resume.
    for clip in clips:
        print(f"{clip.name}")
        result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", 
                        "stream=codec_name,width,height,avg_frame_rate,duration", "-of", "csv=p=0",str(clip)],
                        capture_output=True, text=True, check=True)
        print(f"{clip.name} : {result.stdout.strip()}")
        codec, width, height, fps, duration = result.stdout.strip().split(",")

        assert codec == "h264", f"{clip.name} : mauvais codec"
        assert width == "1280", f"{clip.name} : mauvaise largeur"
        assert height == "720", f"{clip.name} : mauvaise longueur"
        assert fps == "30/1", f"{clip.name} : mauvais framerate"

if __name__ == "__main__":
    main()
