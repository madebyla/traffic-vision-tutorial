"""
Prepare les extraits video du split test pour DeepStream (J4).

Usage : python scripts/ffmpeg/prepare_clips.py
"""

import subprocess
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
    Souviens-toi des exercices 1 et 2 : rotation et cadence des videos BDD100K.
    """
    # TODO : completer la liste des arguments, par exemple
    # ["ffmpeg", "-y", "-i", str(video), ..., str(clip)]
    raise NotImplementedError


def main():
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(VIDEOS_DIR.iterdir())[:NB_CLIPS]
    # TODO : regarde les noms des videos choisies. Sont-elles variees ?
    # Choisis plutot NB_CLIPS videos au hasard, de facon reproductible (module random).

    for video in videos:
        clip = CLIPS_DIR / f"{video.stem}.mp4"
        print(f"{video.name} -> {clip}")
        subprocess.run(build_command(video, clip), check=True)

    # TODO : verifier chaque extrait avec ffprobe (codec, resolution, cadence, duree),
    # afficher un resume d'une ligne par extrait et signaler ceux qui ne sont pas conformes.


if __name__ == "__main__":
    main()
