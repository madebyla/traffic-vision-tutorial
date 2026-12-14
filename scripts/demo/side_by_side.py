"""
Video de demonstration (#8, exercice 2) : l'extrait d'origine et la video annotee par DeepStream cote a cote,
avec un titre. A lancer dans le conteneur train (Dev Container).

Usage : python scripts/demo/side_by_side.py /work/clips/<extrait>.mp4
Lit /work/demo/<extrait>/annotated.mp4, ecrit /work/demo/<extrait>/demo.mp4
"""

import subprocess
import sys
from pathlib import Path

DEMO_DIR = Path("/work/demo")
TITLE = "Gauche - video brute     Droite - detecteur + suivi + mon classifieur"  # ni " : " ni apostrophe (voir les pieges)
WIDTH = 1920  # largeur finale : 2 x 1280 serait trop large pour la plupart des ecrans


def build_command(original: Path, annotated: Path, out: Path) -> list[str]:
    """
    La commande ffmpeg (une liste, comme au #1) qui :
    - met original a gauche et annotated a droite (les deux en 1280 x 720) ;
    - reduit le tout a WIDTH de large, en gardant les proportions ;
    - ecrit TITLE en haut, centre, en blanc sur un bandeau semi-transparent ;
    - encode sur le GPU (NVENC, #1), sans son, dans out (ecrase s'il existe).
    """
    # TODO (exercice 2)
    # - deux entrees : "-i", str(original), "-i", str(annotated) ; elles s'appellent ensuite [0:v] et [1:v]
    # - un seul -filter_complex, une chaine de filtres separes par des virgules (voir l'exemple jouet) :
    #     [0:v][1:v]hstack=inputs=2       cote a cote
    #     scale=WIDTH:-2                  -2 = la hauteur qui garde les proportions, et paire (exige par H.264)
    #     drawtext=text=...:x=(w-text_w)/2:y=20:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.5
    # - "-c:v", "h264_nvenc", "-an", "-y" (comme au #1)
    # Pieges : dans drawtext, " : " separe les options : un " : " dans le texte la casse (d'ou le TITLE sans " : ") ;
    # le texte s'entoure d'apostrophes : text='...' (dans la liste Python, pas de guillemets en plus : subprocess
    # n'utilise pas de shell) ; hstack exige deux videos de meme hauteur.
    # Pieges rencontres :
    # - "-f", "lavfi" seulement pour les mires fabriquees de l'exemple jouet : devant un vrai fichier, FFmpeg
    #   chercherait un filtre nomme comme le fichier ;
    # - TITLE et WIDTH sont des constantes : sans f-string, la video afficherait le mot " TITLE " ;
    # - le filtre entier est UN SEUL element de la liste. Pour le couper sur plusieurs lignes, des chaines qui se
    #   suivent SANS virgule entre elles (Python les colle) ; une virgule Python en ferait plusieurs arguments,
    #   et FFmpeg echouerait (CalledProcessError). Les virgules entre filtres sont DANS les guillemets.
    raise NotImplementedError


def main():
    clip = Path(sys.argv[1])
    out_dir = DEMO_DIR / clip.stem
    annotated = out_dir / "annotated.mp4"
    if not annotated.exists():
        sys.exit(f"Video annotee introuvable : {annotated} (lancer d'abord deepstream-app)")

    out = out_dir / "demo.mp4"
    subprocess.run(build_command(clip, annotated, out), check=True)
    print(f"Ecrit : {out}")


if __name__ == "__main__":
    main()
