"""
Ecrit la config deepstream-app de la demo pour un extrait (#8, fourni). A lancer dans le conteneur train :
part de configs/deepstream/app.txt (le pipeline du #7) et ne change que l'entree, la sortie et le mode.

Usage : python scripts/demo/make_config.py /work/clips/<extrait>.mp4
Resultat : /work/demo/<extrait>/app.txt, lu par deepstream-app (scripts/demo/demo.sh)
"""

import sys
from pathlib import Path

from trafic.deepstream import set_option

APP = Path("/workspace/configs/deepstream/app.txt")  # le pipeline du #7 : detecteur + suivi + classifieur
DEMO_DIR = Path("/work/demo")                         # un dossier par extrait


def main():
    clip = Path(sys.argv[1])
    if not clip.exists():
        sys.exit(f"Extrait introuvable : {clip} (un chemin vu du conteneur, /work/clips/...)")

    # Le dossier est cree ici, par l'utilisateur dev : DeepStream (root) y ecrira, et on pourra encore
    # le modifier depuis le Dev Container (le piege du #7).
    out_dir = DEMO_DIR / clip.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # (section, cle, valeur) : tout le reste du pipeline est celui du #7.
    changes = [
        ("source0", "uri", f"file://{clip}"),                          # file:// + chemin absolu = 3 barres obliques
        ("sink0", "type", "3"),                                        # un fichier MP4
        ("sink0", "output-file", str(out_dir / "annotated.mp4")),
        ("tests", "file-loop", "0"),                                   # une seule fois, pas en boucle
        ("tracker", "enable", "1"),
        ("secondary-gie0", "enable", "1"),
    ]
    text = APP.read_text()
    for section, key, value in changes:
        text = set_option(text, section, key, value)

    config = out_dir / "app.txt"
    config.write_text(text)
    print(f"Ecrit : {config}")


if __name__ == "__main__":
    main()
