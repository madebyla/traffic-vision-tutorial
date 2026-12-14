#!/usr/bin/env bash
# La demo en une commande (#8, exercice 3). A lancer dans le terminal SSH du serveur, dossier du depot :
#   bash scripts/demo/demo.sh /work/clips/<extrait>.mp4
# Enchaine 4 etapes, chacune dans son conteneur :
#   1. train      : le champion MLflow + softmax -> /work/models/deepstream/vehicle_classifier.onnx (#7)
#   2. train      : la config deepstream-app de cet extrait -> /work/demo/<extrait>/app.txt
#   3. deepstream : detecteur + suivi + classifieur -> /work/demo/<extrait>/annotated.mp4
#   4. train      : brut et annote cote a cote, avec un titre -> /work/demo/<extrait>/demo.mp4

# -e : s'arreter a la 1re commande qui echoue ; -u : une variable non definie est une erreur ;
# -o pipefail : une erreur au milieu d'un " a | b " compte aussi. Sans ca, le script continuerait apres une erreur.
set -euo pipefail

# Le 1er argument ($1) ; ${1:?message} arrete le script avec ce message s'il manque.
CLIP=${1:?"usage : bash scripts/demo/demo.sh /work/clips/<extrait>.mp4"}
NAME=$(basename "$CLIP" .mp4)   # /work/clips/abc.mp4 -> abc
OUT=/work/demo/$NAME            # chemin vu des conteneurs ; sur le serveur : ~/trafic_work/demo/$NAME

# Le script tourne sur le serveur, mais les commandes dans les conteneurs : le chemin donne doit etre celui vu des
# conteneurs. [[ "$CLIP" != /work/* ]] est vrai s'il ne commence pas par /work/ ; >&2 ecrit sur la sortie d'erreur.
if [[ "$CLIP" != /work/* ]]; then
    echo "Donner le chemin vu des conteneurs (/work/clips/...), pas celui du serveur (~/trafic_work/...)" >&2
    exit 1
fi

# docker compose cherche docker-compose.yml dans le dossier courant : se placer a la racine du depot,
# ou que soit lance le script ($0 = le chemin du script).
cd "$(dirname "$0")/../.."

# Les deux conteneurs doivent tourner. --no-recreate : ne pas toucher a un conteneur qui existe deja. Sans lui,
# `up` recree train (demarre par VS Code avec ses propres reglages) et coupe le Dev Container. Contrepartie : un
# conteneur qui a perdu les GPU n'est pas repare ici (--force-recreate a la main).
docker compose up -d --no-recreate train
docker compose --profile deepstream up -d --no-recreate deepstream

# TODO (exercice 3) : les 4 etapes, une commande chacune, avec docker compose exec.
# - exec -T : sans terminal interactif (obligatoire dans un script : sinon " the input device is not a TTY "
#   quand le script n'est pas lance a la main) ;
# - les chemins sont ceux vus DES CONTENEURS : /workspace/... pour le depot (ou relatifs, le dossier de travail des
#   deux conteneurs est /workspace), /work/... pour les donnees ; "$CLIP" et "$OUT" entre guillemets ;
# - etape 1 : scripts/deepstream/prepare_onnx.py ; etape 2 : scripts/demo/make_config.py "$CLIP" ;
#   etape 3 : deepstream-app -c "$OUT/app.txt" ; etape 4 : scripts/demo/side_by_side.py "$CLIP".
# Piege : python n'existe que dans train, deepstream-app que dans deepstream.
# Puis retirer les deux lignes ci-dessous, sinon le script s'arrete avant la fin.
echo "TODO (exercice 3) : les 4 etapes" >&2
exit 1

echo "Demo prete : $OUT/demo.mp4 (sur le serveur : ~/trafic_work/demo/$NAME/demo.mp4)"
