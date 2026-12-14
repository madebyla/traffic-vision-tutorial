# Trucs et astuces

Bloc-notes de ce que j'apprends au fil du projet.

## Docker et Dev Container

- **Reopen in Container démarre les conteneurs** : VS Code lance l'équivalent de `docker compose up -d`, donc `train` **et** `mlflow` (pas `deepstream`, qui a besoin de `--profile deepstream`).
- **Fermer VS Code n'arrête pas les conteneurs** (`"shutdownAction": "none"` dans `.devcontainer/devcontainer.json`, pour ne pas couper un entraînement). En fin de journée, sur le serveur : `docker compose down`.
- **`docker compose down` ne perd rien** : le code et `~/trafic_work` sont sur le serveur, pas dans les conteneurs. Seuls les conteneurs sont supprimés.
- **Volumes = même dossier, pas une copie** : `/workspace` dans le conteneur **est** `~/traffic-vision-tutorial` sur le serveur. Une modification d'un côté se voit de l'autre.
- **Un `pip install` à la main est perdu** quand le conteneur est recréé : ajouter la bibliothèque dans `docker/train/requirements.txt` puis `docker compose build`.
- **Docker n'existe pas dans le conteneur** : les commandes `docker compose` se tapent dans un terminal SSH sur le serveur.
- **Un seul VS Code suffit** : dans la fenêtre du Dev Container, `Ctrl+Shift+P` -> *Terminal: Create New Integrated Terminal (Local)* ouvre un terminal sur le PC, puis `ssh identifiant@serveur` -> on est sur le serveur, à côté du terminal du conteneur.

## Réseau

- **MLflow s'ouvre sur `localhost`** : VS Code fait passer le port dans le tunnel SSH. Le navigateur du PC parle à `localhost:5000`, c'est le MLflow du serveur qui répond.
- **`curl` marche mais pas `docker pull`** : une image vient de deux endroits, le registre (la liste des fichiers) et un CDN (les fichiers eux-mêmes). Il faut que les deux soient ouverts.
- **Tester un accès sans rester bloquée** : `curl -sI --max-time 10 https://site; echo "code retour : $?"` (0 = OK, 28 = timeout, 7 = connexion impossible).

## Terminal

- **`~`** = mon dossier personnel, quel que soit son vrai chemin.
- **`tail -1 fichier`** : dernière ligne ; **`tail -f fichier`** : suit le fichier en direct (Ctrl+C pour sortir). **`head -5`** : les 5 premières lignes.
- **Lancer une commande longue en arrière-plan** : `nohup commande > ~/fichier.log 2>&1 &`. Elle continue même si la connexion SSH coupe ; on suit avec `tail -f ~/fichier.log`.
- **`echo $?`** : code retour de la dernière commande (0 = succès).

## Git

- **`.env` n'est jamais commité** : il contient les valeurs propres à la machine. `.env.example` sert de modèle.

## Python

- **Versions épinglées** (`==`) : une version peut ne pas exister (`onnxruntime-gpu==1.20.1`), et une dépendance non épinglée peut tout casser en sortant une nouvelle version (`sqlalchemy` 2.1 avec MLflow 2.22).
