# Image de base deja presente sur le serveur (Docker Hub est bloque par le pare-feu).
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel

# DEBIAN_FRONTEND evite qu'apt pose des questions (fuseau horaire...) pendant la construction.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Cree un utilisateur avec ton UID/GID : les fichiers crees dans le conteneur t'appartiennent.
# Si le groupe existe deja dans l'image, on le reutilise.
ARG USER_UID
ARG USER_GID
RUN (getent group $USER_GID || groupadd -g $USER_GID dev) \
    && useradd -l -m -u $USER_UID -g $USER_GID -s /bin/bash dev
USER dev
