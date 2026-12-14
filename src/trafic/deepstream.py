"""
Outils pour les configurations de deepstream-app (#8).

Une config deepstream-app est un texte a sections :
    [source0]
    enable=1
    uri=file:///work/clips/a.mp4
La meme cle (enable, gpu-id...) se retrouve dans plusieurs sections : pour changer une valeur, il faut
d'abord trouver la bonne section, puis la cle dans cette section.
"""


def set_option(text: str, section: str, key: str, value: str) -> str:
    """
    Renvoie une copie de la config text ou la cle key de la section [section] vaut value.

    - seule la ligne " key=... " de la section [section] change ; toutes les autres lignes restent identiques,
      commentaires compris ;
    - une ligne commentee (" #key=... ") n'est pas une cle : elle ne change pas ;
    - si la cle n'existe pas dans cette section, leve KeyError (une faute de frappe ne doit pas passer
      en silence, comme la cle " hieght " ignoree au #7).
    """
    # (exercice 1)
    # 1. lines = text.splitlines() ; current = None (la section en cours) ; found = False
    current_section = None
    found = False
    lines = text.splitlines()
    for i, line in enumerate(lines):
    # 2. pour chaque ligne (enumerate, pour pouvoir remplacer lines[i]) :
    #    - une ligne qui commence par "[" et finit par "]" ouvre une section : current = son nom, sans les crochets
    #      (line.strip()[1:-1]) ;
    #    - si current == section et que la ligne commence par f"{key}=" : lines[i] = f"{key}={value}", found = True
      if line.startswith("[") and line.endswith("]"):
        current_section = line.strip()[1:-1]
      if current_section == section and line.startswith(f"{key}="):
        lines[i] = f"{key}={value}"
        found = True
    # 3. si rien n'a ete trouve : raise KeyError(f"[{section}] {key}")
    if not found:
      raise KeyError(f"[{section}] {key}")
    # 4. renvoyer "\n".join(lines) + "\n"
    # Pieges : "enable=" existe dans presque toutes les sections (d'ou le suivi de la section en cours) ;
    # comparer le debut de la ligne avec f"{key}=" (avec le signe egal), sinon "type" trouverait aussi "type-xyz=" ;
    # une ligne "#uri=..." commence par "#", pas par "uri=" : elle n'est donc pas modifiee, sans rien faire de plus.
    return "\n".join(lines) + "\n"
