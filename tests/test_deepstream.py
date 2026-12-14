"""
Tests de set_option (#8), sur une petite config ecrite a la main : sans DeepStream ni GPU.

Lancer : pytest tests/test_deepstream.py -v
"""

import pytest

from trafic.deepstream import set_option

CONFIG = """[source0]
enable=1
# l'adresse de la video
uri=file:///work/clips/a.mp4

[sink0]
enable=1
type=1
#output-file=/work/ancien.mp4
output-file=/work/deepstream/out.mp4
"""


def test_change_la_bonne_section():
    # Fourni : enable existe dans les deux sections, seule celle de [sink0] change.
    new = set_option(CONFIG, "sink0", "enable", "0")
    assert "[source0]\nenable=1\n" in new
    assert "[sink0]\nenable=0\n" in new


def test_garde_les_autres_lignes():
    # Fourni : une seule ligne change, commentaires et lignes vides compris ; la ligne commentee reste telle quelle.
    new = set_option(CONFIG, "sink0", "output-file", "/work/demo/a/annotated.mp4")
    old_lines, new_lines = CONFIG.splitlines(), new.splitlines()
    assert len(new_lines) == len(old_lines)
    changed = [(o, n) for o, n in zip(old_lines, new_lines) if o != n]
    assert changed == [("output-file=/work/deepstream/out.mp4", "output-file=/work/demo/a/annotated.mp4")]
    assert "#output-file=/work/ancien.mp4" in new


def test_cle_absente():
    # Fourni : une cle qui n'existe pas dans la section leve KeyError, au lieu de passer en silence.
    with pytest.raises(KeyError):
        set_option(CONFIG, "source0", "type", "3")    # type existe, mais dans [sink0]
    with pytest.raises(KeyError):
        set_option(CONFIG, "sink0", "hieght", "720")  # faute de frappe
