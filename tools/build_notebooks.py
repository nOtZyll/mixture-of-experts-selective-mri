"""Membuat ulang notebooks/*.ipynb dari definisi sel di tools/nb_part_*.py (tanpa menjalankannya).

Jalankan:  python tools/build_notebooks.py               (semua notebook)
           python tools/build_notebooks.py 02 05        (hanya notebook berawalan 02 dan 05)
Notebook hasilnya tidak berisi output dan MENIMPA notebook lama beserta outputnya.
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
import nb_part_a  # noqa: E402
import nb_part_b  # noqa: E402
import nb_part_c  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "notebooks"


def main():
    OUT.mkdir(exist_ok=True)
    only = sys.argv[1:]
    for part in (nb_part_a, nb_part_b, nb_part_c):
        for name, cells in part.NOTEBOOKS.items():
            if only and not any(name.startswith(p) for p in only):
                continue
            nb = nbf.v4.new_notebook()
            nb.cells = cells
            nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}}
            nbf.validate(nb)
            nbf.write(nb, OUT / name)
            print(OUT / name)


if __name__ == "__main__":
    main()
