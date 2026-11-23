"""Membuat ulang notebooks/*.ipynb dari definisi sel di tools/nb_part_*.py (tanpa menjalankannya).

Jalankan:  python tools/build_notebooks.py               (semua notebook)
           python tools/build_notebooks.py 02 05        (hanya notebook berawalan 02 dan 05)
           python tools/build_notebooks.py --backbone resnet34
               salinan sensitivity analysis (technical.md §18.1) di notebooks/sensitivity_resnet34/: notebook yang
               memakai BACKBONE (04–11, 13), dengan BACKBONE = "resnet34"; notebook utama tidak tersentuh
Notebook hasilnya tidak berisi output dan MENIMPA notebook lama beserta outputnya.
"""
import copy
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
import nb_part_a  # noqa: E402
import nb_part_b  # noqa: E402
import nb_part_c  # noqa: E402
import nb_part_d  # noqa: E402
import nb_part_eda  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "notebooks"


PARAM_LINE = 'BACKBONE = MAIN_BACKBONE            # ganti ke "resnet34" untuk sensitivity analysis (technical.md §18.1)'
SENSITIVITY_NOTEBOOKS = ("04", "05", "06", "07", "08", "09", "10", "11", "13")


def sensitivity_cells(cells, backbone):
    """Salinan sel dengan BACKBONE diganti; None bila notebook tidak memakai BACKBONE."""
    out, hit = [], False
    for c in cells:
        c = copy.deepcopy(c)
        if c.cell_type == "code" and PARAM_LINE in c.source:
            c.source = c.source.replace(PARAM_LINE, f'BACKBONE = "{backbone}"            # sensitivity analysis (technical.md §18.1)')
            hit = True
        out.append(c)
    if not hit:
        return None
    note = nbf.v4.new_markdown_cell(f"> **Salinan sensitivity analysis: backbone `{backbone}`** (technical.md §18.1). "
                                    "Dibuat oleh `tools/build_notebooks.py --backbone`; hasil tersimpan di folder "
                                    f"`outputs/*/{backbone}/`, terpisah dari backbone utama.")
    return [out[0], note, *out[1:]]


def main():
    OUT.mkdir(exist_ok=True)
    args = sys.argv[1:]
    backbone = None
    if "--backbone" in args:
        i = args.index("--backbone")
        backbone = args[i + 1]
        args = args[:i] + args[i + 2:]
    only = args or (list(SENSITIVITY_NOTEBOOKS) if backbone else [])
    out_dir = OUT / f"sensitivity_{backbone}" if backbone else OUT
    out_dir.mkdir(exist_ok=True)
    for part in (nb_part_a, nb_part_eda, nb_part_b, nb_part_c, nb_part_d):
        for name, cells in part.NOTEBOOKS.items():
            if only and not any(name.startswith(p) for p in only):
                continue
            if backbone:
                cells = sensitivity_cells(cells, backbone)
                if cells is None:
                    continue
            nb = nbf.v4.new_notebook()
            nb.cells = cells
            nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}}
            nbf.validate(nb)
            nbf.write(nb, out_dir / name)
            print(out_dir / name)


if __name__ == "__main__":
    main()
