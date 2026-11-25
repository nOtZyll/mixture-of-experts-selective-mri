"""Potongan sel bersama untuk generator notebook."""
from textwrap import dedent

import nbformat as nbf


def M(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def C(code: str):
    return nbf.v4.new_code_cell(dedent(code).strip())


SETUP = C(r'''
    %load_ext autoreload
    %autoreload 2

    import os, sys
    from pathlib import Path
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "configs" / "base.yaml").exists())
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch
    from IPython.display import display

    from src import paths, viz
    from src.common import get_device, load_json
    from src.config import CFG, MODALITIES
    from src.nb import ci_table, md, save_show, setup, show_png, show_source

    setup()
    print("root proyek:", ROOT)
''')

SETUP_MD = M(r'''
    ### Persiapan
    Sel di bawah memindahkan working directory ke root proyek, memuat modul `src/`, dan mengatur gaya gambar.
    `autoreload` membuat perubahan di `src/` langsung terpakai tanpa restart kernel.
''')


def params(extra: str = ""):
    """Satu backbone frozen; default = backbone utama. Ganti ke "resnet34" untuk sensitivity analysis."""
    return C(r'''
        from src.config import ALL_RUNS, CV_RUNS, FINAL_RUN, MAIN_BACKBONE, OUTER_FOLDS
        BACKBONE = MAIN_BACKBONE            # ganti ke "resnet34" untuk sensitivity analysis (technical.md §18.1)
        device = get_device()
        print("backbone:", BACKBONE, "| outer fold:", list(OUTER_FOLDS), "| perangkat:", device)
    ''' + extra)


params_main = params
