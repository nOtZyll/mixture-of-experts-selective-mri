"""Jalankan notebook berurutan tanpa membuka Jupyter; keluaran disimpan ke notebook itu sendiri.

Notebook yang sedang berjalan disimpan ulang setiap SAVE_EVERY detik, jadi keluarannya (termasuk cetakan
sel yang masih berjalan) bisa diikuti dengan membuka notebook di VS Code; VS Code memuat ulang berkas yang
berubah selama notebook itu tidak diedit di sana. Jangan menjalankan atau menyimpan notebook itu dari VS Code
selama runner berjalan.

Berhenti pada notebook pertama yang gagal (notebook itu tetap disimpan beserta keluaran sampai sel yang gagal).
Jalankan:  python tools/run_notebooks.py 03 05 06 07 08 09 10 11 12
           python tools/run_notebooks.py sensitivity_resnet34/04 sensitivity_resnet34/05   (subfolder notebooks/)
"""
import asyncio
import copy
import sys
import threading
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())   # zmq butuh selector loop

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
SAVE_EVERY = 20


def save(nb, path) -> None:
    """Tulis atomik (berkas sementara lalu ganti) supaya VS Code tidak pernah membaca berkas setengah jadi."""
    tmp = path.with_suffix(".ipynb.tmp")
    nbformat.write(nb, tmp)
    tmp.replace(path)


def autosave(nb, path, stop: threading.Event) -> None:
    while not stop.wait(SAVE_EVERY):
        try:
            save(copy.deepcopy(nb), path)          # nbclient menambah keluaran bersamaan; salinan bisa gagal sesekali
        except Exception:  # noqa: BLE001
            pass


def main(prefixes):
    for p in prefixes:
        path = next(iter(sorted(NB_DIR.glob(f"{p}*.ipynb"))), None)
        if path is None:
            raise SystemExit(f"notebook berawalan {p} tidak ada")
        nb = nbformat.read(path, as_version=4)
        for cell in nb.cells:                      # buang keluaran lama supaya yang tampil hanya run ini
            if cell.cell_type == "code":
                cell.outputs, cell.execution_count = [], None
        save(nb, path)
        t0 = time.perf_counter()
        print(f"[{time.strftime('%H:%M:%S')}] mulai {path.name}", flush=True)
        client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}})
        stop = threading.Event()
        saver = threading.Thread(target=autosave, args=(nb, path, stop), daemon=True)
        saver.start()
        try:
            client.execute()
        except CellExecutionError as e:
            stop.set(); saver.join()
            save(nb, path)
            print(f"[{time.strftime('%H:%M:%S')}] GAGAL {path.name}\n{str(e)[-3000:]}", flush=True)
            return 1
        stop.set(); saver.join()
        save(nb, path)
        print(f"[{time.strftime('%H:%M:%S')}] selesai {path.name} ({(time.perf_counter() - t0) / 60:.1f} menit)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
