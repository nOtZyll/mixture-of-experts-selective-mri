"""Arsipkan hasil satu putaran eksperimen supaya putaran berikutnya mulai bersih.

DIPINDAHKAN (bukan dihapus) ke outputs/archive/{tag}/ dengan struktur folder yang sama:
  tuning/, selection/, operating_points/, predictions/, figures/, results/, checkpoints/ (seluruhnya, termasuk
  Tahap 2 dan logit cross-fit, karena split nested CV mengganti semua run), splits/folds.json
DISALIN: notebooks/*.ipynb beserta keluarannya -> outputs/archive/{tag}/notebooks/ (sebelum dibangun ulang);
  notebook yang sudah tidak dibangun (05b, LoRA) lalu dihapus dari notebooks/ karena salinannya ada di arsip
TETAP di tempat: audit, preprocess, eda, cache (citra, feature, input router), KECUALI dengan --with-cache:
  cache/ dan outputs/preprocess/, outputs/eda/ ikut DIPINDAHKAN (perlu bila preprocessing berubah, mis. jumlah anchor)

Riwayat: 14 Oktober 2026 (router v1, termasuk evaluasi test pertama), 3 November 2026 (router v2),
5 November 2026 (router v3 + cross-fit, rancangan holdout; evaluasi test kedua),
19 November 2026 (24 anchor, nested CV + final model; --with-cache karena diganti 28 anchor).

Jalankan:  python tools/archive_round.py --tag 2026-11-19_anchor24 --with-cache --dry-run
           python tools/archive_round.py --tag 2026-11-03_router_v3_holdout
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


CACHE_TARGETS = ("cache/img", "cache/feat", "cache/router_input.npz", "outputs/preprocess", "outputs/eda")


def targets(with_cache: bool = False) -> list[Path]:
    t = [OUT / d for d in ("tuning", "selection", "operating_points", "predictions", "figures", "results",
                           "checkpoints")]
    t.append(ROOT / "splits" / "folds.json")
    if with_cache:
        t += [ROOT / c for c in CACHE_TARGETS]
    return [p for p in t if p.exists()]


RETIRED_NOTEBOOKS = ("05b_stage2_lora.ipynb",)        # sudah tidak dibangun; disimpan hanya di arsip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--with-cache", action="store_true")
    args = ap.parse_args(argv)

    dest_root = OUT / "archive" / args.tag
    pre = "[dry-run] " if args.dry_run else ""
    nb_dest = dest_root / "notebooks"
    nbs = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if nbs and not nb_dest.exists():
        print(f"{pre}salin {len(nbs)} notebook  ->  archive/{args.tag}/notebooks/")
        if not args.dry_run:
            nb_dest.mkdir(parents=True)
            for nb in nbs:
                shutil.copy2(nb, nb_dest / nb.name)
    for name in RETIRED_NOTEBOOKS:
        src = ROOT / "notebooks" / name
        if src.exists() and (args.dry_run or (nb_dest / name).exists()):
            print(f"{pre}hapus notebooks/{name} (salinannya ada di archive/{args.tag}/notebooks/)")
            if not args.dry_run:
                src.unlink()

    items = targets(args.with_cache)
    if not items:
        print("tidak ada yang perlu diarsipkan")
        return 0
    for src in items:
        rel = src.relative_to(OUT) if src.is_relative_to(OUT) else src.relative_to(ROOT)
        dest = dest_root / rel
        if dest.exists():
            raise SystemExit(f"{dest} sudah ada; pakai tag lain.")
        print(f"{pre}{src.relative_to(ROOT)}  ->  archive/{args.tag}/{rel.as_posix()}")
        if not args.dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                src.rename(dest)            # satu drive; gagal = tidak ada yang berpindah sebagian
            except PermissionError as e:
                raise SystemExit(f"Berkas sedang dipakai: {e}\nMatikan kernel notebook (Restart / Shut Down), "
                                 "lalu jalankan lagi perintah yang sama; yang sudah pindah tidak terulang.")
    print("selesai" if not args.dry_run else "dry-run: tidak ada yang dipindah")
    return 0


if __name__ == "__main__":
    sys.exit(main())
