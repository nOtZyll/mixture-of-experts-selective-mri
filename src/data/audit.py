"""§2.4 Audit data.

Output:
  data/manifest.csv                 pid, grade, y, idh, path_T1, path_T1c, path_T2, path_FLAIR, complete
  outputs/audit/audit.json          hasil ketujuh pemeriksaan
  outputs/audit/audit_report.md     ringkasan untuk dibaca
  outputs/audit/mask_dice.csv       Dice brain mask antarmodalitas per pasien (butir 7)
  outputs/audit/geometry.csv        orientasi, spacing, intensitas (butir 6)

Jalankan:  python -m src.data.audit [--workers 8] [--mask-limit N]
"""
import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import nibabel as nib
import numpy as np
import pandas as pd

from src import paths
from src.common import now, save_json
from src.config import CFG, MODALITIES

PID_RE = re.compile(r"^UCSF-PDGM-(\d+)(_FU\d+d)?$")


def canonical_pid(raw: str):
    """'UCSF-PDGM-004' dan 'UCSF-PDGM-0004' -> 'UCSF-PDGM-0004'. Kembalian (pid, is_followup)."""
    m = PID_RE.match(str(raw).strip())
    if m is None:
        return None, False
    base = f"UCSF-PDGM-{int(m.group(1)):04d}"
    return (base + m.group(2) if m.group(2) else base), m.group(2) is not None


def idh_status(raw: str) -> str:
    s = str(raw).strip().lower()
    if s == "wildtype":
        return "wildtype"
    if s in ("", "nan", "unknown"):
        return "unknown"
    return "mutant"          # 'mutated (NOS)', 'IDH1 p.R132H', dst.


def modality_path(study_dir, sid: str, mod: str, suffix: str):
    return study_dir / f"{sid}_{mod}{suffix}.nii.gz"


def list_studies(data_dir):
    """Folder '{sid}_nifti' -> {sid: path}."""
    return {d.name[: -len("_nifti")]: d for d in sorted(data_dir.iterdir())
            if d.is_dir() and d.name.endswith("_nifti")}


def nonzero_mask(path) -> np.ndarray:
    img = nib.as_closest_canonical(nib.load(path))
    return np.asanyarray(img.dataobj) != 0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    denom = a.sum() + b.sum()
    return 1.0 if denom == 0 else float(2 * np.logical_and(a, b).sum() / denom)


def mask_dice_row(args):
    pid, mod_paths = args
    try:
        masks = [nonzero_mask(p) for p in mod_paths]
    except Exception as e:  # noqa: BLE001
        return {"pid": pid, "error": repr(e)}
    row = {"pid": pid, "error": ""}
    for (i, a), (j, b) in combinations(enumerate(masks), 2):
        row[f"dice_{MODALITIES[i]}_{MODALITIES[j]}"] = dice(a, b)
    row["dice_min"] = min(v for k, v in row.items() if k.startswith("dice_"))
    row["mask_voxels"] = int(np.logical_and.reduce(masks).sum())
    return row


def geometry_row(args):
    pid, mod_paths = args
    rows = []
    for mod, p in zip(MODALITIES, mod_paths):
        img = nib.load(p)
        vol = np.asanyarray(img.dataobj).astype(np.float32)
        nz = vol[vol != 0]
        rows.append({
            "pid": pid, "modality": mod,
            "axcodes": "".join(nib.aff2axcodes(img.affine)),
            "shape": "x".join(map(str, img.shape)),
            "spacing": "x".join(f"{z:.3f}" for z in img.header.get_zooms()[:3]),
            "dtype": str(img.get_data_dtype()),
            "min": float(vol.min()), "max": float(vol.max()),
            "p1_brain": float(np.percentile(nz, 1)) if nz.size else np.nan,
            "p99_brain": float(np.percentile(nz, 99)) if nz.size else np.nan,
            "frac_negative": float((vol < 0).mean()),
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mask-limit", type=int, default=None, help="batasi jumlah pasien untuk butir 7 (default: semua)")
    args = ap.parse_args(argv)

    acfg = CFG["audit"]
    suffix = CFG["file_suffix"]
    out_dir = paths.audit_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {}

    # ---- metadata -------------------------------------------------------------------------
    meta = pd.read_csv(paths.metadata_csv())
    parsed = [canonical_pid(s) for s in meta["ID"]]
    meta["pid"] = [p for p, _ in parsed]
    meta["is_fu"] = [fu for _, fu in parsed]
    bad_ids = meta.loc[meta["pid"].isna(), "ID"].tolist()
    meta_main = meta[(~meta["is_fu"]) & meta["pid"].notna()].copy()

    studies = list_studies(paths.data_dir())
    study_pid = {}
    for sid in studies:
        pid, is_fu = canonical_pid(sid)
        study_pid[sid] = (pid, is_fu)
    main_studies = {study_pid[s][0]: s for s in studies if study_pid[s][0] and not study_pid[s][1]}

    # ---- butir 1: muat 5 pasien pertama ---------------------------------------------------
    load_errors = []
    for pid in sorted(main_studies)[: acfg["n_load_check"]]:
        sid = main_studies[pid]
        for mod in MODALITIES:
            p = modality_path(studies[sid], sid, mod, suffix)
            try:
                nib.load(p).get_fdata(dtype=np.float32)
            except Exception as e:  # noqa: BLE001
                load_errors.append(f"{p.name}: {e!r}")
    checks["1_load"] = {"passed": not load_errors, "errors": load_errors,
                        "patients": sorted(main_studies)[: acfg["n_load_check"]]}

    # ---- butir 2: saring _FU, hitung N, derajat, IDH -------------------------------------
    meta_main["grade"] = meta_main["WHO CNS Grade"].astype(int)
    meta_main["y"] = (meta_main["grade"] == 4).astype(int)
    meta_main["idh"] = meta_main["IDH"].map(idh_status)
    n_fu_meta = int(meta["is_fu"].sum())
    n_fu_img = sum(1 for s in studies if study_pid[s][1])
    counts = {
        "n_metadata_rows": len(meta), "n_followup_metadata": n_fu_meta,
        "n_study_folders": len(studies), "n_followup_folders": n_fu_img,
        "n_patients": len(meta_main),
        "grade": {int(k): int(v) for k, v in meta_main["grade"].value_counts().sort_index().items()},
        "class": {int(k): int(v) for k, v in meta_main["y"].value_counts().sort_index().items()},
        "idh": {k: int(v) for k, v in meta_main["idh"].value_counts().items()},
        "idh_raw": {str(k): int(v) for k, v in meta_main["IDH"].value_counts().items()},
    }
    exp = acfg["expected"]
    diffs = []
    if counts["n_patients"] != exp["n"]:
        diffs.append(f"N = {counts['n_patients']} (pembanding {exp['n']})")
    for g, n in exp["grade"].items():
        if counts["grade"].get(int(g), 0) != n:
            diffs.append(f"derajat {g} = {counts['grade'].get(int(g), 0)} (pembanding {n})")
    if counts["idh"].get("mutant", 0) != exp["idh_mutant"]:
        diffs.append(f"IDH mutan = {counts['idh'].get('mutant', 0)} (pembanding {exp['idh_mutant']})")
    checks["2_counts"] = {"passed": True, "counts": counts, "differences_vs_reference": diffs,
                          "note": "lulus = angka tercatat; selisih terhadap §2.2 harus dijelaskan"}

    # ---- butir 3: kelengkapan empat modalitas ---------------------------------------------
    rows = []
    for _, r in meta_main.sort_values("pid").iterrows():
        pid = r["pid"]
        sid = main_studies.get(pid)
        row = {"pid": pid, "grade": int(r["grade"]), "y": int(r["y"]), "idh": r["idh"]}
        ok = sid is not None
        for mod in MODALITIES:
            p = modality_path(studies[sid], sid, mod, suffix) if sid else None
            exists = p is not None and p.exists()
            row[f"path_{mod}"] = paths.rel(p) if exists else ""
            ok = ok and exists
        row["complete"] = int(ok)
        rows.append(row)
    manifest = pd.DataFrame(rows)
    incomplete = manifest.loc[manifest["complete"] == 0, "pid"].tolist()
    checks["3_completeness"] = {"passed": True, "n_complete": int(manifest["complete"].sum()),
                                "incomplete": incomplete,
                                "note": "pasien tidak lengkap dicatat di manifest (complete=0), tidak dihapus"}

    # ---- butir 4: pola nama berkas ---------------------------------------------------------
    suffix_counts = Counter()
    for sid, d in studies.items():
        for f in d.iterdir():
            name = f.name[len(sid):] if f.name.startswith(sid) else "<prefix tidak cocok>" + f.name
            suffix_counts[name] += 1
    used = [f"_{m}{suffix}.nii.gz" for m in MODALITIES]
    missing_used = {u: sum(1 for sid in main_studies.values() if not (studies[sid] / f"{sid}{u}").exists())
                    for u in used}                     # hanya studi utama (tanpa _FU)
    checks["4_filenames"] = {
        "passed": all(v == 0 for v in missing_used.values()) and "<prefix" not in "".join(suffix_counts),
        "used_suffixes": used, "missing_per_suffix": missing_used,
        "all_suffix_counts": dict(sorted(suffix_counts.items())),
    }

    # ---- butir 5: setiap ID citra cocok dengan tepat satu baris metadata ------------------
    meta_count = Counter(meta_main["pid"])
    no_meta = [p for p in main_studies if meta_count.get(p, 0) == 0]
    dup_meta = [p for p in main_studies if meta_count.get(p, 0) > 1]
    no_image = sorted(set(meta_main["pid"]) - set(main_studies))
    checks["5_id_match"] = {"passed": not no_meta and not dup_meta and not bad_ids,
                            "image_without_metadata": no_meta, "duplicate_metadata": dup_meta,
                            "metadata_without_image": no_image, "unparsable_metadata_ids": bad_ids}

    complete = manifest[manifest["complete"] == 1]
    jobs = [(r["pid"], [paths.ROOT / r[f"path_{m}"] for m in MODALITIES]) for _, r in complete.iterrows()]

    # ---- butir 6: orientasi, spacing, intensitas (>= 10 pasien, tersebar merata) ----------
    n_geo = max(acfg["n_geometry"], 10)
    pick = np.linspace(0, len(jobs) - 1, num=min(n_geo, len(jobs))).round().astype(int)
    with ProcessPoolExecutor(args.workers) as ex:
        geo = [row for rows_ in ex.map(geometry_row, [jobs[i] for i in pick]) for row in rows_]
    geo = pd.DataFrame(geo)
    geo.to_csv(out_dir / "geometry.csv", index=False)
    anomalies = []
    for col in ("axcodes", "shape", "spacing"):
        mode = geo[col].mode().iloc[0]
        odd = geo.loc[geo[col] != mode, ["pid", "modality", col]]
        if len(odd):
            anomalies.append(f"{col} berbeda dari mayoritas ({mode}): {odd.to_dict('records')}")
    if (geo["frac_negative"] > 0).any():
        anomalies.append("ada voxel bernilai negatif: "
                         + str(geo.loc[geo["frac_negative"] > 0, ["pid", "modality"]].to_dict("records")))
    checks["6_geometry"] = {"passed": True, "n_patients": int(len(pick)), "anomalies": anomalies,
                            "axcodes": geo["axcodes"].value_counts().to_dict(),
                            "spacing": geo["spacing"].value_counts().to_dict(),
                            "shape": geo["shape"].value_counts().to_dict(),
                            "note": "lulus = tercatat; anomali dilaporkan"}

    # ---- butir 7: brain mask identik di keempat modalitas ---------------------------------
    mask_jobs = jobs if args.mask_limit is None else jobs[: args.mask_limit]
    with ProcessPoolExecutor(args.workers) as ex:
        dice_rows = list(ex.map(mask_dice_row, mask_jobs, chunksize=4))
    dice_df = pd.DataFrame(dice_rows)
    dice_df.to_csv(out_dir / "mask_dice.csv", index=False)
    if "dice_min" not in dice_df:
        dice_df["dice_min"] = np.nan
    errors = dice_df.loc[dice_df["error"] != "", "pid"].tolist()
    known = acfg.get("mask_known_anomalies") or {}
    below = dice_df.loc[dice_df["dice_min"] < acfg["mask_dice_min"], ["pid", "dice_min"]]
    unexplained = below[~below["pid"].isin(known)]
    documented = [{**r, "reason": known[r["pid"]]} for r in below[below["pid"].isin(known)].to_dict("records")]
    checks["7_mask_identical"] = {
        "passed": not errors and unexplained.empty and len(mask_jobs) == len(jobs),
        "n_checked": len(mask_jobs), "n_complete": len(jobs),
        "dice_min_overall": float(dice_df["dice_min"].min()),
        "dice_min_excluding_documented": float(dice_df.loc[~dice_df["pid"].isin(known), "dice_min"].min()),
        "below_threshold_unexplained": unexplained.to_dict("records"),
        "documented_anomalies": documented, "read_errors": errors,
        "note": "lulus = seluruh Dice >= ambang, kecuali anomali yang sudah diperiksa dan dicatat (configs/base.yaml)",
    }

    # ---- simpan ----------------------------------------------------------------------------
    paths.manifest_csv().parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(paths.manifest_csv(), index=False)
    all_passed = all(c["passed"] for c in checks.values())
    save_json({"created": now(), "file_suffix": suffix, "all_passed": all_passed, "checks": checks},
              out_dir / "audit.json")
    write_report(checks, counts, all_passed, out_dir / "audit_report.md")

    for k, c in checks.items():
        print(f"{k:<20} {'LULUS' if c['passed'] else 'GAGAL'}")
    for a in checks["7_mask_identical"]["documented_anomalies"]:
        print(f"  anomali tercatat: {a['pid']} Dice {a['dice_min']:.3f}")
    print(f"N = {counts['n_patients']}, lengkap = {int(manifest['complete'].sum())}")
    for d in diffs:
        print("  selisih:", d)
    print(f"manifest: {paths.manifest_csv()}")
    return 0 if all_passed else 1


def write_report(checks, counts, all_passed, path):
    lines = ["# Laporan audit data (§2.4)", "",
             f"Dibuat {now()}. Status keseluruhan: **{'LULUS' if all_passed else 'GAGAL'}**.", "",
             "| # | Pemeriksaan | Status |", "|---|---|---|"]
    for k, c in checks.items():
        lines.append(f"| {k.split('_')[0]} | {k.split('_', 1)[1]} | {'lulus' if c['passed'] else 'GAGAL'} |")
    lines += ["", "## Jumlah", "", "```json", json.dumps(counts, indent=2, ensure_ascii=False), "```", ""]
    if checks["2_counts"]["differences_vs_reference"]:
        lines += ["Selisih terhadap §2.2 (perlu dijelaskan):", ""]
        lines += [f"- {d}" for d in checks["2_counts"]["differences_vs_reference"]] + [""]
    if checks["3_completeness"]["incomplete"]:
        lines += ["## Pasien tidak lengkap", ""] + [f"- {p}" for p in checks["3_completeness"]["incomplete"]] + [""]
    if checks["5_id_match"]["metadata_without_image"]:
        lines += ["## Metadata tanpa citra", ""] + [f"- {p}" for p in checks["5_id_match"]["metadata_without_image"]] + [""]
    lines += ["## Geometri (butir 6)", ""]
    lines += [f"- {a}" for a in checks["6_geometry"]["anomalies"]] or ["- tidak ada anomali"]
    c7 = checks["7_mask_identical"]
    lines += ["", "## Brain mask (butir 7)", "",
              f"Diperiksa {c7['n_checked']} dari {c7['n_complete']} pasien lengkap; Dice minimum "
              f"{c7['dice_min_overall']:.4f} (tanpa anomali tercatat: {c7['dice_min_excluding_documented']:.4f}).", ""]
    if c7["documented_anomalies"]:
        lines += ["Anomali tercatat (tetap masuk analisis; common mask berupa irisan keempat modalitas):", ""]
        lines += [f"- {a['pid']} (Dice {a['dice_min']:.3f}): {a['reason']}" for a in c7["documented_anomalies"]] + [""]
    if c7["below_threshold_unexplained"]:
        lines += ["Dice < ambang TANPA penjelasan (butir 7 gagal):", ""]
        lines += [f"- {a['pid']} (Dice {a['dice_min']:.3f})" for a in c7["below_threshold_unexplained"]] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
