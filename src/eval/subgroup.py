"""§17 Subgroup IDH mutan dan IDH wildtype: seluruh metrik §13 dihitung terpisah.

Perbandingan langsung antarsubgroup tidak dilakukan (komposisi kelas berbeda). Dihitung pada pasien uji kelima
outer fold (gabungan, seluruh pasien).
Output: outputs/results/{backbone}/test/subgroup_full.csv, subgroup_mean15.csv, subgroup_counts.csv
Jalankan:  python -m src.eval.subgroup --backbone dinov2_vitb14
"""
import argparse
import sys

from src import paths
from src.common import FULL_PATTERN, pattern_str
from src.config import BACKBONES
from src.data.datasets import load_manifest
from src.eval.metrics import group_metrics, mean_over_patterns
from src.eval.patterns import SET, load_main

FULL = pattern_str(FULL_PATTERN)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    args = ap.parse_args(argv)

    idh = load_manifest().set_index("pid")["idh"]
    df = load_main(args.backbone)
    df["idh"] = df["pid"].map(idh)
    df = df[df["idh"].isin(["mutant", "wildtype"])]

    full = group_metrics(df[df["pattern"] == FULL], ["idh", "label", "method", "rule"])
    mean15 = mean_over_patterns(df, ["idh", "label", "method", "rule"])
    counts = df.drop_duplicates("pid").groupby(["idh", "y"]).size().unstack(fill_value=0)

    res = paths.results_dir(args.backbone, SET)
    res.mkdir(parents=True, exist_ok=True)
    full.to_csv(res / "subgroup_full.csv", index=False)
    mean15.to_csv(res / "subgroup_mean15.csv", index=False)
    counts.to_csv(res / "subgroup_counts.csv")
    print("jumlah pasien per subgroup dan kelas:\n", counts.to_string())
    print(full[["idh", "label", "auc", "auc_low", "auc_high", "balanced_accuracy"]].round(4).to_string(index=False))
    print(f"tersimpan di {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
