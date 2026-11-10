import re
import subprocess
import sys

from src.config import ROOT

IMPORT_RE = re.compile(r"^\s*(from|import)\s+[\w.]*decision_rules", re.M)


def test_rules_not_in_training():
    """Tidak ada modul di src/train/ dan src/tune/ yang mengimpor decision_rules, langsung maupun tidak."""
    for folder in ("train", "tune"):
        for f in (ROOT / "src" / folder).glob("*.py"):
            assert not IMPORT_RE.search(f.read_text(encoding="utf-8")), f"{f} mengimpor decision_rules"

    code = ("import sys; import src.train.stage2_experts, src.train.stage3_routing, src.tune.tpe_search, "
            "src.train.usefulness_targets; "
            "print('src.inference.decision_rules' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"
