import re
import subprocess
import sys

from src.config import ROOT

FORBIDDEN = re.compile(r"datasets|FeatureBank|load_feature_cache|feat_file|feat_dir|cache_feat")


def test_no_cache_in_cost():
    """src/cost/ dan end_to_end.py tidak memakai pembaca feature cache, langsung maupun tidak."""
    files = list((ROOT / "src" / "cost").glob("*.py")) + [ROOT / "src" / "inference" / "end_to_end.py"]
    for f in files:
        assert not FORBIDDEN.search(f.read_text(encoding="utf-8")), f"{f} menyentuh feature cache"

    code = ("import sys; import src.cost.latency, src.cost.flops, src.inference.end_to_end; "
            "print('src.data.datasets' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"
