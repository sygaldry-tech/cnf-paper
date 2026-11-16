"""Download results from the Modal vmc-results volume.

Merges /results into the local results/ directory, overwriting files with the
same name and leaving other local files alone. On confirmation, also syncs
/precomputation into precomputation/, copying only files not present locally.

Usage:
    python modal/modal_get_results.py
"""

import shutil
import subprocess
from pathlib import Path

_ROOT = Path(__file__).parent.parent

answer = input("Also download precomputation? [y/N] ").strip().lower()
download_precompute = answer == "y"

tmp = (_ROOT / "tmp_modal_download")
tmp.mkdir(exist_ok=True)

try:
    # Results: overwrite local files.
    results_dir = _ROOT / "results"
    subprocess.run(
        ["uv", "run", "modal", "volume", "get", "vmc-results", "/results", str(tmp), "--force"],
        check=True,
    )
    tmp_results = tmp / "results"
    for src in tmp_results.rglob("*"):
        if src.is_file():
            dst = results_dir / src.relative_to(tmp_results)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"Merged /results/ -> {results_dir}")

    if download_precompute:
        # Precomputation: additive, never overwrites local files.
        precompute_dir = _ROOT / "precomputation"
        subprocess.run(
            ["uv", "run", "modal", "volume", "get", "vmc-results", "/precomputation", str(tmp), "--force"],
            check=True,
        )
        tmp_precompute = tmp / "precomputation"
        n_new = 0
        for src in tmp_precompute.rglob("*"):
            if src.is_file():
                dst = precompute_dir / src.relative_to(tmp_precompute)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    n_new += 1
        print(f"Synced /precomputation/ -> {precompute_dir} ({n_new} new file(s))")
finally:
    shutil.rmtree(tmp)
    print("Removed temp directory.")
