"""
Verify the three notebooks run against every shipped layout.

  nested   the repository's own dataset/ tree
  flat     kaggle_upload/ with .zip archives (client-side extraction)
  kaggle   kaggle_upload/ with the archives pre-extracted, as Kaggle serves it
  ro         same as kaggle-context, but the payload is mounted read-only

The last two matter because they are the only tests that match how Kaggle
actually behaves, and both have already caught a bug the first three could not
see. Kaggle mounts the dataset read-only at /kaggle/input/... and runs the
notebook from /kaggle/working. A test that runs the notebook from inside a
writable payload cannot catch a notebook that writes into its own input, and
cannot catch path resolution that only fails once the sibling candidates miss.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent
PY = sys.executable

NOTEBOOKS = ["01_telemetry_data.ipynb", "02_spacextelemetry_api.ipynb",
             "03_spacextract_pipeline.ipynb"]

RUNNER = '''
import sys, nbformat
from pathlib import Path
from nbclient import NotebookClient
ok = True
for n in NOTEBOOKS:
    nb = nbformat.read(n, as_version=4)
    try:
        NotebookClient(nb, timeout=1800, kernel_name="python3",
                       resources={"metadata": {"path": str(Path.cwd())}}).execute()
        passed = sum(1 for c in nb.cells if c.cell_type == "code"
                     for o in c.get("outputs", [])
                     if "ALL CHECKS PASSED" in o.get("text", ""))
        errs = [o for c in nb.cells if c.cell_type == "code"
                for o in c.get("outputs", []) if o.get("output_type") == "error"]
        for c in nb.cells:
            if c.cell_type != "code":
                continue
            for o in c.get("outputs", []):
                if o.get("output_type") == "error":
                    print("   ERR:", o["ename"], str(o["evalue"])[:200])
        print(f"   {Path(n).name}: summaries={passed} errors={len(errs)}")
        ok &= (passed == 1 and not errs)
    except Exception as e:
        print(f"   {Path(n).name}: EXEC ERROR {str(e)[:200]}")
        ok = False
print("   RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
'''


def stage_flat(dest: Path):
    shutil.copytree(REPO / "kaggle_upload", dest)


def stage_kaggle(dest: Path):
    """Mimic Kaggle's storage: unpack each archive into a folder named after it."""
    stage_flat(dest)
    for z in list(dest.glob("*.zip")):
        out = dest / z.stem
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
        z.unlink()


def run(label: str, root: Path, cache: Path, nb_dir: Path):
    print(f"\n### {label}\n    root={root}")
    env = dict(os.environ, LT_ROOT=str(root), LT_CACHE=str(cache),
               NOTEBOOKS=repr(NOTEBOOKS))
    code = RUNNER.replace("NOTEBOOKS", repr(NOTEBOOKS))
    script = cache / "_runner.py"
    cache.mkdir(parents=True, exist_ok=True)
    script.write_text(code)
    # notebooks live at the root in flat/kaggle layouts, under notebooks/ when nested
    if not (root / NOTEBOOKS[0]).exists():
        for n in NOTEBOOKS:
            pass
    return subprocess.call([PY, str(script)], cwd=str(nb_dir), env=env) == 0


def run_kaggle_context(tmp: Path) -> bool:
    """Faithfully mimic Kaggle: notebooks run from a working directory that is
    not the payload, which is reachable only as <input>/time-series-launch-telemetry."""
    working = tmp / "kaggle_working"
    input_dir = tmp / "kaggle_input"
    payload = input_dir / "time-series-launch-telemetry"
    working.mkdir(parents=True)
    stage_kaggle(payload)
    for n in NOTEBOOKS:
        shutil.copy2(payload / n, working / n)
    print("\n### kaggle execution context (cwd != payload)\n    payload=" + str(payload))
    env = dict(os.environ, LT_KAGGLE_INPUT=str(input_dir),
               LT_CACHE=str(tmp / "cache_kaggle_context"))
    env.pop("LT_ROOT", None)          # LT_ROOT would short-circuit the path we are testing
    cache = tmp / "cache_kaggle_context"; cache.mkdir(parents=True, exist_ok=True)
    script = cache / "_runner.py"
    script.write_text(RUNNER.replace("NOTEBOOKS", repr(NOTEBOOKS)))
    return subprocess.call([PY, str(script)], cwd=str(working), env=env) == 0


def run_read_only_payload(tmp: Path) -> bool:
    """Kaggle mounts the dataset read-only. Anything that writes into ROOT dies."""
    working = tmp / "ro_working"
    input_dir = tmp / "ro_input"
    payload = input_dir / "time-series-launch-telemetry"
    working.mkdir(parents=True)
    stage_kaggle(payload)
    for n in NOTEBOOKS:
        shutil.copy2(payload / n, working / n)
    print("\n### read-only payload (Kaggle mount)")
    # chmod the tree read-only; restore in finally so a failure cannot wedge the repo
    for f in payload.rglob("*"):
        f.chmod(0o555 if f.is_dir() else 0o444)
    payload.chmod(0o555)
    try:
        env = dict(os.environ, LT_KAGGLE_INPUT=str(input_dir),
                   LT_CACHE=str(tmp / "cache_ro"), LT_OUT=str(working))
        env.pop("LT_ROOT", None)
        cache = tmp / "cache_ro"; cache.mkdir(parents=True, exist_ok=True)
        script = cache / "_runner.py"
        script.write_text(RUNNER.replace("NOTEBOOKS", repr(NOTEBOOKS)))
        return subprocess.call([PY, str(script)], cwd=str(working), env=env) == 0
    finally:
        for f in payload.rglob("*"):
            f.chmod(0o755 if f.is_dir() else 0o644)
        payload.chmod(0o755)


def run_nested_mount(tmp: Path) -> bool:
    """Kaggle's real mount shape for kernels that declare datasources:
    <input>/datasets/<owner>/<slug>. The flat <input>/<slug> shape is not the
    only one, and assuming it cost four failed kernel runs."""
    working = tmp / "nm_working"
    input_dir = tmp / "nm_input"
    payload = input_dir / "datasets" / "trevoragankarch" / "time-series-launch-telemetry"
    working.mkdir(parents=True)
    payload.parent.mkdir(parents=True)
    stage_kaggle(payload)
    for n in NOTEBOOKS:
        shutil.copy2(payload / n, working / n)
    print("\n### nested Kaggle mount (<input>/datasets/<owner>/<slug>)")
    env = dict(os.environ, LT_KAGGLE_INPUT=str(input_dir),
               LT_CACHE=str(tmp / "cache_nm"), LT_OUT=str(working))
    env.pop("LT_ROOT", None)
    cache = tmp / "cache_nm"; cache.mkdir(parents=True, exist_ok=True)
    script = cache / "_runner.py"
    script.write_text(RUNNER.replace("NOTEBOOKS", repr(NOTEBOOKS)))
    return subprocess.call([PY, str(script)], cwd=str(working), env=env) == 0


def check_sources_in_sync() -> bool:
    """The .py files are the source of truth; fail if a committed .ipynb drifted."""
    print("\n### notebook .py sources vs committed .ipynb")
    rc = subprocess.call([PY, "make_notebooks.py", "--check"], cwd=str(REPO))
    return rc == 0


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ltverify-"))
    results = {"sources-in-sync": check_sources_in_sync()}

    # nested: run the repo's own notebooks against dataset/
    results["nested"] = run("nested (repo dataset/)", REPO / "dataset",
                            tmp / "cache_nested", REPO / "notebooks")

    d = tmp / "flat"; stage_flat(d)
    results["flat"] = run("flat (kaggle_upload with .zip)", d, tmp / "cache_flat", d)

    k = tmp / "kaggle"; stage_kaggle(k)
    results["kaggle"] = run("kaggle (archives pre-extracted)", k, tmp / "cache_kaggle", k)

    results["kaggle-context"] = run_kaggle_context(tmp)
    results["kaggle-nested-mount"] = run_nested_mount(tmp)
    results["read-only-payload"] = run_read_only_payload(tmp)

    print("\n" + "=" * 60)
    for k_, v in results.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k_}")
    print("=" * 60)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
