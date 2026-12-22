"""Execute every notebook headlessly and fail loudly if any cell errors."""
import sys, time, argparse
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ap = argparse.ArgumentParser()
ap.add_argument("--only", default=None, help="substring filter on notebook name")
ap.add_argument("--out", default="results",
                    help="where the executed notebooks land; this repo commits "
                         "results/, so the default keeps the evidence in step "
                         "with the command that produced it")
args = ap.parse_args()

Path(args.out).mkdir(exist_ok=True)
kernels = KernelSpecManager().find_kernel_specs()
print("kernels:", list(kernels))

failures = []
for nb_path in sorted(Path("notebooks").glob("*.ipynb")):
    if args.only and args.only not in nb_path.name:
        continue
    nb = nbformat.read(nb_path, as_version=4)
    t0 = time.time()
    print(f"\n=== {nb_path.name} ", flush=True)
    try:
        client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                                resources={"metadata": {"path": str(Path.cwd())}})
        client.execute()
        nbformat.write(nb, Path(args.out) / nb_path.name)
        errs = [o for c in nb.cells if c.cell_type == "code"
                for o in c.get("outputs", []) if o.get("output_type") == "error"]
        if errs:
            raise RuntimeError(f"{len(errs)} cell error(s): {errs[0]['ename']}: {errs[0]['evalue']}")
        print(f"    OK in {time.time()-t0:.0f}s")
    except Exception as exc:
        print(f"    FAILED: {type(exc).__name__}: {exc}")
        failures.append((nb_path.name, str(exc)))

print("\n" + "=" * 60)
if failures:
    for n, e in failures:
        print(f"FAIL {n}: {e[:400]}")
    sys.exit(1)
print("ALL NOTEBOOKS EXECUTED SUCCESSFULLY")
