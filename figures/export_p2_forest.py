"""Export p2_forest.csv from reconciled P2 leaves; header-only until reconcile."""
import pathlib, csv, json, glob
ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).resolve().parent / "data/p2_forest.csv"
FIELDS = ["model", "contrast", "channel", "theta", "lb", "ub", "verdict", "ypos"]
# ypos: N5-Q CRQ1=0, N5-Q CRQ2=1, N6-Q P1=2, N6-W=3, N8-W=4, N9-W=5, H6=6.
def main():
    files = sorted(glob.glob(str(ROOT / "analysis/v19pre/reconcile*/keys_*.json")))
    rows = []
    # Reconciled P2 outputs absent pre-reconcile; keep header-only placeholder.
    # Mapping fix (Astra 2.1): N5-Q=CR-Q/DA leaves, N6-Q=P1/PD-Q-1 (applied when filled).
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    print(f"p2_forest {len(rows)} reconciled_files={len(files)} (slot until reconcile)")
if __name__ == "__main__":
    main()
