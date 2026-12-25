"""Install teaser_survival.csv from cluster output (computed by compute_survival.py)."""
import pathlib, shutil, sys
FIGS = pathlib.Path(__file__).resolve().parent
SRC = pathlib.Path("/tmp/w434a_teaser.csv")
OUT = FIGS / "data/teaser_survival.csv"
def main():
    if not SRC.exists():
        print("Missing local CSV summary; provide the exported figure data locally.")
        sys.exit(1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC, OUT)
    print(f"teaser_survival installed {OUT.stat().st_size}B from cluster surv_teaser (W415 rows via compute_survival.py teaser)")
if __name__ == "__main__":
    main()
