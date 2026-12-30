"""Recompute every table, figure and in-text number of the paper from data/ and write them to results/.

    python reproduce.py            everything, in a few parallel processes
    python reproduce.py closed     only the results whose name contains "closed"
    python reproduce.py --check    also compare with the results in the repository
"""
import argparse
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for library in 'OMP', 'OPENBLAS', 'MKL':     # each process computes on one core
    os.environ.setdefault(f'{library}_NUM_THREADS', '1')

from undecided.figures import FIGURES
from undecided.tables import TABLES
from undecided.text import text_numbers

RESULTS = Path(__file__).parent / 'results'
EVERYTHING = {**TABLES, **FIGURES, 'text_numbers': text_numbers}


def compute(name):
    d = EVERYTHING[name]()
    index = d.index.name is not None
    return name, d.to_csv(index=index, float_format='%.6g'), d.to_string(index=index)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', help='parts of the names to compute')
    parser.add_argument('--check', action='store_true', help='compare with results/ and leave it unchanged')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    names = [n for n in EVERYTHING if not args.names or any(part in n for part in args.names)]
    changed = []
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.jobs, multiprocessing.get_context('spawn')) as pool:
        for name, text, printed in pool.map(compute, names):
            path = RESULTS / f'{name}.csv'
            if args.check:
                same = path.read_text() == text
                print('same     ' if same else 'DIFFERENT', name)
                changed += [] if same else [name]
            else:
                path.write_text(text)
                print(f'\n{name}\n{printed}' if name not in FIGURES else f'\n{name}: {path}')
    sys.exit(bool(changed))
