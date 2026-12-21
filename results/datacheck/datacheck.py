import pandas as pd
import argparse
import os
from pathlib import Path

from google.protobuf import descriptor

DATASETS = ('cifar10', 'ImageNet120')

def checkres(dataset: str):
    files = [f"{dataset}/data/rawfilesize.csv", f"{dataset}/data/acc_results.csv", f"{dataset}/data/ops_results_quant.csv"]

    missing_set = set()
    keys = ["idx", "seed", "quant_type"]

    expected_index = pd.MultiIndex.from_product(
        [range(1, 15625), [777, 888, 999], ["int8", "mixed"]], names=keys)
    for f in files:
        df = pd.read_csv(f, sep=";")
        present = pd.MultiIndex.from_frame(df[keys])
        file_missing = expected_index.difference(present).to_frame(index=False)
        missing_set.update(file_missing.itertuples(index=False, name=None))

    missing = pd.DataFrame(missing_set, columns=keys)
    missing.to_csv(f"{dataset}/datacheck/missing_idx_seed.csv", index=False, sep=';')
    print(f"{len(missing)} missing rows written to missing_idx_seed.csv")

def comparemissing(f1: str, f2: str):
    missingrows = pd.read_csv(f1, sep=";")
    noweights = pd.read_csv(f2, sep=";")
    noreasonfound = missingrows.merge(noweights, on=['idx', 'seed'], how='outer', indicator=True)
    result = noreasonfound[noreasonfound['_merge'] != 'both'].drop(columns=['_merge'])
    print(f"{len(result)} missing rows written to missing_rows_weightsthere.csv")
    file = Path(f1)
    print(f"{file.parent}/missing_rows_weightsthere.csv")
    result.to_csv(f"{file.parent}/missing_rows_weightsthere.csv", sep=";", index=False)


def main():
    p = argparse.ArgumentParser(description="Check completness of dataset")
    p.add_argument("--checkres", action='store_true')
    p.add_argument('--no-checkres', dest='checkres', action='store_false')
    p.set_defaults(checkres=False)
    p.add_argument("--checkmissing", action='store_true')
    p.add_argument('--no-checkmissing', dest='checkmissing', action='store_false')
    p.set_defaults(checkmissing=False)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)

    args = p.parse_args()
    if not args.checkres and not args.checkmissing:
        print(f"Neither checking checkres or checkmissing ---- Skip")
        exit()

    for dataset in args.datasets:
        if args.checkres:
            checkres(dataset)
        if args.checkmissing:
            f1 = f"{dataset}/datacheck/missing_idx_seed.csv"
            f2 = f"{dataset}/datacheck/noweights.csv"
            if not os.path.isfile(f1) or not os.path.isfile(f2):
                print(f"Cannot compare the two files ({f1}, {f2}) as one of them is missing.")
                exit()
            comparemissing(f1, f2)

if __name__ == "__main__":
    main()