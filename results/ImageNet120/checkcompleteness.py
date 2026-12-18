import pandas as pd

files = ["data/rawfilesize.csv", "data/ImageNet16-120_results.csv", "data/ops_results_quant.csv"]
for f in files:
    df = pd.read_csv("data/rawfilesize.csv", sep=";")
    keys = ["idx", "seed", "quant_type"]

    expected = pd.MultiIndex.from_product(
        [range(1, 15625), [777, 888, 999], ["int8", "mixed"]], names=keys)
    missing = expected.difference(pd.MultiIndex.from_frame(df[keys])).to_frame(index=False)

    missing.to_csv(f"missing_rows_{f}.csv", sep=";", index=False)
    print(f"{len(missing)} missing rows written to missing_rows.csv")