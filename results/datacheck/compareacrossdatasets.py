import pandas as pd

f1 = "cifar10/datacheck/missing_idx_seed.csv"
f2 = "ImageNet120/datacheck/missing_idx_seed.csv"
missingrows = pd.read_csv(f1, sep=";")
noweights = pd.read_csv(f2, sep=";")
noreasonfound = missingrows.merge(noweights, on=['idx', 'seed'], how='outer', indicator=True)
result = noreasonfound[noreasonfound['_merge'] != 'both'].drop(columns=['_merge'])
print(f"{len(result)} missing rows written to missing_rows_weightsthere.csv")
result.to_csv(f"./diffcifarImageNet.csv", sep=";", index=False)