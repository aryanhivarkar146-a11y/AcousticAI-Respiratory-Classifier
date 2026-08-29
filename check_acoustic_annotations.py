import pandas as pd

df = pd.read_csv(
    r".\coughvid_20211012\metadata_compiled.csv"
)

for category in [
    "wheezing",
    "stridor",
    "choking",
    "congestion",
]:

    columns = [
        column
        for column in df.columns
        if column.startswith(category + "_")
    ]

    values = df[columns].stack()

    print()
    print("=" * 50)
    print(category.upper())
    print("=" * 50)

    print(values.value_counts(dropna=False))