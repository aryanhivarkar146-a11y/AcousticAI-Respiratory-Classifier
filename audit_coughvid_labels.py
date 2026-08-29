import pandas as pd

p = r".\coughvid_20211012\metadata_compiled.csv"

df = pd.read_csv(p)

cols = [
    c for c in df.columns
    if any(
        k in c.lower()
        for k in [
            "cough",
            "type",
            "wheeze",
            "dysp",
            "congest",
            "symptom",
            "diagn",
            "label",
        ]
    )
]

print("=" * 70)
print("COUGHVID LABEL AUDIT")
print("=" * 70)

print()
print("Candidate label columns:")
print(cols)

for c in cols:
    print()
    print("-" * 70)
    print(c)
    print("-" * 70)

    print(
        df[c]
        .value_counts(dropna=False)
        .head(20)
        .to_string()
    )

