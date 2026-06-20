import pandas as pd
import numpy as np

df = pd.read_csv("raw_data.cvs")

print("Original Shape:", df.shape)

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

duplicates = df.duplicated().sum()
df.drop_duplicates(inplace=True)

print(f"Removed {duplicates} duplicate rows")

df.dropna(how="all", inplace=True)
df.dropna(axis=1, how="all", inplace=True)

for col in df.columns:

    if df[col].dtype in ["int64", "float64"]:
        df[col] = df[col].fillna(df[col].median())

    else:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])

text_cols = df.select_dtypes(include="object").columns

for col in text_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.title()
    )
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df = df[
        (df[col] >= lower_limit) &
        (df[col] <= upper_limit)
    ]

df.to_csv("cleaned_data.csv", index=False)

print("\n===== CLEANING SUMMARY =====")
print("Final Shape:", df.shape)
print("Cleaned file saved as 'cleaned_data.csv'")