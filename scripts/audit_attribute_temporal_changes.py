import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED

df = pd.read_parquet(
    DATA_PROCESSED / "train_demand_features.parquet"
)

df["Date"] = pd.to_datetime(df["Date"])

attributes = [
    "Product_Family",
    "Customer_Name",
    "Sales_Channel",
]

print("\n========== PRODUCT FAMILY INCONSISTENCIES ==========")

family_counts = (
    df.groupby("SKU_ID")["Product_Family"]
    .nunique(dropna=False)
)

inconsistent_skus = family_counts[
    family_counts > 1
].index

for sku in inconsistent_skus:
    rows = df.loc[
        df["SKU_ID"] == sku,
        ["Date", "Region", "Product_Family"]
    ].drop_duplicates()

    print("\nSKU:", sku)
    print(rows.sort_values(["Date", "Region"]).to_string(index=False))

print("\n========== ATTRIBUTE VARIATION BY SKU-REGION ==========")

for column in attributes:
    variation = (
        df.groupby(["SKU_ID", "Region"])[column]
        .nunique(dropna=False)
    )

    print(f"\n{column}")
    print("SKU-region pairs:", len(variation))
    print("Pairs with multiple values:", int((variation > 1).sum()))
    print("Maximum distinct values per pair:", int(variation.max()))

print("\n========== TEMPORAL ATTRIBUTE CHANGES ==========")

for column in attributes:
    changes = []

    for (sku, region), group in df.groupby(
        ["SKU_ID", "Region"], sort=False
    ):
        group = group.sort_values("Date")

        values = group[column].fillna("__MISSING__")

        changed = values.ne(values.shift()) & values.shift().notna()

        for index in group.index[changed]:
            changes.append({
                "SKU_ID": sku,
                "Region": region,
                "Date": group.loc[index, "Date"],
                "Attribute": column,
                "New_Value": group.loc[index, column],
            })

    print(f"\n{column}: {len(changes)} observed changes")

    if changes:
        print(
            pd.DataFrame(changes)
            .head(30)
            .to_string(index=False)
        )

