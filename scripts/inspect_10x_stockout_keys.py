import pandas as pd

proposal = pd.read_csv("reports/quantity_scaling_10x_correction_proposal.csv")
stockouts = pd.read_parquet("data/processed/stockouts_normalized.parquet")

print("\n========== PROPOSAL SCHEMA ==========")
print(proposal.dtypes.to_string())
print("\nProposal sample:")
print(proposal[["Record_ID", "Date", "SKU_ID", "Region"]].head(10).to_string(index=False))

print("\n========== STOCKOUT SCHEMA ==========")
print(stockouts.dtypes.to_string())
print("\nStockout sample:")
print(stockouts[["Date", "SKU_ID", "Region", "Shipped_Units"]].head(10).to_string(index=False))

print("\n========== DATE FORMATS ==========")
print("Proposal dates:")
print(proposal["Date"].head(10).tolist())
print("Stockout dates:")
print(stockouts["Date"].head(10).tolist())

print("\n========== SKU EXAMPLES ==========")
print("Proposal:", proposal["SKU_ID"].dropna().astype(str).head(15).tolist())
print("Stockouts:", stockouts["SKU_ID"].dropna().astype(str).head(15).tolist())

print("\n========== REGION VALUES ==========")
print("Proposal regions:")
print(sorted(proposal["Region"].dropna().astype(str).unique().tolist()))
print("\nStockout regions:")
print(sorted(stockouts["Region"].dropna().astype(str).unique().tolist()))

print("\n========== NORMALIZED MONTH EXAMPLES ==========")
p_date = pd.to_datetime(proposal["Date"], errors="coerce")
s_date = pd.to_datetime(stockouts["Date"], errors="coerce")
print("Proposal:", p_date.dt.to_period("M").astype(str).head(10).tolist())
print("Stockouts:", s_date.dt.to_period("M").astype(str).head(10).tolist())
