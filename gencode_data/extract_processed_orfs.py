import pandas as pd

df_2way = pd.read_csv("gencode_pseudogenes_clean_truncated.csv")
df_main = pd.read_csv("gencode_data/gencode_main_processed_clean_truncated.csv")

# Drop the 2 translated pseudogenes
df_main = df_main[df_main["biotype"] != "translated_processed_pseudogene"].copy()

df_2way["source"] = "gencode_2way"
df_main["source"] = "gencode_main_processed"

# Ensure both DataFrames have the same optional metadata columns
for col in ["parent_id", "biotype"]:
    if col not in df_2way.columns:
        df_2way[col] = pd.NA
    if col not in df_main.columns:
        df_main[col] = pd.NA

cols = ["pseudogene_id", "source", "parent_id", "biotype", "seq_truncated"]
merged = pd.concat([df_2way[cols], df_main[cols]], ignore_index=True)

# Keep 2way rows on overlap so parent_id is preserved
merged = merged.drop_duplicates(subset=["seq_truncated"], keep="first").reset_index(drop=True)
merged["length"] = merged["seq_truncated"].str.len()

merged.to_csv("gencode_all_pseudogenes_clean.csv", index=False)

print(f"Final unique GENCODE pseudogenes: {len(merged)}")
print(f"Rows with parent_id:              {merged['parent_id'].notna().sum()}")
print(f"Rows with biotype:                {merged['biotype'].notna().sum()}")