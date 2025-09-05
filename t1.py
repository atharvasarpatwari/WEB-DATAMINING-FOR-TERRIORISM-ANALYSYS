import pandas as pd
import numpy as np

# === Load Node Data ===
ae = pd.read_csv("AE_Nodes_Public_Version2.csv")
bali1 = pd.read_csv("Bali1_Nodes_Public_Version2.csv")
bali2 = pd.read_csv("Bali2_Nodes_Public_Version2.csv")
ce = pd.read_csv("CE_Nodes_Public_Version2.csv")
ham = pd.read_csv("Hamburg_Nodes_Public_Version2.csv")
mad = pd.read_csv("Madrid_Nodes_Public_Version2.csv")
par = pd.read_csv("PAR_Nodes_Public_Version2.csv")
sea = pd.read_csv("SEA_Nodes_Public_Version2.csv")
viv = pd.read_csv("Vivace_Nodes_Public_Version2.csv")

# === Load Relations Data ===
a1 = pd.read_csv("AE_Relations_Public_Version2.csv")
b1 = pd.read_csv("Bali1_Relations_Public_Version2.csv")
c1 = pd.read_csv("Bali2_Relations_Public_Version2.csv")
d1 = pd.read_csv("CE_Relations_Public_Version2.csv")
f1 = pd.read_csv("Hamburg_Relations_Public_Version2.csv")
h1 = pd.read_csv("Madrid_Relations_Public_Version2.csv")
i1 = pd.read_csv("PAR_Relations_Public_Version2.csv")
j1 = pd.read_csv("SEA_Relations_Public_Version2.csv")
k1 = pd.read_csv("Vivace_Relations_Public_Version2.csv")

# === Add Metadata for Each Dataset ===
ae["Dataset Number"] = 1
ae["Dataset"] = "Australian Embassy Bombing 2004, Indonesia"
ae["Label"] = "AE"
ae["Country"] = "Indonesia"
ae["City"] = np.nan

bali1["Dataset Number"] = 2
bali1["Dataset"] = "Bali bombings 2002, Indonesia"
bali1["Label"] = "Bali 2002"
bali1["Country"] = "Indonesia"
bali1["City"] = "Bali"

bali2["Dataset Number"] = 3
bali2["Dataset"] = "Bali bombings 2005, Indonesia"
bali2["Label"] = "Bali 2005"
bali2["Country"] = "Indonesia"
bali2["City"] = "Bali"

# ✅ Repeat for ce, ham, mad, par, sea, viv in the same way
# Example:
ce["Dataset Number"] = 4
ce["Dataset"] = "Central Europe Terrorism Dataset"
ce["Label"] = "CE"
ce["Country"] = np.nan
ce["City"] = np.nan

# === Combine All Node Data ===
nodes = pd.concat([ae, bali1, bali2, ce, ham, mad, par, sea, viv], ignore_index=True)

# === Combine All Relation Data ===
relations = pd.concat([a1, b1, c1, d1, f1, h1, i1, j1, k1], ignore_index=True)

# === Save Results ===
nodes.to_csv("All_Nodes.csv", index=False)
relations.to_csv("All_Relations.csv", index=False)

print("✅ Data cleaned and saved into All_Nodes.csv and All_Relations.csv")
