import pandas as pd
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/metadata.csv")

print("Shape:", df.shape)
print("Batery number:", df["battery_id"].nunique())
print(df.groupby("battery_id").size())
print(df["type"].value_counts())

for col in ["Capacity", "Re", "Rct"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
print(df.groupby("type")[["Capacity", "Re", "Rct"]].count())


print(df.groupby("battery_id")["ambient_temperature"].unique())


dis = df[df["type"] == "discharge"].dropna(subset=["Capacity"]).copy()
dis = dis.sort_values(["battery_id", "test_id"])
dis["cycle"] = dis.groupby("battery_id").cumcount() + 1  

print(dis.groupby("battery_id")["cycle"].max())


batteries = ["B0005", "B0006", "B0007", "B0018"]
plt.figure(figsize=(7, 4))
for b in batteries:
    d = dis[dis["battery_id"] == b]
    if len(d) > 0:
        plt.plot(d["cycle"], d["Capacity"], label=b)
plt.xlabel("Cycle")
plt.ylabel("Capacity (Ah)")
plt.legend()
plt.tight_layout()
plt.savefig("results/capacity_vs_cycle.png", dpi=200)
print("Picture file was saved in there :  results/capacity_vs_cycle.png ")
