#!/usr/bin/env python
"""Generate a beta regime landscape scatter plot."""

import os

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd

# Load data
df = pd.read_csv("results/beta_screen_40y.csv")

# Drop rows with missing data
df = df.dropna(subset=["Regime", "Beta_Percentile", "Pct_From_MA"])

# Create scatter plot
fig, ax = plt.subplots(figsize=(12, 8))
colors = df["Regime"].map({"risk-on": "green", "risk-off": "red"}).fillna("gray").tolist()
ax.scatter(df["Beta_Percentile"], df["Pct_From_MA"] * 100, c=colors, alpha=0.6)
ax.axhline(0, color="gray", linestyle="--")
ax.axvline(50, color="gray", linestyle="--")
ax.set_xlabel("Beta Percentile (0-100)")
ax.set_ylabel("% From MA")
ax.set_title(f"Beta Regime Landscape ({len(df)} stocks)")

# Add quadrant labels
ax.text(75, 20, "High Beta + Risk-On\n(Extended)", ha="center", fontsize=9, alpha=0.7)
ax.text(25, 20, "Low Beta + Risk-On\n(Calm Momentum)", ha="center", fontsize=9, alpha=0.7)
ax.text(75, -20, "High Beta + Risk-Off\n(Capitulation?)", ha="center", fontsize=9, alpha=0.7)
ax.text(25, -20, "Low Beta + Risk-Off\n(Quiet Weakness)", ha="center", fontsize=9, alpha=0.7)

# Ensure output directory exists
os.makedirs("charts", exist_ok=True)

# Save
plt.savefig("charts/beta_landscape.png", dpi=150, bbox_inches="tight")
print("Saved to charts/beta_landscape.png")
print(f"Total stocks: {len(df)}")

risk_on_count = (df["Regime"] == "risk-on").sum()
risk_off_count = (df["Regime"] == "risk-off").sum()
print(f"Risk-On: {risk_on_count}")
print(f"Risk-Off: {risk_off_count}")

# Show interesting candidates
print("\n--- High Beta Percentile + Risk-Off (Potential Capitulation) ---")
capitulation = df[(df["Beta_Percentile"] > 80) & (df["Regime"] == "risk-off")].sort_values(
    "Beta_Percentile", ascending=False
)
if len(capitulation) > 0:
    print(capitulation[["Ticker", "Beta", "Beta_Percentile", "Pct_From_MA"]].head(10).to_string())
else:
    print("None found")
