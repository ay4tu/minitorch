"""
Streamlit app for visualizing MiniTorch datasets and operators.
"""

import streamlit as st
import matplotlib.pyplot as plt

from minitorch.datasets import simple, split, xor

st.title("MiniTorch Module 0 — Dataset Visualizer")

# --- Sidebar controls ---
st.sidebar.header("Settings")
dataset_name = st.sidebar.selectbox(
    "Dataset",
    ["simple", "split", "xor"],
)
N = st.sidebar.slider("Number of points", min_value=50, max_value=500, value=100, step=50)

# --- Generate data ---
generators = {"simple": simple, "split": split, "xor": xor}
points, labels = generators[dataset_name](N)

xs = [p[0] for p in points]
ys = [p[1] for p in points]
colors = ["#e74c3c" if l == 1 else "#3498db" for l in labels]

# --- Plot ---
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(xs, ys, c=colors, s=30, alpha=0.8, edgecolors="white", linewidths=0.3)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("x", fontsize=12)
ax.set_ylabel("y", fontsize=12)
ax.set_title(f"{dataset_name.capitalize()} Dataset  (N={N})", fontsize=14)
ax.legend(
    handles=[
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=8, label="Class 1"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#3498db", markersize=8, label="Class 0"),
    ],
    loc="upper right",
)
ax.grid(True, alpha=0.2)
st.pyplot(fig)

# --- Dataset descriptions ---
descriptions = {
    "simple": "Linear split — class 1 if x ≥ 0.5, else class 0.",
    "split":  "Edge vs center — class 1 if x < 0.2 or x > 0.8, else class 0.",
    "xor":    "XOR pattern — class 1 if exactly one of x, y is ≥ 0.5.",
}
st.caption(descriptions[dataset_name])
