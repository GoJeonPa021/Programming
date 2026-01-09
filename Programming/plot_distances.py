"""
plot_distances.py

Reads nearest/furthest distance files produced by nearest_furthest.cpp
and generates histograms for standard and wraparound geometries for use
in the report.
"""
import numpy as np
import matplotlib.pyplot as plt

def load_distances(filename):
    with open(filename, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values)

# Load data from C++ outputs
nearest_std = load_distances("nearest_standard.txt")
furthest_std = load_distances("furthest_standard.txt")
nearest_wrap = load_distances("nearest_wraparound.txt")
furthest_wrap = load_distances("furthest_wraparound.txt")

n_points = len(nearest_std)
dataset_label = f"{n_points} points"

print("Dataset size:", n_points)
print("Standard geometry:")
print("  Avg nearest: ", nearest_std.mean())
print("  Avg furthest:", furthest_std.mean(), "\n")

print("Wraparound geometry:")
print("  Avg nearest: ", nearest_wrap.mean())
print("  Avg furthest:", furthest_wrap.mean(), "\n")

# Plot histograms
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

fig.suptitle(f"Distance distributions ({dataset_label})", fontsize=14)

axes[0, 0].hist(nearest_std, bins=50)
axes[0, 0].set_title("Nearest (Standard)")

axes[0, 1].hist(furthest_std, bins=50)
axes[0, 1].set_title("Furthest (Standard)")

axes[1, 0].hist(nearest_wrap, bins=50)
axes[1, 0].set_title("Nearest (Wraparound)")

axes[1, 1].hist(furthest_wrap, bins=50)
axes[1, 1].set_title("Furthest (Wraparound)")

for ax in axes.flat:
    ax.set_xlabel("Distance")
    ax.set_ylabel("Count")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

