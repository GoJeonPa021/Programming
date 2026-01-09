# Programming
# Nearest and Furthest Neighbour Analysis

This repository contains a C++ implementation and Python analysis for computing
nearest- and furthest-neighbour distances under different geometries, together
with a written report.

The project focuses on efficient distance computation, data output, and
visualisation of results.

---

## Files Included

- `nearest_furthest.cpp`  
  C++ program that computes nearest- and furthest-neighbour distances for a set
  of points under different geometric settings and outputs the results to files.

- `plot_distances.py`  
  Python script used to read the output data from the C++ program and generate
  plots of the distance distributions.

- `Zhaoyang_Yu_Report.pdf`  
  Written report describing the methodology, results, and performance analysis.

- `exercise.pdf`  
  Project specification and task description.

---

## How to Run

### Compile the C++ Code
```bash
g++ nearest_furthest.cpp -O2 -o nearest_furthest
