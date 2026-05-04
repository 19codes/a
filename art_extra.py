"""
Simple ART1 Neural Network (Adaptive Resonance Theory)
Clusters binary patterns based on a vigilance threshold.
"""

import numpy as np

class ART1:
    def __init__(self, n_features, vigilance=0.7):
        self.n_features = n_features
        self.vigilance = vigilance
        self.weights = []  # Top-down weight vectors (prototypes)

    def predict(self, x):
        for j, w in enumerate(self.weights):
            # Vigilance test: how much of x is captured by prototype w
            match = np.sum(x * w) / (np.sum(x) + 1e-10)
            if match >= self.vigilance:
                # Resonance: update prototype and return cluster index
                self.weights[j] = x * w
                return j
        # No match found: create new cluster
        self.weights.append(x.copy())
        return len(self.weights) - 1

    def fit(self, X):
        labels = []
        for x in X:
            labels.append(self.predict(x))
        return np.array(labels)


# --- Demo ---
# 5x5 binary patterns (flattened)
patterns = np.array([
    [1,1,1,1,1, 1,0,0,0,0, 1,1,1,1,0, 1,0,0,0,0, 1,1,1,1,1],  # E
    [1,1,1,1,1, 1,0,0,0,0, 1,1,1,1,0, 1,0,0,0,0, 1,1,1,1,1],  # E (same)
    [1,1,1,1,1, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0],  # T
    [1,1,1,1,1, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0],  # T (same)
    [1,0,0,0,1, 0,1,0,1,0, 0,0,1,0,0, 0,1,0,1,0, 1,0,0,0,1],  # X
], dtype=float)

model = ART1(n_features=25, vigilance=0.85)
labels = model.fit(patterns)

print("ART1 Neural Network - Pattern Clustering")
print(f"Vigilance (rho): {model.vigilance}")
print(f"Patterns clustered: {len(patterns)}")
print(f"Clusters found: {len(model.weights)}\n")

names = ["E-shape", "E-shape (copy)", "T-shape", "T-shape (copy)", "X-shape"]
for i, (name, label) in enumerate(zip(names, labels)):
    print(f"  Pattern {i} ({name:15s}) → Cluster {label}")
