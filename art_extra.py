"""
Classic ART1 Neural Network
============================
Uses BOTH weight sets as per the original Carpenter & Grossberg (1987) paper:

  B[j] = bottom-up weights  (input → category)  used for ACTIVATION
  T[j] = top-down weights   (category → input)  used for VIGILANCE TEST

Algorithm:
  1. Present binary input x
  2. Compute bottom-up activation: score_j = B[j] · x
  3. Winner J = argmax(score_j)   <-- winner-takes-all
  4. Vigilance test using top-down T: |x AND T[J]| / |x| >= rho ?
       YES (resonance) --> update both B and T, assign cluster
       NO  (mismatch)  --> inhibit J, try next best
  5. If no winner --> create new category node
"""

import numpy as np


class ART1:
    def __init__(self, n_features, vigilance=0.7, beta=1.0):
        self.n = n_features
        self.rho = vigilance
        self.beta = beta        # learning rate (1.0 = fast learning)
        self.B = []             # bottom-up weights:  B[j] shape (n,)
        self.T = []             # top-down weights:   T[j] shape (n,)

    def _add_category(self, x):
        """Create a new category node, initialised to input x."""
        # Bottom-up init: 1 / (1 + n)  (standard ART1 init)
        self.B.append(np.ones(self.n) / (1 + self.n))
        # Top-down init: all 1s (accepts everything initially)
        self.T.append(np.ones(self.n))
        j = len(self.B) - 1
        self._update(j, x)
        return j

    def _update(self, j, x):
        """Update both weight vectors for winning node j."""
        x_and_T = x * self.T[j]                          # fuzzy AND
        # Top-down update
        self.T[j] = (1 - self.beta) * self.T[j] + self.beta * x_and_T
        # Bottom-up update
        self.B[j] = x_and_T / (0.5 + np.sum(x_and_T))

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        inhibited = set()

        while True:
            # --- Step 1: bottom-up activation ---
            scores = [
                np.dot(self.B[j], x) if j not in inhibited else -np.inf
                for j in range(len(self.B))
            ]

            if not scores or max(scores) == -np.inf:
                # No uncommitted node left -- create new category
                return self._add_category(x)

            # --- Step 2: winner-takes-all ---
            J = int(np.argmax(scores))

            # --- Step 3: vigilance test (uses top-down T) ---
            x_and_T = x * self.T[J]
            match = np.sum(x_and_T) / (np.sum(x) + 1e-10)

            if match >= self.rho:
                # Resonance: update weights
                self._update(J, x)
                return J
            else:
                # Mismatch reset: inhibit this node and try again
                inhibited.add(J)

    def fit(self, X):
        return np.array([self.predict(x) for x in X])


# ── Demo ──────────────────────────────────────────────────────────────
patterns = np.array([
    [1,1,1,1,1, 1,0,0,0,0, 1,1,1,0,0, 1,0,0,0,0, 1,1,1,1,1],  # E
    [1,1,1,1,1, 1,0,0,0,0, 1,1,1,0,0, 1,0,0,0,0, 1,1,1,1,1],  # E copy
    [1,1,1,1,1, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0],  # T
    [1,1,1,1,1, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0],  # T copy
    [1,0,0,0,1, 0,1,0,1,0, 0,0,1,0,0, 0,1,0,1,0, 1,0,0,0,1],  # X
], dtype=float)

names = ["E-shape", "E-shape (copy)", "T-shape", "T-shape (copy)", "X-shape"]

model = ART1(n_features=25, vigilance=0.85)
labels = model.fit(patterns)

print("Classic ART1 — Carpenter & Grossberg 1987")
print(f"Vigilance (rho)  : {model.rho}")
print(f"Clusters found   : {len(model.B)}")
print()
print(f"  {'Pattern':<20} | B·x score (bottom-up) | Cluster")
print(f"  {'-'*20}-+-{'-'*22}-+---------")

# Re-run to show scores for display
for i, (x, name) in enumerate(zip(patterns, names)):
    scores = [np.dot(b, x) for b in model.B]
    winner = labels[i]
    score_str = "  ".join(f"C{j}:{s:.3f}" for j,s in enumerate(scores))
    print(f"  {name:<20} | {score_str:<22} | Cluster {winner}")

print()
print("Learned bottom-up weights B (first 8 bits shown):")
for j, b in enumerate(model.B):
    print(f"  B[{j}] = {np.round(b[:8], 3)}")

print()
print("Learned top-down weights T (first 8 bits shown):")
for j, t in enumerate(model.T):
    print(f"  T[{j}] = {np.round(t[:8], 3)}")
