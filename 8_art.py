import numpy as np


#   ART-1 Neural Network

# Parameters
num_features = 4
num_clusters = 3
vigilance    = 0.6          # similarity threshold

# Input Patterns (Binary)
X = np.array([
    [1, 1, 0, 0],
    [1, 1, 0, 1],
    [0, 0, 1, 1],
    [0, 0, 1, 0]
])

# Initialize Weights
W = np.ones((num_clusters, num_features)) / (1 + num_features)   # Bottom-up weights
T = np.ones((num_clusters, num_features))                         # Top-down weights



#   ART-1 Algorithm

def art1(X, W, T, vigilance):
    clusters = []

    for i, x in enumerate(X):
        print(f"\nInput Pattern {i+1}: {x}")

        while True:
            # Step 1: Compute matching scores (bottom-up activation)
            net = np.dot(W, x)

            # Step 2: Choose best matching neuron (winner)
            j = np.argmax(net)

            # Step 3: Vigilance test — check similarity with top-down weights
            match = np.sum(np.minimum(x, T[j])) / np.sum(x)
            print(f"  Testing cluster {j} | match = {match:.2f}", end="")

            if match >= vigilance:
                print(f"  --> RESONANCE | Assigned to cluster {j}")

                # Step 4: Update weights (learn the pattern)
                T[j] = np.minimum(x, T[j])
                W[j] = T[j] / (0.5 + np.sum(T[j]))

                clusters.append(j)
                break

            else:
                # Mismatch — inhibit this neuron, try next best
                print(f"  --> Mismatch (below vigilance), inhibiting cluster {j}")
                W[j] = -1

                # If all clusters inhibited, no suitable cluster found
                if np.all(W <= -1):
                    print("  No suitable cluster found!")
                    clusters.append(-1)
                    break

    return clusters


# ─────────────────────────────────────────
#   Run ART-1
# ─────────────────────────────────────────

print("       ART-1 Neural Network")
print(f"       Vigilance  = {vigilance}")


cluster_result = art1(X, W.copy(), T.copy(), vigilance)


print("Final Cluster Assignments:", cluster_result)

print("\nPattern → Cluster Summary:")
for i, c in enumerate(cluster_result):
    print(f"  Pattern {i+1} {X[i]} --> Cluster {c}")