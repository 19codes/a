import numpy as np

patterns = np.array([
    [1, 1, 0, 0],
    [1, 1, 0, 1],
    [0, 0, 1, 1],
    [0, 1, 1, 1]
], dtype=float)

num_features = patterns.shape[1]
rho = 0.6

# Classic ART1 weight names
B = []  # bottom-up:  input → category  (used for SCORING)
T = []  # top-down:   category → input  (used for VIGILANCE TEST)

def add_category(x):
    B.append(np.ones(num_features) / (1 + num_features))  # standard init
    T.append(np.ones(num_features))                        # standard init
    j = len(B) - 1
    update(j, x)
    return j

def update(j, x):
    x_and_T = x * T[j]
    T[j] = x_and_T                               # top-down update
    B[j] = x_and_T / (0.5 + np.sum(x_and_T))    # bottom-up update

def predict(x):
    inhibited = set()
    while True:
        # Step 1: bottom-up activation (score ALL nodes, pick best)
        scores = [np.dot(B[j], x) if j not in inhibited else -np.inf
                  for j in range(len(B))]

        if not scores or max(scores) == -np.inf:
            return add_category(x)   # no match → new cluster

        # Step 2: winner-takes-all
        J = int(np.argmax(scores))

        # Step 3: vigilance test using top-down T
        match = np.sum(x * T[J]) / (np.sum(x) + 1e-8)

        if match >= rho:
            update(J, x)   # resonance → learn
            return J
        else:
            inhibited.add(J)   # mismatch reset → inhibit, try next

clusters = [predict(p) for p in patterns]

print("Pattern -> Cluster Assignment")
for p, c in zip(patterns, clusters):
    print(p.astype(int), "-> Cluster", c)