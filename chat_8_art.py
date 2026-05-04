import numpy as np

class ART1:
    def __init__(self, input_size, num_categories, rho=0.4, alpha=2):
        self.n = input_size
        self.m = num_categories
        self.rho = rho
        self.alpha = alpha

        # Initialize weights
        self.B = np.full((self.n, self.m), 1 / (1 + self.n))  # bottom-up
        self.T = np.ones((self.m, self.n))                   # top-down

    def norm(self, x):
        return np.sum(x)

    def intersection(self, x, t):
        return x * t  # element-wise AND

    def compute_f2(self, x):
        return np.dot(x, self.B)

    def vigilance_test(self, x_new, s):
        return self.norm(x_new) / self.norm(s)

    def update_weights(self, x_new, J):
        # Update bottom-up weights
        for i in range(self.n):
            self.B[i][J] = (self.alpha * x_new[i]) / (self.alpha - 1 + self.norm(x_new))

        # Update top-down weights
        self.T[J] = x_new.copy()

    def process_input(self, s):
        print("\nInput:", s)

        x = s.copy()

        # Step 6: Compute F2 activations
        y = self.compute_f2(x)
        print("F2 activations:", y)

        # Step 8: Winner selection
        J = np.argmax(y)
        print("Winner node:", J)

        # Step 9: Recompute F1
        x_new = self.intersection(s, self.T[J])
        print("Updated F1:", x_new)

        # Step 11: Vigilance test
        match = self.vigilance_test(x_new, s)
        print("Match:", match)

        if match >= self.rho:
            print("Resonance → Updating weights")
            self.update_weights(x_new, J)
        else:
            print("Reset condition → No update")

        print("Updated Bottom-up Weights:\n", self.B)
        print("Updated Top-down Weights:\n", self.T)

    def train(self, data):
        for s in data:
            self.process_input(s)


# -------------------------
# Usage (same as your problem)
# -------------------------

inputs = np.array([
    [0,0,0,1],
    [0,1,0,1],
    [0,0,1,1],
    [1,0,0,0]
])

art = ART1(input_size=4, num_categories=3, rho=0.4, alpha=2)
art.train(inputs)