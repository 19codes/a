import numpy as np

def sign(x):
    return np.where(x > 0, 1, -1)

X = np.array([[1,1,1,1,-1,-1,-1,-1],[-1,-1,-1,-1,1,1,1,1]])
Y = np.array([[1,-1,1,-1,1,-1,1,-1],[-1,1,-1,1,-1,1,-1,1]])

W = np.zeros((X.shape[1],Y.shape[1]))

#learning
for i in range(len(X)):
    W += np.outer(X[i],Y[i])

print("X->Y")
for i in X:
    y = sign(np.dot(i,W))
    print(f"Input:{i}")
    print(f"Recalled:{y}")

print()
print("Y->X")
for i in Y:
    x = sign(np.dot(i,W.T))
    print(f"Input:{i}")
    print(f"Recalled:{x}")
