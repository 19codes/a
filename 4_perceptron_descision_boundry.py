import numpy as np
import matplotlib.pyplot as plt

class perceptron():
    def __init__(self, input_size, learning_rate=0.1,epochs=20,threshold=0):
        self.bias = 0.0
        self.weights = np.zeros(input_size)
        self.lr = learning_rate
        self.epochs = epochs
        self.threshold = threshold

    def activation(self, x):
        return 1 if x > 0 else 0
        # if x > self.threshold:
        #     return 1
        # elif -self.threshold <= x <= self.threshold:
        #     return 0
        # else:
        #     return -1

    def predict(self,inputs):
        net = np.dot(inputs,self.weights) + self.bias
        return self.activation(net)

    def train(self,inputs,labels):
        for _ in range(self.epochs):
            for x,t in zip(inputs,labels):
                output = self.predict(x)
                if (output != t):
                    self.weights += self.lr * (t-output) * x
                    self.bias += self.lr * (t-output)

# Prepare a linearly separable dataset

# Feature matrix (X) and Labels (y)
X = np.array([[2, 2], [3, 1], [2, 3], [1, 2], [6, 7], [7, 6], [8, 8], [7, 8]])
y = np.array([0,0,0,0,1, 1, 1, 1])

perc = perceptron(input_size=2)
perc.train(X,y)

plt.scatter(X[:,0],X[:,1],c=y,cmap='bwr',edgecolor='k',s=100)
print(perc.weights)
x_line = np.array([0, 10])
if perc.weights[1] != 0: # Avoid division by zero
    y_line = -(perc.weights[0] / perc.weights[1]) * x_line - (perc.bias / perc.weights[1])
    plt.plot(x_line, y_line, 'k--', label='Decision Boundary Line')

plt.title('Perceptron Decision Boundary')
plt.xlabel('Feature 1 (X-axis)')
plt.ylabel('Feature 2 (Y-axis)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
