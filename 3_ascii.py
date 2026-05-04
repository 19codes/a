import numpy as np

class perceptron():
    def __init__(self, input_size, learning_rate=0.1,epochs=20,threshold=0):
        self.bias = 0.0
        self.weights = np.zeros(input_size)
        self.lr = learning_rate
        self.epochs = epochs
        self.threshold = threshold

    def activation(self, x):
        if x > self.threshold:
            return 1
        elif -self.threshold <= x <= self.threshold:
            return 0
        else:
            return -1

    def predict(self,inputs):
        net = np.dot(inputs,self.weights) + self.bias
        return self.activation(net)

    def train(self,inputs,labels):
        for _ in range(self.epochs):
            for x,t in zip(inputs,labels):
                output = self.predict(x)
                if (output != t):
                    self.weights += self.lr * t * x
                    self.bias += self.lr * t


ascii = list(range(48,58))

x = np.array([[int(bit) for bit in format(val,'08b')] for val in ascii])

y = np.array([-1,1,-1,1,-1,1,-1,1,-1,1])

perc = perceptron(input_size=8)
perc.train(x,y)

for i in x:
    output = perc.predict(i)
    ans = "Even" if output == -1 else "ODD"
    print(f"{i}     {output}    {ans}")

