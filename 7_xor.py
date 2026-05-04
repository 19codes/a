import numpy as np

class BPN:
    def __init__(self,input_size,hidden_size,output_size,lr=0.1):
        self.W1 = np.random.uniform(-1,1,(input_size,hidden_size))
        self.b1 = np.random.uniform(-1,1,(1,hidden_size))

        self.W2 = np.random.uniform(-1,1,(hidden_size,output_size))
        self.b2 = np.random.uniform(-1,1,(1,output_size))

        self.lr = lr

    def sigmoid(self,x):
        return 1/(1+np.exp(-x))

    def sigmoid_der(self,x):
        return x * (1 - x)

    def forward_propogation(self,x):
        net1 = x.dot(self.W1) + self.b1
        self.out1 = self.sigmoid(net1)

        net2 = self.out1.dot(self.W2) + self.b2
        self.out2 = self.sigmoid(net2)

        return self.out2
    
    def back_propogation(self,x,y,output):
        error = y - output
        output_delta = error * self.sigmoid_der(self.out2)

        hidden_error = output_delta.dot(self.W2.T)
        hidden_delta = hidden_error * self.sigmoid_der(self.out1)

        self.W2 += self.lr* self.out1.T.dot(output_delta)
        self.b2 += self.lr * np.sum(output_delta)

        self.W1 += self.lr * x.T.dot(hidden_delta)
        self.b1 += self.lr * np.sum(hidden_delta)

    def train(self,x,labels,epochs):
        for _ in range(epochs):
            output = self.forward_propogation(x)

            self.back_propogation(x,labels,output)

    def predict(self,x):
        output = self.forward_propogation(x)
        return np.round(output)

# XOR inputs (Features)
X_train = np.array([[0, 0],
                    [0, 1],
                    [1, 0],
                    [1, 1]])

# XOR outputs (Labels)
# Target is 1 only if inputs are different
y_train = np.array([[0],
                    [1],
                    [1],
                    [0]])
# Initialize the Network: 2 inputs, 4 hidden neurons, 1 output
ann = BPN(input_size=2, hidden_size=4, output_size=1, lr=0.5)

print(ann.W1)
print(ann.b1)

print("Starting Training Process...")
print("-" * 30)
ann.train(X_train, y_train, epochs=1000)

print("-" * 30)
print("Training Complete. Testing Predictions:")

# Test the trained network
predictions = ann.predict(X_train)
for i in range(len(X_train)):
    print(f"{X_train[i][0]}     {X_train[i][1]}     {predictions[i]}")