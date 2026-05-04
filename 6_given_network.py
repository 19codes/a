import numpy as np
import matplotlib.pyplot as plt

class multiclass_bpn:
    def __init__(self,input_size,hidden_size,output_size,lr=0.1):
        self.W1 = np.random.uniform(-1,1,(input_size,hidden_size))
        self.B1 = np.random.uniform(-1,1,(1,hidden_size))

        self.W2 = np.random.uniform(-1,1,(hidden_size,output_size))
        self.B2 = np.random.uniform(-1,1,(1,output_size))

        self.lr = lr

    def relu(self,x):
        return np.where(x > 0, x, 0)

    def relu_der(self,z):
        return (z > 0).astype(float)

    def softmax(self,z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
        
    def forward_propogation(self,x):
        net1 = np.dot(x,self.W1) + self.B1
        self.out1 = self.relu(net1)

        net2 = np.dot(self.out1,self.W2) + self.B2
        self.out2 = self.softmax(net2)
        return self.out2

    def back_propogation(self,x,y,output):

        m = x.shape[0]

        # Output layer
        output_delta = output - y
        delta_W2 = (1/m) * np.dot(self.out1.T, output_delta)
        delta_B2 = (1/m) * np.sum(output_delta, axis=0, keepdims=True)

        # Hidden layer
        error_hidden = np.dot(output_delta, self.W2.T)
        hidden_delta = error_hidden * self.relu_der(self.out1)

        delta_W1 = (1/m) * np.dot(x.T, hidden_delta)
        delta_B1 = (1/m) * np.sum(hidden_delta, axis=0, keepdims=True)

        # Gradient descent
        self.W2 -= self.lr * delta_W2
        self.B2 -= self.lr * delta_B2

        self.W1 -= self.lr * delta_W1
        self.B1 -= self.lr * delta_B1

    def train(self,x,y,epochs=10000):
        for epoch in range(epochs):
            output = self.forward_propogation(x)

            self.back_propogation(x,y,output)

            if epoch%1000 == 0:
                loss = -np.mean(np.sum(y * np.log(output + 1e-8), axis=1))
                print(f"Epoch:{epoch}   loss:{loss}")



x = np.array([[2,2],[1,2],[2,1],[8,3],[8,1],[9,1],[8,8],[8,9],[9,8]])
y = np.array([
    [1,0,0],[1,0,0],[1,0,0],   # class 0
    [0,1,0],[0,1,0],[0,1,0],   # class 1
    [0,0,1],[0,0,1],[0,0,1]    # class 2
])

network = multiclass_bpn(2,100,3)
network.train(x,y)

predictions = network.forward_propogation(x)
round_pred = np.round(predictions)

plt.scatter(x[:,0],x[:,1],c=np.dot(round_pred,[[1],[2],[3]]),cmap='bwr',edgecolor='k',s=100)
plt.show()

for i in range(len(x)):
    print(f"{x[i][0]}     {x[i][1]}     {predictions[i]}")