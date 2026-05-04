import numpy as np

class bpn:
    def __init__(self,input_size,hidden_size,output_size,lr=0.1):
        self.W1 = np.random.uniform(-1,1,(input_size,hidden_size))
        self.B1 = np.random.uniform(-1,1,(1,hidden_size))

        self.W2 = np.random.uniform(-1,1,(hidden_size,output_size))
        self.B2 = np.random.uniform(-1,1,(1,output_size))

        self.lr = lr

    def sigmoid(self,x):
        return 1/(1+np.exp(-x))

    def sigmoid_der(self,x):
        return x * (1-x)

    def forward_propogation(self,x):
        net1 = np.dot(x,self.W1) + self.B1
        self.out1 = self.sigmoid(net1)

        net2 = np.dot(self.out1,self.W2) + self.B2
        self.out2 = self.sigmoid(net2)

        return self.out2

    def back_propogation(self,x,y,output):
        error = y - output
        output_delta = error * self.sigmoid_der(output)

        hidden_error = output_delta.dot(self.W2.T)
        hidden_delta = hidden_error * self.sigmoid_der(self.out1)

        #weight update
        self.W2 += self.lr * self.out1.T.dot(output_delta)
        self.B2 += self.lr * np.sum(output_delta)

        self.W1 += self.lr * x.T.dot(hidden_delta)
        self.B1 += self.lr * np.sum(hidden_delta)

    def train(self,x,y,epochs=10000):
        for epoch in range(epochs):
            output = self.forward_propogation(x)

            self.back_propogation(x,y,output)

            if epoch%1000 == 0:
                loss = np.mean(np.square(y-output))
                print(f"Epochs:{epoch} |   loss:{loss}")

x = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

network = bpn(2,4,1)
network.train(x,y)

print("X1   X2  output")
predictions = network.forward_propogation(x)
for i in range(len(x)):
    print(f"{x[i][0]}   {x[i][1]}   {int(np.round(predictions[i][0]))}")