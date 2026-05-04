import numpy as np

x = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

input_size = 2
hidden_size = 4
output_size = 1
learning_rate = 0.1
epochs = 10000


W1 = np.random.uniform(-1,1,(input_size,hidden_size))
b1 = np.random.uniform(-1,1,(1,hidden_size))
W2 = np.random.uniform(-1,1,(hidden_size,output_size))
b2 = np.random.uniform(-1,1,(1,output_size))

def sigmoid(x):
    return 1/(1+np.exp(-x))

def sig_der(x):
    return x * (1-x)


for i in range(epochs):
    net1 = np.dot(x,W1) + b1
    out1 = sigmoid(net1)

    net2 = np.dot(out1,W2) + b2
    out2 = sigmoid(net2)

    output_error = y - out2
    output_delta = output_error * sig_der(out2)

    hidden_error = output_delta.dot(W2.T)
    hidden_delta = hidden_error * sig_der(out1)

    #calculate updates
    W2 += learning_rate * out1.T.dot(output_delta)
    b2 += learning_rate * np.sum(output_delta)

    W1 += learning_rate * x.T.dot(hidden_delta)
    b1 += learning_rate * np.sum(hidden_delta)


print("\nTraining Complete!")
print("-" * 30)
print("Target Output vs Predicted Output:")
for i in range(len(x)):
    print(f"Input: {x[i]} | Target: {y[i][0]} | Predicted: {out2[i][0]:.4f} -> Rounded: {int(np.round(out2[i][0]))}")
