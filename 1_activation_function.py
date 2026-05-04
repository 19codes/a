import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1/(1+np.exp(-x))

def tanh(x):
    return (np.exp(x) - np.exp(-x)) / (np.exp(x)+np.exp(-x))

def relu(x):
    return np.where(x>0, x, 0)

def leaky_relu(x, alpha=0.01):
    return np.where(x>0, x, alpha*x)

def ramp(x):
    lis = []
    for i in x:
        if (i > 1): lis.append(1)
        elif (i < 0): lis.append(0)
        else: lis.append(i)
    return lis

x = np.linspace(-10,10,400)

plt.figure(figsize=(10,12))

plt.subplot(3,2,1)
plt.plot(x,sigmoid(x))
plt.title("sigmoid")
plt.grid()


plt.subplot(3,2,2)
plt.plot(x,tanh(x))
plt.title("tanh")
plt.grid()

plt.subplot(3,2,3)
plt.plot(x,relu(x))
plt.title("relu")
plt.grid()

plt.subplot(3,2,4)
plt.plot(x,leaky_relu(x))
plt.title("leaky_relu")
plt.grid()

plt.subplot(3,2,5)
plt.plot(x,ramp(x))
plt.title("ramp")
plt.grid()


plt.tight_layout()
plt.show()