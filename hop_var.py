import numpy as np

class HopfieldNetwork:
    def __init__(self,num_neurons):
        self.num_neurons = num_neurons
        self.W = np.zeros((num_neurons,num_neurons))

    def train(self,patterns):
        # training network on patterns
        for pat in patterns:
            p_col = pat.reshape(-1,1)
            self.W += np.dot(p_col,p_col.T)

        np.fill_diagonal(self.W,0)

        self.W /= self.num_neurons
        print("Training complete.")

    
    def predict(self,noisy_pattern,steps=5):

        state = np.copy(noisy_pattern)
        while True:
            change = 0
            for i in range(self.num_neurons):
                net_input = np.dot(self.W[i], state)

                new_val = 1 if net_input > 0 else -1 if net_input < 0 else state[i]
                if new_val != state[i]:
                    state[i] = new_val
                    change = 1

            if change == 0:
                return state
        return state

# testing hopfield
vector_1 = np.array([1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1])
vector_2 = np.array([1,1,1,1, 1,1,1,1, -1,-1,-1,-1, -1,-1,-1,-1])
vector_3 = np.array([1,1,1,1, -1,-1,-1,-1, 1,1,1,1, -1,-1,-1,-1])
vector_4 = np.array([1,1,-1,-1, 1,1,-1,-1, 1,1,-1,-1, 1,1,-1,-1])

patterns = np.array([vector_1,vector_2,vector_3,vector_4])

# initialize and train
network = HopfieldNetwork(num_neurons=16)
network.train(patterns)

noisy_vector_3 = np.copy(vector_3)
noisy_vector_3[0] = -1
noisy_vector_3[4] = 1
noisy_vector_3[8] = -1
noisy_vector_3[12] = 1

print(f"Original Vector:    {vector_3}")
print(f"Noisy Vector:       {noisy_vector_3}")
retrieved_pattern = network.predict(noisy_pattern=noisy_vector_3,steps=10)
print(f"Predicted Vector:   {retrieved_pattern}")

if np.array_equal(retrieved_pattern,vector_3):
    print("Successs!")
else:
    print("Failure!")