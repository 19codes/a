print("Mp neuron has no training parameter. Analysis has to be performed to decide the netowrk weights and threshold")
w1 = 1
w2 = -1
threshold = 1

def mp_neuron(w1,w2,x1,x2,threshold):
    net = w1*x1 + w2*x2
    if (net >= threshold): return 1
    else: return 0

print("X1   X2  ANDNOT")
for x1 in [0,1]:
    for x2 in [0,1]:
        print(f"{x1}    {x2}    {mp_neuron(w1,w2,x1,x2,threshold)}")