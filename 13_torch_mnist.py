import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

batch_size = 64
learning_rate = 0.01
epochs = 3

transform = transforms.Compose([
    transforms.ToTensor()
])

train_dataset = torchvision.datasets.MNIST(root='./data',train=True, transform=transform,download=True)
train_loader =  torch.utils.data.DataLoader(dataset=train_dataset,batch_size=batch_size,shuffle=True)

test_dataset = torchvision.datasets.MNIST(root='./data',train=False,transform=transform,download=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset,batch_size=batch_size,shuffle=False)

class digitalrecognizercnn(nn.Module):
    def __init__(self):
        super(digitalrecognizercnn,self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1,out_channels=32,kernel_size=3,padding=1)
        self.conv2 = nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,padding=1)

        self.pool = nn.MaxPool2d(kernel_size=2,stride=2)
        self.relu = nn.ReLU()

        self.fc1 = nn.Linear(64 * 7 * 7 , 128)
        self.fc2 = nn.Linear(128,10)

    def forward(self,x):
        x = self.pool(self.relu(self.conv1(x)))

        x = self.pool(self.relu(self.conv2(x)))

        x = x.view(-1,64*7*7)

        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        return x

model = digitalrecognizercnn()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=learning_rate)

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for i, (images,labels) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        running_loss+=loss.item()

        if (i+1) % 300 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {running_loss/300:.4f}")
            running_loss = 0.0


print("\n--- Starting Evaluation ---")
model.eval() # Set model to evaluation mode
correct = 0
total = 0

# Turn off gradient calculation (saves memory and speeds up testing)
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        
        # Get the index of the highest predicted probability
        _, predicted = torch.max(outputs.data, 1)
        
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Accuracy of the model on the 10,000 test images: {accuracy:.2f}%")
