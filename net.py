# Import libraries
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

# Building MLP architecture
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size), 
            nn.Tanh(),
            # nn.Sigmoid(),
            nn.Linear(hidden_size, output_size))
    
    
    def forward(self, x):
        return self.model(x)


def plot_decision_boundary(model, x, y):
    x = x.numpy()
    y = y.numpy()
    
    x_min, x_max = x[:, 0].min() - 1, x[:, 0].max() +1
    y_min, y_max = x[:, 1].min() - 1, x[:, 1].max() +1
    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))
    
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype= torch.float32)
    
    with torch.no_grad():
        preds = model(grid)
        _, predicted = torch.max(preds, 1)
    
    Z = predicted.numpy().reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha= 0.4, cmap= plt.cm.RdYlBu)
    plt.scatter(x[:, 0], x[:, 1], c= y, edgecolors= 'k', cmap=plt.cm.RdYlBu)
    plt.show()
        

# Reading dataset
data = pd.read_csv('Dataset.csv')

# Spliting labels and feature
x = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Normalizing data
sc = StandardScaler()
X = sc.fit_transform(x)

# Spliting train and test data
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size= 0.3, random_state= 22
    )

# Tensor transforming
x_train_tensor = torch.tensor(x_train, dtype= torch.float32)
y_train_tensor = torch.tensor(y_train, dtype= torch.long)
x_test_tensor = torch.tensor(x_test, dtype= torch.float32)
y_test_tensor = torch.tensor(y_test, dtype= torch.long)

# Creating dataset and dataloader
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
test_dataset = TensorDataset(x_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size= 16, shuffle= True)
test_loader = DataLoader(test_dataset, batch_size= 16, shuffle= True)

# Creating model
input_size = x_train.shape[1]
hidden_size = 16
output_size = len(set(y))

model = MLP(input_size, hidden_size, output_size)
print(model)

# Defining loss function and optimizer
# Loss function
criterion = nn.CrossEntropyLoss()
# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr= 0.01)
# optimizer = torch.optim.SGD(model.parameters(), lr= 0.1, momentum= 0.9)

# Training loop
num_epoch = 40

for epoch in range(num_epoch):
    model.train()
    runing_loss = 0.0
    
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        runing_loss += loss.item()
        
    print(f'Epoch {epoch+1}/{num_epoch}, Loss: {runing_loss/len(train_loader):.4f}')

# Model accuracy
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        outputs = model(x_batch)
        _, predict = torch.max(outputs, 1)
        total += y_batch.size(0)
        correct += (predict == y_batch).sum().item()
    
    acc = 100 * correct / total
    print(f"Accuracy on test data: {acc:.2f}")
    
plot_decision_boundary(model, x_train_tensor, y_train_tensor)