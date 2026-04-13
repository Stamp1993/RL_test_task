import numpy as np
from torch import tensor, nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.fc1 = nn.Linear(64 * 6 * 6, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 64 * 6 * 6)
        x = self.fc1(x)
        return F.log_softmax(x, dim=1)

def fit_and_predict(train_x_path: str, train_y_path: str, test_x_path: str) -> list[list[float]]:
    # Load data
    train_data = np.load(train_x_path).reshape(-1, 1, 28, 28)
    train_labels = np.load(train_y_path)
    test_data = np.load(test_x_path).reshape(-1, 1, 28, 28)

    # Convert to tensors
    train_data = tensor(train_data, dtype=torch.float32) / 255.0
    train_labels = tensor(train_labels, dtype=torch.long)
    test_data = tensor(test_data, dtype=torch.float32) / 255.0

    # Create dataset and dataloader
    train_dataset = TensorDataset(train_data, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    # Initialize model, loss function, and optimizer
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train the model
    for epoch in range(5):
        running_loss = 0.0
        for i, data in enumerate(train_loader, 0):
            inputs, labels = data

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
        print(f'Epoch {epoch + 1}, Loss: {running_loss / len(train_loader)}')

    # Evaluate the model
    model.eval()
    with torch.no_grad():
        predictions = model(test_data).numpy()
        probabilities = np.exp(predictions) / np.sum(np.exp(predictions), axis=1, keepdims=True)

    return probabilities.tolist()