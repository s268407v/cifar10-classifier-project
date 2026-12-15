import torch
from torch import Tensor, nn
import torch.nn.functional as F


class CifarCNN(nn.Module):
    """A convolutional neural network for 32x32 RGB CIFAR-10 images."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, images: Tensor) -> Tensor:
        x = self.pool(F.relu(self.conv1(images)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def calculate_accuracy(predictions: Tensor, labels: Tensor) -> float:
    """Return the fraction of correctly classified samples."""
    if predictions.ndim != 2:
        raise ValueError("predictions must have shape (batch_size, num_classes)")
    if labels.ndim != 1:
        raise ValueError("labels must have shape (batch_size,)")
    if predictions.shape[0] != labels.shape[0]:
        raise ValueError("predictions and labels must have the same batch size")
    if labels.numel() == 0:
        raise ValueError("labels must not be empty")
    return (predictions.argmax(dim=1) == labels).float().mean().item()
