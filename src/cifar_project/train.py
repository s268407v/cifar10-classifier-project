from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cifar_project.model import CifarCNN, calculate_accuracy


def create_data_loaders(
    data_dir: Path, batch_size: int = 4
) -> tuple[DataLoader, DataLoader]:
    """Download CIFAR-10 and create training and test data loaders."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train_data = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_data = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )
    return (
        DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0),
    )


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch and return average batch loss."""
    model.train()
    total_loss = 0.0
    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_function(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if len(data_loader) == 0:
        raise ValueError("data_loader must not be empty")
    return total_loss / len(data_loader)


def evaluate(
    model: nn.Module, data_loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    """Evaluate the model and return average loss and accuracy."""
    model.eval()
    loss_function = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_predictions: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images)
            total_loss += loss_function(predictions, labels).item()
            all_predictions.append(predictions)
            all_labels.append(labels)

    if not all_labels:
        raise ValueError("data_loader must not be empty")

    predictions = torch.cat(all_predictions)
    labels = torch.cat(all_labels)
    return total_loss / len(data_loader), calculate_accuracy(predictions, labels)


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = create_data_loaders(Path("data"))
    model = CifarCNN().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    for epoch in range(2):
        train_loss = train_one_epoch(
            model, train_loader, loss_function, optimizer, device
        )
        test_loss, accuracy = evaluate(model, test_loader, device)
        print(
            f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, "
            f"test_loss={test_loss:.4f}, accuracy={accuracy:.3f}"
        )

    output_dir = Path("models")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "cifar10_cnn.pth")


if __name__ == "__main__":
    main()
