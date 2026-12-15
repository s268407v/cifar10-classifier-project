import pytest
import torch

from cifar_project.model import CifarCNN, calculate_accuracy


def test_model_output_shape() -> None:
    model = CifarCNN(num_classes=10)
    images = torch.randn(4, 3, 32, 32)
    assert model(images).shape == (4, 10)


def test_model_accepts_single_image() -> None:
    model = CifarCNN()
    assert model(torch.randn(1, 3, 32, 32)).shape == (1, 10)


def test_calculate_accuracy() -> None:
    predictions = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1], [0.2, 0.3, 0.5]])
    labels = torch.tensor([1, 0, 1])
    assert calculate_accuracy(predictions, labels) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("predictions", "labels"),
    [
        (torch.randn(2, 3), torch.tensor([1])),
        (torch.randn(2, 3), torch.tensor([[1], [2]])),
        (torch.randn(2, 3, 1), torch.tensor([1, 2])),
        (torch.randn(0, 3), torch.tensor([], dtype=torch.long)),
    ],
)
def test_calculate_accuracy_rejects_invalid_inputs(
    predictions: torch.Tensor, labels: torch.Tensor
) -> None:
    with pytest.raises(ValueError):
        calculate_accuracy(predictions, labels)
