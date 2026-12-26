import pytest
import torch

from geomloss import SamplesLoss
from geomloss._legacy.sinkhorn_divergence import max_diameter


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("debias", [False, True])
def test_sinkhorn_noncontiguous_batched_samples(p, debias):
    generator = torch.Generator().manual_seed(41)
    x = torch.randn(6, 2, 3, generator=generator, dtype=torch.float64).transpose(0, 1)
    y = torch.randn(5, 2, 3, generator=generator, dtype=torch.float64).transpose(0, 1)
    x.requires_grad_()
    y.requires_grad_()
    assert not x.is_contiguous()
    assert not y.is_contiguous()

    x_dense = x.detach().contiguous().requires_grad_()
    y_dense = y.detach().contiguous().requires_grad_()
    loss = SamplesLoss("sinkhorn", p=p, blur=0.3, debias=debias, backend="tensorized")
    expected = loss(x_dense, y_dense)
    expected_grads = torch.autograd.grad(expected.sum(), (x_dense, y_dense))

    actual = loss(x, y)
    actual_grads = torch.autograd.grad(actual.sum(), (x, y))

    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_max_diameter_of_batched_samples():
    x = torch.tensor([[[0.0, 1.0], [2.0, 3.0]], [[4.0, -1.0], [3.0, 2.0]]])
    y = torch.tensor([[[1.0, 0.0]], [[5.0, 4.0]]])
    expected = torch.tensor([5.0, 5.0]).norm().item()
    assert max_diameter(x.reshape(-1, 2), y.reshape(-1, 2)) == pytest.approx(expected)
    assert max_diameter(x.transpose(0, 1), y) == pytest.approx(expected)
