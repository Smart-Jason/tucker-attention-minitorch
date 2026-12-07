"""minitorch.Adam (numpy-on-host version) should match torch.optim.Adam."""
import numpy as np
import pytest
import torch

import minitorch
from minitorch.cpu_ops import CPUTestOps


@pytest.mark.parametrize("lr", [0.02, 1e-3])
def test_adam_matches_torch(lr):
    backend = minitorch.TensorBackend(CPUTestOps)
    rng = np.random.default_rng(0)
    w0 = rng.standard_normal((5, 3)).astype(np.float32)
    x = rng.standard_normal((4, 5)).astype(np.float32)

    w = minitorch.Parameter(minitorch.tensor_from_numpy(w0, backend=backend))
    opt = minitorch.Adam([w], lr=lr)
    wt = torch.nn.Parameter(torch.tensor(w0))
    opt_t = torch.optim.Adam([wt], lr=lr, betas=(0.9, 0.999), eps=1e-8)

    xm = minitorch.tensor_from_numpy(x, backend=backend)
    xt = torch.tensor(x)
    for _ in range(5):
        opt.zero_grad()
        loss = ((xm @ w.value) ** 2).sum()
        loss.backward()
        opt.step()

        opt_t.zero_grad()
        ((xt @ wt) ** 2).sum().backward()
        opt_t.step()

    np.testing.assert_allclose(w.value.to_numpy(), wt.detach().numpy(), rtol=1e-5, atol=1e-5)
    assert w.value.requires_grad()
