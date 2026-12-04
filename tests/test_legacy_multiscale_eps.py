"""Regression test for jeanfeydy/geomloss#100.

In ``sinkhorn_multiscale``, the loop variable used to look for the
coarse-to-fine jump overwrote ``eps``, so the final cost was computed
with the wrong regularization strength.

PyKeOps is not required: the KeOps-dependent helpers are replaced by
light torch stand-ins, and we only check which ``eps`` reaches
``sinkhorn_cost``.
"""

import torch

from geomloss._legacy import sinkhorn_samples as ss


def test_sinkhorn_multiscale_final_cost_uses_blur_eps(monkeypatch):
    x = torch.rand(20, 2, dtype=torch.float64)
    y = torch.rand(20, 2, dtype=torch.float64)
    a = torch.full((20,), 1 / 20, dtype=torch.float64)
    b = torch.full((20,), 1 / 20, dtype=torch.float64)
    p, blur = 2, 0.05

    # Fake clustering: one cluster per point, no sorting.
    def fake_clusterize(a, x, scale=None, labels=None):
        return [a, a], [x, x], [None], torch.arange(len(x))

    seen = {}

    def fake_cost(eps, *args, **kwargs):
        seen["eps"] = eps
        return torch.zeros(())

    monkeypatch.setattr(ss, "keops_lse", lambda *args, **kwargs: None)
    monkeypatch.setattr(ss, "clusterize", fake_clusterize)
    monkeypatch.setattr(ss, "sinkhorn_loop", lambda *args, **kwargs: (None,) * 4)
    monkeypatch.setattr(ss, "sinkhorn_cost", fake_cost)

    # A large cluster_scale makes the "jump" loop exit early, which
    # used to leave a stale value in `eps`.
    ss.sinkhorn_multiscale(a, x, b, y, p=p, blur=blur, cluster_scale=1.0)

    assert seen["eps"] == blur**p
