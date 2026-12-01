"""Tests for module Circle Wasserstein solver"""

# Author: Clément Bonet <clement.bonet.mapp@polytechnique.edu>
#
# License: MIT License

import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

import ot


def test_wasserstein_1d_circle():
    # test binary_search_circle and wasserstein_circle give similar results as emd
    n = 20
    m = 30
    rng = np.random.RandomState(0)
    u = rng.rand(
        n,
    )
    v = rng.rand(
        m,
    )

    w_u = rng.uniform(0.0, 1.0, n)
    w_u = w_u / w_u.sum()

    w_v = rng.uniform(0.0, 1.0, m)
    w_v = w_v / w_v.sum()

    M1 = np.minimum(np.abs(u[:, None] - v[None]), 1 - np.abs(u[:, None] - v[None]))

    wass1 = ot.emd2(w_u, w_v, M1)

    wass1_bsc = ot.binary_search_circle(u, v, w_u, w_v, p=1)
    w1_circle = ot.wasserstein_circle(u, v, w_u, w_v, p=1)

    M2 = M1**2
    wass2 = ot.emd2(w_u, w_v, M2)
    wass2_bsc = ot.binary_search_circle(u, v, w_u, w_v, p=2)
    w2_circle = ot.wasserstein_circle(u, v, w_u, w_v, p=2)

    # check loss is similar
    np.testing.assert_allclose(wass1, wass1_bsc)
    np.testing.assert_allclose(wass1, w1_circle, rtol=1e-2)
    np.testing.assert_allclose(wass2, wass2_bsc)
    np.testing.assert_allclose(wass2, w2_circle)


@pytest.skip_backend("tf")
def test_wasserstein1d_circle_devices(nx):
    rng = np.random.RandomState(0)

    n = 10
    x = np.linspace(0, 1, n)
    rho_u = np.abs(rng.randn(n))
    rho_u /= rho_u.sum()
    rho_v = np.abs(rng.randn(n))
    rho_v /= rho_v.sum()

    for tp in nx.__type_list__:
        # print(nx.dtype_device(tp))

        xb, rho_ub, rho_vb = nx.from_numpy(x, rho_u, rho_v, type_as=tp)

        w1 = ot.wasserstein_circle(xb, xb, rho_ub, rho_vb, p=1)
        w2_bsc = ot.wasserstein_circle(xb, xb, rho_ub, rho_vb, p=2)

        nx.assert_same_dtype_device(xb, w1)
        nx.assert_same_dtype_device(xb, w2_bsc)


def test_wasserstein_1d_unif_circle():
    # test semidiscrete_wasserstein2_unif_circle versus wasserstein_circle
    n = 20
    m = 1000

    rng = np.random.RandomState(0)
    u = rng.rand(
        n,
    )
    v = rng.rand(
        m,
    )

    # w_u = rng.uniform(0., 1., n)
    # w_u = w_u / w_u.sum()

    w_u = ot.utils.unif(n)
    w_v = ot.utils.unif(m)

    M1 = np.minimum(np.abs(u[:, None] - v[None]), 1 - np.abs(u[:, None] - v[None]))
    wass2 = ot.emd2(w_u, w_v, M1**2)

    wass2_circle = ot.wasserstein_circle(u, v, w_u, w_v, p=2, eps=1e-15)
    wass2_unif_circle = ot.semidiscrete_wasserstein2_unif_circle(u, w_u)

    # check loss is similar
    np.testing.assert_allclose(wass2, wass2_unif_circle, atol=1e-2)
    np.testing.assert_allclose(wass2_circle, wass2_unif_circle, atol=1e-2)


@pytest.mark.parametrize("shift", [0.0, 0.3])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("permute", [False, True])
def test_semidiscrete_unif_circle_weighted_invariance(nx, shift, batched, permute):
    u = np.array([0.1, 0.4, 0.8])
    weights = np.array([0.2, 0.3, 0.5])
    reference = ot.semidiscrete_wasserstein2_unif_circle(u, weights)

    if permute:
        order = [2, 0, 1]
        u, weights = u[order], weights[order]
    u = (u + shift) % 1
    if batched:
        u = np.column_stack((u, (u + 0.2) % 1))
        weights = np.column_stack((weights, weights))

    for tp in nx.__type_list__:
        ub, wb = nx.from_numpy(u, weights, type_as=tp)
        result = ot.semidiscrete_wasserstein2_unif_circle(ub, wb)
        np.testing.assert_allclose(
            nx.to_numpy(result),
            np.repeat(reference, 2 if batched else 1),
            atol=1e-6,
        )
        nx.assert_same_dtype_device(ub, result)


def test_wasserstein1d_unif_circle_devices(nx):
    rng = np.random.RandomState(0)

    n = 10
    x = np.linspace(0, 1, n)
    rho_u = np.abs(rng.randn(n))
    rho_u /= rho_u.sum()

    for tp in nx.__type_list__:
        # print(nx.dtype_device(tp))

        xb, rho_ub = nx.from_numpy(x, rho_u, type_as=tp)

        w2 = ot.semidiscrete_wasserstein2_unif_circle(xb, rho_ub)

        nx.assert_same_dtype_device(xb, w2)


def test_binary_search_circle_log():
    n = 20
    m = 30
    rng = np.random.RandomState(0)
    u = rng.rand(
        n,
    )
    v = rng.rand(
        m,
    )

    wass2_bsc, log = ot.binary_search_circle(u, v, p=2, log=True)
    optimal_thetas = log["optimal_theta"]

    assert optimal_thetas.shape[0] == 1


def test_wasserstein_circle_bad_shape():
    n = 20
    m = 30
    rng = np.random.RandomState(0)
    u = rng.rand(n, 2)
    v = rng.rand(m, 1)

    with pytest.raises(ValueError):
        _ = ot.wasserstein_circle(u, v, p=2)

    with pytest.raises(ValueError):
        _ = ot.wasserstein_circle(u, v, p=1)


@pytest.skip_backend("tf")
def test_linear_circular_ot_devices(nx):
    rng = np.random.RandomState(0)

    n = 10
    x = np.linspace(0, 1, n)
    rho_u = np.abs(rng.randn(n))
    rho_u /= rho_u.sum()
    rho_v = np.abs(rng.randn(n))
    rho_v /= rho_v.sum()

    for tp in nx.__type_list__:
        print(nx.dtype_device(tp))

        xb, rho_ub, rho_vb = nx.from_numpy(x, rho_u, rho_v, type_as=tp)

        lcot = ot.linear_circular_ot(xb, xb, rho_ub, rho_vb)

        nx.assert_same_dtype_device(xb, lcot)


def test_linear_circular_ot_bad_shape():
    n = 20
    m = 30
    rng = np.random.RandomState(0)
    u = rng.rand(n, 2)
    v = rng.rand(m, 1)

    with pytest.raises(ValueError):
        _ = ot.linear_circular_ot(u, v)


def test_linear_circular_ot_same_dist():
    n = 20
    rng = np.random.RandomState(0)
    u = rng.rand(n)

    lcot = ot.linear_circular_ot(u, u)
    np.testing.assert_almost_equal(lcot, 0.0)


def test_linear_circular_ot_different_dist():
    n = 20
    m = 30
    rng = np.random.RandomState(0)
    u = rng.rand(n)
    v = rng.rand(m)

    lcot = ot.linear_circular_ot(u, v)
    assert lcot > 0.0


def test_linear_circular_embedding_shape():
    n = 20
    rng = np.random.RandomState(0)
    u = rng.rand(n, 2)

    ts = np.linspace(0, 1, 101)[:-1]

    emb = ot.lp.solver_circle.linear_circular_embedding(ts, u)
    assert emb.shape == (100, 2)

    emb = ot.lp.solver_circle.linear_circular_embedding(ts, u[:, 0])
    assert emb.shape == (100, 1)


def test_linear_circular_ot_unif_circle():
    n = 20
    m = 1000

    rng = np.random.RandomState(0)
    u = rng.rand(
        n,
    )
    v = rng.rand(
        m,
    )

    lcot = ot.linear_circular_ot(u, v)
    lcot_unif = ot.linear_circular_ot(u)

    # check loss is similar
    np.testing.assert_allclose(lcot, lcot_unif, atol=1e-2)


def _case():
    x = np.array(
        [
            0.16941984065866045, 0.1836324134419436, 0.44653045879629283,
            0.4820980124097798, 0.4917087310586765, 0.8126037842950916,
            0.8510944169432116, 0.9797740750713527,
        ]
    )
    y = np.array(
        [
            0.27379110343532287, 0.3658703056370922, 0.471481879564172,
            0.4991513312359799, 0.634675836166241, 0.7040614541610074,
            0.8349212395014908,
        ]
    )
    a = np.array(
        [
            0.11527813452574018, 0.13388447349681654, 0.1598842189785102,
            0.06981890027127201, 0.16354173746775985, 0.1749747944285811,
            0.037675572756166016, 0.14494216807515392,
        ]
    )
    b = np.array(
        [
            0.043465847478736226, 0.07830347135588803, 0.15577476895197248,
            0.058202097877683455, 0.2908482240722164, 0.2924309055386121,
            0.08097468472489115,
        ]
    )
    return x, y, a, b


def test_tiny_negative_theta_is_continuous():
    x, y, a, b = _case()
    uc = np.cumsum(a)[None, :]
    vc = np.cumsum(b)[None, :]
    assert uc[0, -1] < 1.0 and vc[0, -1] < 1.0  # float accumulation in this case
    theta0 = np.zeros((1, len(y)))
    theta_neg = np.full((1, len(y)), -1e-16)
    c0 = ot.lp.solver_circle.ot_cost_on_circle(theta0, x[None, :], y[None, :], uc, vc, 2)[0]
    cneg = ot.lp.solver_circle.ot_cost_on_circle(theta_neg, x[None, :], y[None, :], uc, vc, 2)[0]
    np.testing.assert_allclose(cneg, c0, atol=1e-10, rtol=1e-10)


def test_binary_search_matches_independent_optimum():
    x, y, a, b = _case()
    got = np.asarray(ot.lp.solver_circle.binary_search_circle(x, y, a, b, p=2, eps=1e-6))[0]
    M = np.minimum(np.abs(x[:, None] - y[None, :]), 1 - np.abs(x[:, None] - y[None, :]))**2
    tgt = ot.emd2(a, b, M)
    np.testing.assert_allclose(got, tgt, atol=1e-9, rtol=1e-9)


def test_batch_composition_invariance():
    """An all-negative batch must not depend on another batch's sign mask."""
    theta = -1e-17
    xA = np.array([0.0, 0.125, 0.25])
    y = np.array([0.0, 0.125, 0.25, 0.875])
    aA = np.array([2.0, 3.0, 1.0]) / 6
    bA = np.array([1.0, 1.0, 3.0, 2.0]) / 7
    xB = np.array([0.5, 0.625, 0.75])
    aB = np.ones(3) / 3
    bB = np.ones(4) / 4

    def value(x, a, b):
        X = x[None, :] if x.ndim == 1 else x
        A = a[None, :] if a.ndim == 1 else a
        B = b[None, :] if b.ndim == 1 else b
        Y = np.repeat(y[None, :], X.shape[0], axis=0)
        B = np.repeat(B, X.shape[0], axis=0) if B.shape[0] == 1 else B
        th = np.full((X.shape[0], Y.shape[1]), theta)
        c = np.asarray(ot.lp.solver_circle.ot_cost_on_circle(th, X, Y, np.cumsum(A, 1), np.cumsum(B, 1), 2))
        dp, dm = ot.lp.solver_circle.derivative_cost_on_circle(th, X, Y, np.cumsum(A, 1), np.cumsum(B, 1), 2)
        return c, dp, dm

    def at(result, index):
        cost, d_cp, d_cm = result
        return np.array([cost[index], d_cp[index, 0], d_cm[index, 0]])

    a_alone = at(value(xA, aA, bA), 0)
    a_with_b = at(value(np.stack([xA, xB]), np.stack([aA, aB]), np.stack([bA, bB])), 0)
    a_with_ba = at(value(np.stack([xB, xA]), np.stack([aB, aA]), np.stack([bB, bA])), 1)
    a_repeated = at(value(np.stack([xA, xA]), np.stack([aA, aA]), np.stack([bA, bA])), 0)
    np.testing.assert_allclose(a_with_b, a_alone, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a_with_ba, a_alone, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a_repeated, a_alone, rtol=1e-12, atol=1e-12)


def test_binary_search_circle_numitermax_warns():
    rng = np.random.RandomState(0)
    u = rng.rand(20)
    v = rng.rand(30)

    with pytest.warns(UserWarning, match="did not converge"):
        wass = ot.binary_search_circle(u, v, p=2, numItermax=3)
    assert np.isfinite(wass).all()


def test_binary_search_circle_converges_silently():
    rng = np.random.RandomState(0)
    u = rng.rand(20)
    v = rng.rand(30)

    w_u = rng.uniform(0.0, 1.0, 20)
    w_u = w_u / w_u.sum()

    w_v = rng.uniform(0.0, 1.0, 30)
    w_v = w_v / w_v.sum()

    M = np.minimum(np.abs(u[:, None] - v[None]), 1 - np.abs(u[:, None] - v[None]))**2
    tgt = ot.emd2(w_u, w_v, M)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wass2_bsc = ot.binary_search_circle(u, v, w_u, w_v, p=2)

    np.testing.assert_allclose(wass2_bsc, tgt)


def test_binary_search_circle_warn_false():
    rng = np.random.RandomState(0)
    u = rng.rand(20)
    v = rng.rand(30)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wass = ot.binary_search_circle(u, v, p=2, numItermax=3, warn=False)
    assert np.isfinite(wass).all()


def test_binary_search_circle_does_not_hang_issue_936():
    # deterministic float64 stall: with eps=1e-17 the midpoint rounds to an
    # endpoint while tp - tm > eps / L, so the binary search used to loop forever
    n = 20
    m = 30
    rng = np.random.RandomState(1)
    u = rng.rand(n)
    v = rng.rand(m)

    M = np.minimum(np.abs(u[:, None] - v[None]), 1 - np.abs(u[:, None] - v[None]))**2
    tgt = ot.emd2(ot.utils.unif(n), ot.utils.unif(m), M)

    code = textwrap.dedent(
        """
        import warnings

        import numpy as np

        import ot

        rng = np.random.RandomState(1)
        u = rng.rand(20)
        v = rng.rand(30)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            wass = ot.binary_search_circle(u, v, p=2, eps=1e-17)
        assert len(record) == 1
        assert issubclass(record[0].category, UserWarning)
        assert "did not converge" in str(record[0].message)
        print(float(np.asarray(wass).reshape(-1)[0]))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr

    np.testing.assert_allclose(float(result.stdout), tgt, atol=1e-9)


def test_binary_search_circle_does_not_hang_issue_936_float16():
    torch = pytest.importorskip("torch")

    rng = np.random.RandomState(0)
    u_np = rng.rand(20, 3)
    v_np = rng.rand(30, 3)

    u = torch.tensor(u_np, dtype=torch.float16)
    v = torch.tensor(v_np, dtype=torch.float16)

    with pytest.warns(UserWarning, match="did not converge") as record:
        wass = ot.binary_search_circle(u, v, p=2, numItermax=1000)
    assert len(record) == 1
    assert np.isfinite(np.asarray(wass)).all()

    ref = ot.binary_search_circle(
        torch.tensor(u_np, dtype=torch.float32),
        torch.tensor(v_np, dtype=torch.float32),
        p=2,
    )
    np.testing.assert_allclose(np.asarray(wass), np.asarray(ref), atol=2e-5)
