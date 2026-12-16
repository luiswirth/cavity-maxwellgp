import argparse
import os
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from maxwellgp import Gaussian, PlaneWaves, electric, tangential
from maxwellgp.utils import fibonacci_sphere

from .analytic import incident_field_batch

jax.config.update("jax_enable_x64", True)

# The data are exact, so the noise variance is only regularization: the smallest
# that keeps the Cholesky factorization stable over the whole (N_s, N_b) grid.
# e^-30 fails at N_s = 1024, N_b = 8192 (see the `sweep` mode).
LOG_NOISE = -29.0

# Dense where the error still falls with N_s, coarser on the floor.
GRID_NS = tuple(range(16, 513, 16)) + tuple(range(576, 1025, 64))
GRID_NB = (256, 512, 1024, 2048, 4096, 8192)


@dataclass
class GPConfig:
    n_boundary: int = 1200
    log_noise: float = LOG_NOISE
    opt_noise: bool = False
    opt_steps: int = 200

    @classmethod
    def from_args(cls, args):
        return cls(args.n_boundary, args.log_noise, args.opt_noise, args.opt_steps)


def load_config(path):
    with open(path) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    k, a, b, c, _n = lines[0].split()
    n = int(_n)
    semiaxes = np.array([float(a), float(b), float(c)])
    data = np.array([[float(v) for v in ln.split()] for ln in lines[1:]])
    assert len(data) == n, f"config declares N={n} but has {len(data)} rows"
    return float(k), semiaxes, data[:, 0:3], data[:, 3:6], data[:, 6:9]


def quadrature_prior(n_spectral, k):
    """The plane waves of a Fibonacci lattice and the prior of unit amplitude on them.

    Each of the N_s directions carries weight 1/N_s, the equal-weight quadrature of the
    uniform probability measure on the sphere, so the discrete prior approximates one
    fixed prior whatever N_s.
    """
    pw = PlaneWaves.fibonacci(n_spectral, k)
    return pw, Gaussian.prior(jnp.full(pw.n_features, 1.0 / n_spectral))


def boundary_collocation(semiaxes, n):
    u = np.asarray(fibonacci_sphere(n))
    points = u * semiaxes
    normals = points / semiaxes**2
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    return points, normals


def tangential_trace(Ei, normals):
    En = np.sum(Ei * normals, axis=1, keepdims=True)
    return -(Ei - En * normals)


def boundary_features(pw, points, normals):
    """The tangential traces of E at the boundary points, (F, N_b, 3)."""
    return tangential(electric(pw.points(jnp.asarray(points))), jnp.asarray(normals))


def optimize_log_noise(prior, log_noise0, Phi, Y, steps, lr=0.05):
    ln = jnp.asarray(log_noise0)
    opt = optax.adam(lr)
    state = opt.init(ln)

    def loss_of(ln):
        return -prior.log_marginal_likelihood(Phi, Y, jnp.exp(ln))

    @jax.jit
    def step(ln, state):
        loss, g = jax.value_and_grad(loss_of)(ln)
        updates, state = opt.update(g, state)
        ln = jnp.clip(optax.apply_updates(ln, updates), -12.0, 0.0)
        return ln, state, loss

    loss = loss_of(ln)
    for _ in range(steps):
        ln, state, loss = step(ln, state)
    return float(ln), float(loss)


def fit(cfg, semiaxes, k, Y, n_spectral):
    """The plane waves, the prior, the posterior given the boundary data Y and the log noise."""
    bnd_points, bnd_normals = boundary_collocation(semiaxes, cfg.n_boundary)
    pw, prior = quadrature_prior(n_spectral, k)
    Phi = boundary_features(pw, bnd_points, bnd_normals)
    log_noise = cfg.log_noise
    if cfg.opt_noise:
        log_noise, _ = optimize_log_noise(prior, log_noise, Phi, Y, cfg.opt_steps)
        print(f"tuned log_noise = {log_noise:.4f} (eps={np.exp(log_noise):.3e})")
    return pw, prior, prior.condition(Phi, Y, np.exp(log_noise)), Phi, log_noise


def dipoles(points, e1, e2):
    """The (point, normal, moment) of each dipole: two tangential moments per point."""
    configs = []
    for i in range(len(points)):
        n = points[i] / np.linalg.norm(points[i])
        configs.append((points[i], n, e1[i]))
        configs.append((points[i], n, e2[i]))
    return configs


def boundary_data(semiaxes, k, n_boundary, configs):
    """The data at the boundary points, (N_b, 3, J), one column per transmitting dipole."""
    bnd_points, bnd_normals = boundary_collocation(semiaxes, n_boundary)
    cols = [tangential_trace(incident_field_batch(bnd_points, z, k, p), bnd_normals)
            for z, _, p in configs]
    return jnp.asarray(np.stack(cols, axis=-1))


def receiver_features(pw, configs):
    """The Dirac currents of the receiving dipoles, E at each point paired with its moment."""
    X = jnp.asarray(np.stack([x for x, _, _ in configs]))
    Q = jnp.asarray(np.stack([q for _, _, q in configs]))
    return jnp.einsum("fic,ic->fi", electric(pw.points(X)), Q)


def assemble_operator(cfg, semiaxes, k, points, e1, e2, n_spectral):
    configs = dipoles(points, e1, e2)
    Y = boundary_data(semiaxes, k, cfg.n_boundary, configs)

    pw, prior, post, Phi, log_noise = fit(cfg, semiaxes, k, Y, n_spectral)

    Psi = receiver_features(pw, configs)
    T = np.asarray(post.mean(Psi))
    Sigma = np.asarray(post.cov(Psi))
    nlml = -float(prior.log_marginal_likelihood(Phi, Y, np.exp(log_noise)))
    return T, Sigma, nlml, post, log_noise


def run_operator(args):
    # secs and mem are captured by /usr/bin/time in the run harness, not here.
    ns, nb = args.n_spectral, args.n_boundary
    k, semiaxes, points, e1, e2 = load_config(args.config)
    cfg = GPConfig.from_args(args)
    T, Sigma, nlml, post, log_noise = assemble_operator(cfg, semiaxes, k, points, e1, e2, ns)

    # A non-finite factor is a failed Cholesky: the solve is recorded, as nan.
    ok = bool(np.all(np.isfinite(np.asarray(post.chol))))
    cond = float(np.linalg.cond(np.asarray(post.precision))) if ok else float("nan")
    recip = np.linalg.norm(T - T.T) / np.linalg.norm(T)
    std = np.sqrt(np.clip(np.real(np.diag(Sigma)), 0.0, None))
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, f"T_ns{ns}_nb{nb}.npy")
    np.save(out, T)
    np.save(os.path.join(args.outdir, f"Sigma_ns{ns}_nb{nb}.npy"), Sigma)
    print(f"dofs={2 * ns}")
    print(f"cond={cond:.6e}")
    print(f"recip={recip:.3e}")
    print(f"mean_std={std.mean():.6e}")
    print(f"log_noise={float(log_noise):.6f}")
    print(f"nlml={nlml:.6e}")
    print(f"wrote {out}")


def run_field(args):
    k, semiaxes, *_ = load_config(args.config)
    a, b, c = semiaxes
    z = np.array(args.source, dtype=float)
    p = np.array(args.pol, dtype=float)

    cfg = GPConfig.from_args(args)
    bnd_points, bnd_normals = boundary_collocation(semiaxes, cfg.n_boundary)
    y = jnp.asarray(tangential_trace(incident_field_batch(bnd_points, z, k, p), bnd_normals))

    pw, _, post, _, _ = fit(cfg, semiaxes, k, y, args.n_spectral)

    xs = np.linspace(-1.05 * a, 1.05 * a, args.ngrid)
    zs = np.linspace(-1.05 * c, 1.05 * c, args.ngrid)
    XX, ZZ = np.meshgrid(xs, zs)
    pts = np.stack([XX.ravel(), np.zeros(XX.size), ZZ.ravel()], axis=1)

    mean_chunks, var_chunks = [], []
    for i in range(0, len(pts), args.batch):
        P = pw.points(jnp.asarray(pts[i : i + args.batch]))
        mean_chunks.append(np.asarray(post.mean(P)))
        var_chunks.append(np.asarray(post.var(P)))
    field6 = np.concatenate(mean_chunks)
    var6 = np.concatenate(var_chunks)
    Escat = field6[:, :3]
    Escat_std = np.sqrt(var6[:, :3])
    Einc = incident_field_batch(pts, z, k, p)
    Etot = Einc + Escat

    inside = (pts[:, 0] ** 2 / a**2 + pts[:, 1] ** 2 / b**2 + pts[:, 2] ** 2 / c**2) <= 1.0
    ng = args.ngrid
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(
        args.out,
        xs=xs, zs=zs,
        Escat=Escat.reshape(ng, ng, 3),
        Escat_std=Escat_std.reshape(ng, ng, 3),
        Einc=Einc.reshape(ng, ng, 3),
        Etot=Etot.reshape(ng, ng, 3),
        mask=inside.reshape(ng, ng),
        semiaxes=semiaxes, source=z, pol=p, k=k,
    )
    print(f"wrote {args.out}  (slice {ng}x{ng}, source={z.tolist()}, pol={p.tolist()})")


def run_sweep(args):
    """Reaction operator over the (N_s, N_b) grid at every log noise, one Gram matrix per run.

    The posterior is the one `Gaussian.condition` forms, written in its information form
    directly, so that Phi Phi^H and Phi Y are computed once per (N_s, N_b) and reused for
    every noise level. A failed Cholesky is recorded as nan.

    `quad_tangential` is the data term y^H C^-1 y of the complex marginal likelihood of the
    tangential data of all transmitters, C = K + sigma^2 I, which gives the maximum-likelihood
    amplitude of the prior at a fixed ratio sigma^2 / amplitude. It is formed as the minimum
    of the posterior objective, |y - Phi^H mu|^2 / sigma^2 + mu^H W^-1 mu, a sum of positive
    terms that does not cancel when sigma is far below the data (as in
    `Gaussian.log_marginal_likelihood`); the normal component of the data, zero up to
    rounding, is left out.
    """
    k, semiaxes, points, e1, e2 = load_config(args.config)
    configs = dipoles(args.radius * points, e1, e2)
    ns_all, nb_all = np.array(args.ns), np.array(args.nb)
    ln_all = np.arange(args.ln_max, args.ln_min - 0.5, -args.ln_step, dtype=float)
    n = len(configs)
    shape = (len(nb_all), len(ns_all), len(ln_all))
    T = np.full(shape + (n, n), np.nan, dtype=complex)
    std = np.full(shape + (n,), np.nan)
    gram_eig = np.full((len(nb_all), len(ns_all), 2), np.nan)
    quad_t = np.full(shape, np.nan)
    for a, nb in enumerate(nb_all):
        bnd_points, bnd_normals = boundary_collocation(semiaxes, int(nb))
        Y = boundary_data(semiaxes, k, int(nb), configs)
        Yn = np.einsum("ipj,ip->ij", np.asarray(Y), bnd_normals)
        Yf = Y.reshape(3 * int(nb), n)
        for b, ns in enumerate(ns_all):
            pw, prior = quadrature_prior(int(ns), k)
            P = boundary_features(pw, bnd_points, bnd_normals).reshape(pw.n_features, -1)
            G, PY = P @ P.conj().T, P @ Yf
            Psi = receiver_features(pw, configs)
            lam = np.linalg.eigvalsh(np.asarray(G))
            gram_eig[a, b] = lam[0], lam[-1]
            for c, ln in enumerate(ln_all):
                s2 = float(np.exp(ln))
                post = Gaussian(prior.precision + G / s2, PY / s2)
                if not bool(jnp.all(jnp.isfinite(post.chol))):
                    continue
                mu = post.weights_mean
                T[a, b, c] = np.asarray(post.mean(Psi))
                std[a, b, c] = np.sqrt(np.asarray(post.var(Psi)))
                r = Yf - P.conj().T @ mu
                quad_t[a, b, c] = ((float(jnp.vdot(r, r).real) - float(np.sum(np.abs(Yn) ** 2))) / s2
                                   + float(jnp.vdot(mu, prior.precision @ mu).real))
            print(f"nb={nb} ns={ns} ok={int(np.sum(np.isfinite(T[a, b, :, 0, 0])))}/{len(ln_all)}",
                  flush=True)
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "sweep.npz")
    np.savez(out, n_spectral=ns_all, n_boundary=nb_all, log_noise=ln_all, T=T, std=std,
             gram_eig=gram_eig, quad_tangential=quad_t, prior_precision=ns_all.astype(float),
             jitter=0.0, radius=args.radius)
    print(f"wrote {out}")


def _interior_points(semiaxes, n_per_shell, shells=(0.4, 0.7)):
    pts = [np.asarray(fibonacci_sphere(n_per_shell)) * semiaxes * s for s in shells]
    return np.concatenate(pts, axis=0)


def run_ksweep(args):
    """Betcke-Trefethen subspace angle method for PEC cavity resonance detection.

    At each k, orthonormalize [boundary_trace; interior_field] and compute
    sigma_min of the boundary block. This dips to ~0 at cavity resonances
    without confounding basis overcompleteness with physical resonances.
    """
    _, semiaxes, *_ = load_config(args.config)
    R = float(np.max(semiaxes))
    ks = np.linspace(args.kmin, args.kmax, args.nk)
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "ksweep.csv")
    with open(out, "w") as f:
        f.write("k,sigma_min\n")
        for k in ks:
            n_spec = int(min(args.nmax, max(args.nmin, round(args.alpha * (k * R) ** 2))))
            n_b = int(max(250, round(args.oversample * 2 * n_spec / 3)))
            n_i = max(40, n_spec // 4)
            bnd_points, bnd_normals = boundary_collocation(semiaxes, n_b)
            pw = PlaneWaves.fibonacci(n_spec, float(k))
            Ab = np.asarray(boundary_features(pw, bnd_points, bnd_normals)).reshape(pw.n_features, -1).T
            Ai = np.asarray(pw.points(jnp.asarray(_interior_points(semiaxes, n_i)))).reshape(pw.n_features, -1).T
            M = np.vstack([Ab, Ai])
            Q, _ = np.linalg.qr(M, mode="reduced")
            Qb = Q[: Ab.shape[0], :]
            s = float(np.linalg.svd(Qb, compute_uv=False).min())
            f.write(f"{k:.6f},{s:.6e}\n")
            print(f"k={k:.4f} n_spec={n_spec:>4} sigma_min={s:.6e}")
    print(f"wrote {out}")


def add_common(sp):
    sp.add_argument("--config", default="res/config_ellipse.txt")
    sp.add_argument("--n-spectral", type=int, default=256)
    sp.add_argument("--n-boundary", type=int, default=1200)
    sp.add_argument("--log-noise", type=float, default=LOG_NOISE)
    sp.add_argument("--opt-noise", action=argparse.BooleanOptionalAction, default=False)
    sp.add_argument("--opt-steps", type=int, default=200)


def main():
    ap = argparse.ArgumentParser(description="Maxwell-GP PEC ellipsoidal cavity")
    sub = ap.add_subparsers(dest="cmd", required=True)

    op = sub.add_parser("operator", help="assemble the dipole reaction operator T")
    add_common(op)
    op.add_argument("--outdir", default="out/ellipse")
    op.set_defaults(func=run_operator)

    fld = sub.add_parser("field", help="evaluate the field on a slice for one dipole")
    add_common(fld)
    fld.add_argument("--source", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    fld.add_argument("--pol", type=float, nargs=3, required=True, metavar=("PX", "PY", "PZ"))
    fld.add_argument("--ngrid", type=int, default=400)
    fld.add_argument("--batch", type=int, default=4000)
    fld.add_argument("--out", default="out/ellipse/field.npz")
    fld.set_defaults(func=run_field)

    sw = sub.add_parser("sweep", help="reaction operator over the (N_s, N_b) grid at every noise level")
    sw.add_argument("--config", default="res/config_ellipse.txt")
    sw.add_argument("--ns", type=int, nargs="+", default=list(GRID_NS))
    sw.add_argument("--nb", type=int, nargs="+", default=list(GRID_NB))
    sw.add_argument("--ln-max", type=float, default=-6.0)
    sw.add_argument("--ln-min", type=float, default=-36.0)
    sw.add_argument("--ln-step", type=float, default=1.0)
    sw.add_argument("--radius", type=float, default=1.0,
                    help="radius of the dipole sphere, 1 in the benchmark")
    sw.add_argument("--outdir", default="out/sweep/ellipse")
    sw.set_defaults(func=run_sweep)

    ks = sub.add_parser("ksweep", help="sweep wavenumber, record minimum subspace angle")
    ks.add_argument("--config", default="res/config_ellipse.txt")
    ks.add_argument("--kmin", type=float, default=0.25)
    ks.add_argument("--kmax", type=float, default=4.0)
    ks.add_argument("--nk", type=int, default=200)
    ks.add_argument("--alpha", type=float, default=1.2,
                    help="n_spectral ~ alpha*(k*R)^2")
    ks.add_argument("--nmin", type=int, default=40)
    ks.add_argument("--nmax", type=int, default=600)
    ks.add_argument("--oversample", type=float, default=3.5,
                    help="n_boundary = oversample * 2*n_spectral/3")
    ks.add_argument("--outdir", default="out/ksweep/ellipse")
    ks.set_defaults(func=run_ksweep)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
