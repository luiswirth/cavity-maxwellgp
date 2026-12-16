# cavity-maxwellgp

The Maxwell Gaussian process in the interior PEC cavity: a thin layer over
[maxwellgp](https://github.com/luiswirth/maxwellgp) that owns the cavity physics
(the dipole fields, the boundary data) and computes the dipole reaction operator
`T` with its receiver standard deviations, and field slices.

Each of the `N_s` plane-wave directions carries the quadrature weight `1/N_s` of
the uniform probability measure on the sphere, so every `N_s` approximates the
same prior. The data are exact, so the noise variance is only regularization,
fixed at `e^-29`, the smallest that keeps the Cholesky factorization stable over
the whole grid.

```bash
uv run epgp-operator sweep --config res/config_ellipse.txt --outdir out/sweep/ellipse
uv run epgp-operator field --config res/config_ellipse.txt --source 0 0 1 --pol 1 0 0 --out out/field/ellipse/field.npz
```

- `sweep` computes `T` over the (`N_s`, `N_b`) grid at every noise level into
  `sweep.npz`, nan where the factorization fails.
- `field` evaluates the posterior mean and standard deviation of the field of one
  dipole on the slice y = 0 into `field.npz`.

The paper's runs are made by `cavity-benchmark`'s `reproduce.sh`. To develop
against a local `maxwellgp` checkout, see the override note in `pyproject.toml`.
