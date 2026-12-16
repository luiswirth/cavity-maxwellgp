import numpy as np


def green_scalar(r, k):
    return np.exp(1j * k * r) / (4 * np.pi * r)


def green_dyadic(rv, k):
    """The dyadic Green's function at the separations rv, (..., 3) -> (..., 3, 3)."""
    r = np.linalg.norm(rv, axis=-1)[..., None, None]
    rhat = rv / r[..., 0]
    phi = green_scalar(r, k)
    transverse = k**2 + 1j * k / r - 1 / r**2
    radial = -(k**2) - 3j * k / r + 3 / r**2
    return (1j / k) * phi * (transverse * np.eye(3) + radial * rhat[..., :, None] * rhat[..., None, :])


def incident_field(x, z, k, p):
    """E at the points x, (..., 3), of a dipole of moment p at z."""
    return green_dyadic(x - z, k) @ p
