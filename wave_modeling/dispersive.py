"""Spectral free-wave model for regularly sampled time series at known positions.

SI coordinates, seconds, Hz, radians/m, elevations in the caller's units.
A finite observation aperture does not give a periodic spatial domain. Fit
each temporal Fourier coefficient directly at the available sensor locations.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar

GRAVITY = 9.81


def wavenumber(frequency_hz, depth_m):
    """Positive root of the linear gravity wave dispersion relation (no current)."""
    f = np.asarray(frequency_hz, dtype=float)
    if np.any(~np.isfinite(f) | (f <= 0)) or np.isnan(depth_m) or depth_m <= 0:
        raise ValueError("Use positive finite frequencies and a positive depth or np.inf")
    k0 = (2*np.pi*f)**2/GRAVITY
    if np.isinf(depth_m):
        return k0
    def root(a):
        return brentq(lambda k: k*np.tanh(k*depth_m)-a, 0, a+1/depth_m)
    return np.array([root(a) for a in k0.ravel()]).reshape(k0.shape)


def linear_limit(f, apparent):
    if not np.isfinite(f) or f <= 0:
        raise ValueError("A resolved positive frequency is required")
    cmax = GRAVITY/(2*np.pi*f)
    valid = apparent is not None and np.isfinite(apparent) and apparent > 0
    # This tolerance is solely numerical, not an estimate of measurement noise.
    return dict(linear_deep_limit_m_s=float(cmax), limit_rtol=1.e-6,
                apparent_to_limit=float(apparent/cmax) if valid else None,
                exceeds_limit=bool(apparent > cmax*(1+1.e-6)) if valid else None)


def uniform_times(t):
    t = np.asarray(t, dtype=float)
    if (t.ndim != 1 or len(t) < 8 or not np.isfinite(t).all()
            or t[1] <= t[0] or not np.allclose(np.diff(t), t[1]-t[0], rtol=1e-7, atol=1e-10)):
        raise ValueError("At least eight equally spaced, ordered observations required")
    return float(np.mean(np.diff(t)))


@dataclass
class WaveModes:
    frequency_hz: np.ndarray
    wavevectors: np.ndarray
    coefficients: np.ndarray
    origin_s: float

    def predict(self, xy_m, times_s):
        xy, t = np.asarray(xy_m), np.asarray(times_s)
        if (t.ndim != 1 or xy.shape != (len(t), 2) or not np.isfinite(xy).all()
                or not np.isfinite(t).all()):
            raise ValueError("One finite 2D position per query time required")
        phase = (2*np.pi*(t[:, None, None]-self.origin_s)*self.frequency_hz[None, :, None]
                 - np.einsum("nd,fjd->nfj", xy, self.wavevectors))
        return np.real(np.sum(np.exp(1j*phase)*self.coefficients, axis=(1, 2)))


def fit_modes(xy_m, times_s, heights, directions, *, depth_m, band_hz=(.5, 2.5),
              ridge=.01, fixed_c_m_s=None):
    """Constrain every mode exactly, or fit a matched nondispersive control.

    Use the same time bins, directions and regularization for every control.
    No fitted DC. An external datum, when available, must be handled separately.
    """
    t, xy, y, unit = (np.asarray(a, float) for a in (times_s, xy_m, heights, directions))
    dt = uniform_times(t)
    if (xy.ndim != 2 or xy.shape[1] != 2 or y.shape != (len(t), len(xy))
            or unit.ndim != 2 or unit.shape[1] != 2 or not len(unit) or len(xy) < len(unit)
            or not all(np.isfinite(a).all() for a in (xy, y, unit))
            or not np.allclose(np.linalg.norm(unit, axis=1), 1)
            or not np.isfinite(ridge) or ridge < 0
            or not 0 < band_hz[0] <= band_hz[1] < .5/dt):
        raise ValueError("Invalid wave samples, direction, ridge or frequency band")
    f = np.fft.rfftfreq(len(t), dt)
    bins = (f >= band_hz[0]) & (f <= band_hz[1])
    f = f[bins]
    if not len(f):
        raise ValueError("Band contains no resolved Fourier bins")
    if fixed_c_m_s is None:
        k = wavenumber(f, depth_m)
    elif not np.isfinite(fixed_c_m_s) or fixed_c_m_s <= 0:
        raise ValueError("Invalid control speed")
    else:
        k = 2*np.pi*f/fixed_c_m_s
    vectors = k[:, None, None]*unit[None, :, :]
    spectrum = np.fft.rfft(y-y.mean(axis=0), axis=0)[bins]*2/len(t)
    coef = []
    for kv, target in zip(vectors, spectrum):
        A = np.exp(-1j*(xy @ kv.T))
        # A positive ridge can mask spatially indistinguishable directions.
        if np.linalg.matrix_rank(A) < len(unit):
            raise ValueError("Unresolved directions in the observation aperture")
        matrix = np.vstack((A, np.eye(len(unit))*np.sqrt(ridge*len(xy))))
        beta, _, rank, _ = np.linalg.lstsq(matrix, np.r_[target, np.zeros(len(unit))], rcond=None)
        if rank < len(unit):
            raise ValueError("Singular directional design")
        coef.append(beta)
    return WaveModes(f, vectors, np.asarray(coef), float(t[0]))


def fit_carrier(t, heights, band_hz=(.5, 2.5)):
    """Profile a common frequency using a local DC and phasor at each sensor.

    The FFT only locates the peak. Allow the continuous optimum to leave the
    band so a neighbouring out-of-band tone cannot get pinned to its edge.
    The complex phase refers to the mean time, shared by all sensors.
    """
    t, y = np.asarray(t, float), np.asarray(heights, float)
    dt = uniform_times(t)
    lo, hi = band_hz
    if (y.ndim != 2 or len(t) != len(y) or not y.shape[1] or not np.isfinite(y).all()
            or not 0 < lo < hi < .5/dt):
        raise ValueError("Invalid time series or frequency band")
    t = t - t.mean()
    yc = y - y.mean(axis=0)
    win = np.hanning(len(t))[:, None]
    nfft = max(len(t)*4, 8192)
    fq = np.fft.rfftfreq(nfft, dt)
    half_width = .5 / (len(t)*dt)
    band = np.flatnonzero((fq >= max(lo-half_width, 0.)) & (fq <= hi+half_width))
    spectrum = np.fft.rfft(yc*win, nfft, axis=0)[band]
    power = np.mean(abs(spectrum)**2, axis=1)
    if not len(power) or np.max(power) < 1.e-20:
        return None, None
    seed = fq[band[np.argmax(power)]]
    weight = np.sqrt(win)
    target = yc*weight

    def profile(f):
        phase = 2*np.pi*f*t
        design = np.column_stack((np.cos(phase), np.sin(phase), np.ones_like(t))) * weight
        beta, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if rank < 3:
            return np.inf, None
        return np.sum((target-design@beta)**2), beta

    bounds = (max(.5/np.ptp(t), seed-half_width), min(.5/dt, seed+half_width))
    if bounds[0] >= bounds[1]:
        return None, None
    fit = minimize_scalar(lambda f: profile(f)[0], bounds=bounds, method="bounded", options={"xatol": 1e-11})
    # The bounded optimizer uses a relative termination tolerance of order sqrt(eps).
    eps = 5.e-8 * max(1., hi)
    if (not fit.success or not np.isfinite(fit.fun) or not lo-eps <= fit.x <= hi+eps
            or fit.x*np.ptp(t) < 1. - eps or min(fit.x-bounds[0], bounds[1]-fit.x) <= eps):
        return None, None
    f = float(np.clip(fit.x, lo, hi))
    error, beta = profile(f)
    # A distant, out-of-band tone can still have a local sidelobe in band.
    # Compare the weighted residual against a per-sensor DC fit. Penalize
    # the two quadratures and carrier with a BIC-style rule using the Hann
    # effective sample count. Do not count correlated pixels as extra time
    # samples. This is a resolution screen, not a calibrated significance test.
    dc = (yc*win).sum(axis=0)/win.sum()
    null = float(np.sum(win*(yc-dc)**2))
    n_eff = float(win.sum()**2/np.sum(win**2))
    if beta is None or null <= 0 or error >= null*np.exp(-3*np.log(n_eff)/n_eff):
        return None, None
    return f, beta[0] - 1j*beta[1]


def grid_diagnostics(xy_m, t, heights, band_hz=(.5, 2.5)):
    """Apparent phase slope and time-domain fit. No depth or reflection inversion."""
    t, xy, y = (np.asarray(a, float) for a in (t, xy_m, heights))
    dt = uniform_times(t)
    if (xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all()
            or y.shape != (len(t), len(xy)) or not np.isfinite(y).all()
            or not 0 < band_hz[0] < band_hz[1] < .5/dt):
        raise ValueError("Invalid grid or frequency band")
    u, v = np.unique(xy[:, 0]), np.unique(xy[:, 1])
    if min(len(u), len(v)) < 2 or len(u)*len(v) != len(xy) or len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("Expected a complete two-dimensional rectangular aperture")
    order = np.lexsort((xy[:, 0], xy[:, 1]))
    yc = y-y.mean(axis=0)
    f, phasor = fit_carrier(t, y, band_hz)
    if f is None or np.any(abs(phasor) < 1.e-10):
        return dict(status="unresolved_frequency" if f is None else "unresolved_amplitude",
                    f_hz=f, apparent_m_s=None, k_rad_m=None, inversion_allowed=False,
                    apparent_to_limit=None, exceeds_limit=None, phase_rms_rad=None,
                    time_variance_fraction=None, linear_deep_limit_m_s=None)
    a = np.angle(phasor[order]).reshape(len(v), len(u))
    phase = np.unwrap(np.unwrap(a, axis=0), axis=1).ravel()
    B = np.c_[xy[order], np.ones(len(xy))]
    beta = np.linalg.lstsq(B, phase, rcond=None)[0]
    k = np.linalg.norm(beta[:2])
    c = float(2*np.pi*f/k) if k > 1e-8 else None
    D = np.c_[np.cos(2*np.pi*f*t), np.sin(2*np.pi*f*t), np.ones(len(t))]
    frac = 1-np.sum((yc-D@np.linalg.lstsq(D, yc, rcond=None)[0])**2)/np.sum(yc**2)
    limit = linear_limit(f, c)
    status = ("unresolved_gradient" if c is None else
              "exceeds_linear_limit" if limit["exceeds_limit"] else "within_limit_only")
    return dict(status=status, f_hz=f, apparent_m_s=c, k_rad_m=float(k),
                time_variance_fraction=float(frac), inversion_allowed=False,
                phase_rms_rad=float(np.mean((B@beta-phase)**2)**.5), **limit)
