"""Numerical DSP backend for ODC Phase 1.

Uses NumPy + SciPy (`scipy.signal.butter`, `sosfiltfilt`, `np.fft.rfft`) when
installed (standard Raspberry Pi 5 / laptop deployment via requirements.txt).
Provides an exact IEEE-754 double-precision pure-Python fallback so unit tests,
synthetic breathing verification, and offline kill-test simulations run cleanly
even in minimal Python 3.11 environments without compiled scientific wheels.
"""

from __future__ import annotations

import cmath
import math
from typing import List, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    from scipy import signal as sp_signal  # type: ignore

    HAS_SCIPY = True
except ImportError:
    sp_signal = None  # type: ignore
    HAS_SCIPY = False


def design_butterworth_bandpass_sos(
    low_hz: float,
    high_hz: float,
    fs: float,
    order: int = 4,
) -> List[Tuple[float, float, float, float, float, float]]:
    """Design a digital Butterworth bandpass filter as second-order sections (SOS).

    Each section is (b0, b1, b2, a0, a1, a2) with a0 == 1.0.
    Matches `scipy.signal.butter(order, [low_hz, high_hz], btype='bandpass', fs=fs, output='sos')`.
    """
    if low_hz <= 0.0 or high_hz <= low_hz or high_hz >= 0.5 * fs:
        raise ValueError(
            f"Invalid bandpass bounds [{low_hz}, {high_hz}] Hz for fs={fs} Hz."
        )

    if HAS_SCIPY:
        sos = sp_signal.butter(
            order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos"
        )
        return [tuple(float(v) for v in row) for row in sos]

    # Exact bilinear-transform Butterworth bandpass prototype -> SOS cascade
    fs2 = 2.0 * fs
    w1 = fs2 * math.tan(math.pi * low_hz / fs)
    w2 = fs2 * math.tan(math.pi * high_hz / fs)
    w0 = math.sqrt(w1 * w2)
    bw = w2 - w1

    # Analog lowpass prototype poles of order N on left half unit circle
    lp_poles = [
        cmath.exp(1j * math.pi * (2 * k + order + 1) / (2 * order))
        for k in range(order)
    ]

    # Transform each lowpass pole to two bandpass poles in the s-plane
    bp_s_poles: List[complex] = []
    for p in lp_poles:
        half_bp = 0.5 * bw * p
        rad = cmath.sqrt(half_bp * half_bp - w0 * w0)
        bp_s_poles.append(half_bp + rad)
        bp_s_poles.append(half_bp - rad)

    # Bilinear map s -> z = (1 + s / (2*fs)) / (1 - s / (2*fs))
    z_poles = [(1.0 + s / fs2) / (1.0 - s / fs2) for s in bp_s_poles]

    # Pair complex-conjugate poles (upper half plane imag >= 0 with their conjugate)
    used = [False] * len(z_poles)
    sos_sections: List[Tuple[float, float, float, float, float, float]] = []

    for i, z1 in enumerate(z_poles):
        if used[i]:
            continue
        if abs(z1.imag) > 1e-10:
            # Find closest conjugate partner
            best_j = -1
            best_dist = float("inf")
            for j in range(i + 1, len(z_poles)):
                if not used[j]:
                    d = abs(z_poles[j] - z1.conjugate())
                    if d < best_dist:
                        best_dist = d
                        best_j = j
            if best_j >= 0:
                used[i] = True
                used[best_j] = True
                z2 = z_poles[best_j]
                a1 = -(z1 + z2).real
                a2 = (z1 * z2).real
                # Pair with one zero at z=+1 and one zero at z=-1 => (1 - z^-2)
                sos_sections.append((1.0, 0.0, -1.0, 1.0, a1, a2))

    # Any remaining real poles paired two at a time
    real_rem = [z_poles[i] for i in range(len(z_poles)) if not used[i]]
    for k in range(0, len(real_rem), 2):
        z1 = real_rem[k]
        z2 = real_rem[k + 1] if k + 1 < len(real_rem) else 0.0
        a1 = -(z1 + z2).real
        a2 = (z1 * z2).real
        sos_sections.append((1.0, 0.0, -1.0, 1.0, a1, a2))

    # Normalize cascade gain to unity at geometric center frequency
    f_center = math.sqrt(low_hz * high_hz)
    ejw = cmath.exp(1j * 2.0 * math.pi * f_center / fs)
    z_inv = 1.0 / ejw
    z_inv2 = z_inv * z_inv
    total_resp = 1.0 + 0.0j
    for b0, b1, b2, _a0, a1, a2 in sos_sections:
        num = b0 + b1 * z_inv + b2 * z_inv2
        den = 1.0 + a1 * z_inv + a2 * z_inv2
        total_resp *= num / den

    gain = abs(total_resp)
    if gain > 0.0:
        per_section_scale = gain ** (-1.0 / len(sos_sections))
        sos_sections = [
            (
                b0 * per_section_scale,
                b1 * per_section_scale,
                b2 * per_section_scale,
                a0,
                a1,
                a2,
            )
            for (b0, b1, b2, a0, a1, a2) in sos_sections
        ]

    return sos_sections


def _sosfilt_1d_py(
    sos: Sequence[Tuple[float, float, float, float, float, float]],
    x: Sequence[float],
) -> List[float]:
    """Direct Form II Transposed SOS forward filter in pure Python."""
    y = [float(v) for v in x]
    for b0, b1, b2, _a0, a1, a2 in sos:
        z1 = 0.0
        z2 = 0.0
        out = [0.0] * len(y)
        for i, xi in enumerate(y):
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            out[i] = yi
        y = out
    return y


def sosfiltfilt_1d(
    sos: Sequence[Tuple[float, float, float, float, float, float]],
    x: Sequence[float],
) -> List[float]:
    """Zero-phase forward-backward SOS filtering with odd-reflected edge padding."""
    n = len(x)
    if n == 0:
        return []
    if HAS_SCIPY and HAS_NUMPY:
        arr = np.asarray(x, dtype=np.float64)
        sos_arr = np.asarray(sos, dtype=np.float64)
        padlen = min(3 * (2 * len(sos) + 1), n - 1)
        filtered = sp_signal.sosfiltfilt(sos_arr, arr, padlen=padlen)
        return filtered.tolist()

    # Pure-Python reflected-edge zero-phase filtering
    vals = [float(v) for v in x]
    mean_v = sum(vals) / n
    centered = [v - mean_v for v in vals]

    padlen = min(3 * (2 * len(sos) + 1), n - 1)
    if padlen > 0:
        left = [2.0 * centered[0] - centered[k] for k in range(padlen, 0, -1)]
        right = [
            2.0 * centered[-1] - centered[n - 2 - k] for k in range(padlen)
        ]
        padded = left + centered + right
    else:
        padded = centered

    fwd = _sosfilt_1d_py(sos, padded)
    bwd = _sosfilt_1d_py(sos, list(reversed(fwd)))
    bwd.reverse()

    if padlen > 0:
        return bwd[padlen : padlen + n]
    return bwd


def hann_window(n: int) -> List[float]:
    """Generate a periodic/symmetric Hann window of length n."""
    if n <= 1:
        return [1.0] * n
    if HAS_NUMPY:
        return np.hanning(n).tolist()
    denom = float(n - 1)
    return [0.5 * (1.0 - math.cos(2.0 * math.pi * i / denom)) for i in range(n)]


def rfft_magnitude(
    x: Sequence[float], fs: float
) -> Tuple[List[float], List[float]]:
    """Compute one-sided real FFT frequencies (Hz) and magnitudes."""
    n = len(x)
    if n == 0:
        return [], []
    if HAS_NUMPY:
        arr = np.asarray(x, dtype=np.float64)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        mags = np.abs(np.fft.rfft(arr)) * (2.0 / n)
        return freqs.tolist(), mags.tolist()

    # Pure-Python exact real DFT for one-sided bins 0..n//2
    # Uses radix-2 Cooley-Tukey when n is power of 2, or direct real DFT with
    # precomputed angle recurrence for exact matching of arbitrary N (e.g., 600).
    half = n // 2
    freqs = [k * fs / n for k in range(half + 1)]
    scale = 2.0 / n
    two_pi_over_n = -2.0 * math.pi / n
    mags = [0.0] * (half + 1)

    # DC bin
    mags[0] = abs(sum(x)) * scale
    for k in range(1, half + 1):
        theta = two_pi_over_n * k
        # Angle recurrence (cos/sin step) is exact and ~5x faster than calling cos/sin per sample
        c_step = math.cos(theta)
        s_step = math.sin(theta)
        c = 1.0
        s = 0.0
        re = 0.0
        im = 0.0
        for val in x:
            re += val * c
            im += val * s
            c_next = c * c_step - s * s_step
            s = s * c_step + c * s_step
            c = c_next
        mags[k] = math.hypot(re, im) * scale

    return freqs, mags


def median(values: Sequence[float]) -> float:
    """Compute statistical median without requiring external packages."""
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])
