"""Maximal-overlap discrete wavelet packet transform (MODWPT, Walden & Contreras Cristan 1998) computed in the
frequency domain: node (j, n) response = prod_l F_{b_l}(2^(l-1) w) with F0 = h/sqrt2 (scaling), F1 = g/sqrt2 (wavelet),
b = bits of the node's path. Circular over the whole segment (edge effects < filter length)."""
from __future__ import annotations

import numpy as np
import pywt


def responses(nfft, wavelet="db6", depth=5):
    w = pywt.Wavelet(wavelet)
    h = np.array(w.dec_lo) / np.sqrt(2); g = np.array(w.dec_hi) / np.sqrt(2)
    k = np.arange(nfft)
    out = {}
    base = {(0, 0): np.ones(nfft, complex)}
    for j in range(1, depth + 1):
        up = 2 ** (j - 1)
        Hh = np.fft.fft(h, nfft)[(k * up) % nfft]
        Hg = np.fft.fft(g, nfft)[(k * up) % nfft]
        new = {}
        for (jj, n), R in base.items():
            new[(j, 2 * n)] = R * Hh
            new[(j, 2 * n + 1)] = R * Hg
        out.update(new); base = new
    return out


def band_of(node, fs):
    """Approximate pass band (Hz) of a node: packet ordering is Gray-coded."""
    j, n = node
    gray = n ^ (n >> 1)
    # sequency order -> natural frequency order
    inv, m = 0, n
    while m:
        inv ^= m; m >>= 1
    width = fs / 2 / 2 ** j
    return inv * width, (inv + 1) * width
