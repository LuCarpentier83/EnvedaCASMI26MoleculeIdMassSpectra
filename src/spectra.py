"""Spectrum utilities: neutral mass, cleaning, and cosine similarity."""
import numpy as np

PROTON = 1.007276
H2O = 18.010565
ADDUCT_DELTA = {
    "[M+H]+": +PROTON,
    "[M+NH4]+": +18.033823,
    "[M-H2O+H]+": PROTON - H2O,
    "[M-2H2O+H]+": PROTON - 2 * H2O,
    "[M+Na]+": +22.989218,
    "[M+K]+": +38.963158,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -PROTON - H2O,
    "[M+CH2O2-H]-": +44.998201,
    "[M+Cl]-": +34.969402,
}
TEST_ADDUCTS = list(ADDUCT_DELTA)


def neutral_mass(precursor_mz, adduct):
    """M = m/z - delta(adduct). Works on scalars or pandas Series."""
    if hasattr(adduct, "map"):
        return precursor_mz - adduct.map(ADDUCT_DELTA)
    return precursor_mz - ADDUCT_DELTA[adduct]


def clean_spectrum(mzs, intensities, precursor_mz, min_rel=0.01, max_peaks=100, power=0.5):
    """Return (mz, weight) ready for cosine similarity.

    1. drop peaks above precursor + 2 Da (cannot be fragments of this ion)
    2. drop peaks below `min_rel` of the base peak (mostly noise)
    3. keep the `max_peaks` most intense
    4. intensity ** power (0.5 = square root) so big peaks do not dominate
    5. L2-normalize, so the cosine is just a dot product
    """
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    keep = mz <= precursor_mz + 2.0
    mz, it = mz[keep], it[keep]
    if it.size == 0:
        return mz, it
    keep = it >= min_rel * it.max()
    mz, it = mz[keep], it[keep]
    if it.size > max_peaks:
        top = np.argpartition(-it, max_peaks)[:max_peaks]
        mz, it = mz[top], it[top]
    order = np.argsort(mz)
    mz, it = mz[order], it[order] ** power
    norm = np.linalg.norm(it)
    return mz, (it / norm if norm > 0 else it)


def cosine_greedy(mz_a, w_a, mz_b, w_b, tol=0.01, return_matches=False):
    """Cosine similarity with greedy peak matching.

    Two peaks match when their m/z differ by <= tol. Each peak is used at most once;
    the highest-product pairs are taken first. Inputs must be L2-normalized (see
    clean_spectrum), so the score is the sum of matched products, in [0, 1].
    With return_matches=True, returns (score, number of matched peak pairs).
    """
    score, n = 0.0, 0
    if mz_a.size and mz_b.size:
        i, j = np.nonzero(np.abs(mz_a[:, None] - mz_b[None, :]) <= tol)
        if i.size:
            prod = w_a[i] * w_b[j]
            used_a = np.zeros(mz_a.size, bool)
            used_b = np.zeros(mz_b.size, bool)
            for k in np.argsort(-prod):
                if not used_a[i[k]] and not used_b[j[k]]:
                    used_a[i[k]] = used_b[j[k]] = True
                    score += prod[k]
                    n += 1
    return (float(score), n) if return_matches else float(score)
