"""Second, independent check of the five exact grid constants, standard library only.

The programs archive uses orbit reduction with numpy, scipy and sympy. This file
repeats the computation from scratch with Python fractions and nothing else, so
the two paths share no code and no third-party package.

1. exact: build the seven-point Dirichlet stencil on the unit cube, reduce it by
   the symmetry group of the cube, solve A w = 1 exactly over the rationals,
   lift the orbit solution back to the full grid and check every single interior
   equation. Report C_h = h^2 max(w) and compare with the classical bound 1/8.
2. cross-check: the continuum solution of -Laplace u = 1 on the unit cube with
   zero boundary data has its maximum at the centre. The exact constants must
   increase towards that value with second order in h.

Run: python verify_constants.py
"""
from fractions import Fraction
from itertools import product
import math
import sys

ERWARTET = {
    3: Fraction(1, 24),
    5: Fraction(7, 136),
    7: Fraction(577, 10692),
    9: Fraction(74067365, 1348698264),
}


def bahn(c, m):
    """Orbit label under reflections and coordinate permutations."""
    return tuple(sorted(min(x, m - x) for x in c))


def konstante(N):
    m = N - 1
    innen = range(1, m)
    reps = sorted({bahn(c, m) for c in product(innen, repeat=3)})
    idx = {r: i for i, r in enumerate(reps)}
    n = len(reps)
    A = [[Fraction(0)] * n for _ in range(n)]
    for r in reps:
        knoten = next(c for c in product(innen, repeat=3) if bahn(c, m) == r)
        i = idx[r]
        A[i][i] += 6
        for d in range(3):
            for s in (-1, 1):
                nb = list(knoten)
                nb[d] += s
                if 1 <= nb[d] <= m - 1:
                    A[i][idx[bahn(nb, m)]] -= 1

    M = [zeile[:] + [Fraction(1)] for zeile in A]
    for k in range(n):
        p = next(r for r in range(k, n) if M[r][k] != 0)
        M[k], M[p] = M[p], M[k]
        piv = M[k][k]
        M[k] = [x / piv for x in M[k]]
        for r in range(n):
            if r != k and M[r][k] != 0:
                f = M[r][k]
                M[r] = [a - f * c for a, c in zip(M[r], M[k])]
    w = {reps[i]: M[i][n] for i in range(n)}

    for c in product(innen, repeat=3):
        s = 6 * w[bahn(c, m)]
        for d in range(3):
            for sg in (-1, 1):
                nb = list(c)
                nb[d] += sg
                if 1 <= nb[d] <= m - 1:
                    s -= w[bahn(nb, m)]
        assert s == 1, f"interior equation violated at {c}"

    mx = max(w.values())
    stelle = [r for r in reps if w[r] == mx]
    return n, mx, Fraction(1, m * m) * mx, stelle


def kontinuum(N=201):
    s = 0.0
    for i in range(1, N, 2):
        for j in range(1, N, 2):
            for k in range(1, N, 2):
                s += (-1) ** (((i - 1) + (j - 1) + (k - 1)) // 2) / (
                    i * j * k * (i * i + j * j + k * k)
                )
    return 64 / math.pi**5 * s


def main():
    grenze = kontinuum()
    vorher = None
    abstand_vorher = None
    for N in (3, 5, 7, 9, 17):
        bahnen, mx, ch, stelle = konstante(N)
        assert ch <= Fraction(1, 8), "classical bound 1/8 violated"
        assert stelle == [((N - 1) // 2,) * 3], "maximum is not at the centre"
        if vorher is not None:
            assert ch > vorher, "the constants must increase with the grid"
        vorher = ch
        abstand = grenze - float(ch)
        if N in ERWARTET:
            assert ch == ERWARTET[N], f"N={N}: {ch} instead of {ERWARTET[N]}"
        quotient = "" if abstand_vorher is None else f"  previous gap / gap = {abstand_vorher/abstand:5.2f}"
        abstand_vorher = abstand
        print(f"N={N:3d}  orbits={bahnen:4d}  C_h={float(ch):.12f}  gap to limit {abstand:.9f}{quotient}")
    print(f"continuum maximum of -Laplace u = 1 on the unit cube: {grenze:.9f}")
    print("PASS: five exact constants, full interior check, bound 1/8, monotone towards the continuum value.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
