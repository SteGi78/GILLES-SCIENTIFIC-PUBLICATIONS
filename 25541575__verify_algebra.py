"""Checks for Sections 2-4: E8(8) algebra, field equations, identities.

Builds the 248-dimensional split real form from its root system and tests,
with random field values, the statements used in the paper.
Requires numpy.  Run:  python verify_algebra.py
"""
import numpy as np
rng = np.random.default_rng(7)

def report(name, value, ok):
    print('%-58s %-22s %s' % (name, value, 'ok' if ok else 'FAILED'))
    assert ok

# ---- roots: chain 1..7, node 8 attached to node 3
A = 2*np.eye(8, dtype=int)
for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (2, 7)]:
    A[i, j] = A[j, i] = -1
one = np.eye(8, dtype=int)
roots = {tuple(v) for v in one} | {tuple(-v) for v in one}
while True:
    new = {tuple(np.array(r) - (np.array(r) @ A[:, i])*one[i])
           for r in roots for i in range(8)}
    if new <= roots:
        break
    roots |= new
R = [np.array(r) for r in sorted(roots)]
index = {tuple(r): 8 + i for i, r in enumerate(R)}
report('number of roots', len(R), len(R) == 240)

# ---- structure constants [T_a,T_b] = C[a,b,c] T_c
cocycle = np.triu(A, 1) + one
C = np.zeros((248, 248, 248))
for a in R:
    i = index[tuple(a)]
    for k in range(8):
        C[k, i, i] = (A @ a)[k]; C[i, k, i] = -(A @ a)[k]
    for b in R:
        j = index[tuple(b)]; s = tuple(a + b)
        sign = (-1)**int(a @ cocycle @ b)
        if s in index:
            C[i, j, index[s]] = sign
        elif not any(s):
            C[i, j, :8] = sign*a
br = lambda x, y: np.einsum('a,b,abc->c', x, y, C, optimize=True)
x, y, z = rng.normal(size=(3, 248))
jac = abs(br(x, br(y, z)) + br(y, br(z, x)) + br(z, br(x, y))).max()
report('Jacobi identity', '%.0e' % jac, jac < 1e-9)

# ---- Killing form, Cartan involution, orthonormal bases of k and p
Kill = np.einsum('acd,bdc->ab', C, C, optimize=True)
Theta = np.zeros((248, 248)); Theta[:8, :8] = -one
for a in R:
    Theta[index[tuple(-a)], index[tuple(a)]] = 1
IP = -Kill @ Theta
W = np.linalg.cholesky(np.linalg.inv(IP)); Wi = np.linalg.inv(W)
Cn = np.einsum('ia,jb,ijk,ck->abc', W, W, C, Wi, optimize=True)
Tn = Wi @ Theta @ W
ev, U = np.linalg.eigh((Tn + Tn.T)/2)
Pp, Pk = U[:, ev < 0], U[:, ev > 0]
report('dim k, dim p', (Pk.shape[1], Pp.shape[1]),
       (Pk.shape[1], Pp.shape[1]) == (120, 128))
ppk = np.einsum('ia,jb,ijk,kc->abc', Pp, Pp, Cn, Pk, optimize=True)
kpp = np.einsum('ia,jb,ijk,kc->abc', Pk, Pp, Cn, Pp, optimize=True)

# ---- grading element
H = np.array([4, 8, 12, 10, 8, 6, 3, 6])
report('A H = e_6 and H.A.H = 6', H @ A @ H,
       (A @ H == one[5]).all() and H @ A @ H == 6)
h248 = np.zeros(248); h248[:8] = H
report('Killing norm of H', '%.6f' % (h248 @ Kill @ h248),
       abs(h248 @ Kill @ h248 - 360) < 1e-8)
ad = np.einsum('a,abc->cb', Wi @ h248, Cn)
L = Pp.T @ ad @ ad @ Pp
lam, V = np.linalg.eigh(L); h2 = np.round(lam)
spec = tuple(int((h2 == q).sum()) for q in (0, 1, 4, 9))
report('spectrum of L on p (0,1,4,9)', spec, spec == (45, 54, 27, 2))
adk = Pp.T @ ad @ Pk
ns = np.linalg.svd(adk)[2][np.linalg.matrix_rank(adk, tol=1e-8):]
report('dim of centraliser k_0', len(ns), len(ns) == 37)
# basis of p diagonalising L; Z[a,i,j]: [Z_a, x]_j = x_i Z[a,i,j]
Z = np.einsum('ak,kij,ip,jq->apq', ns, kpp, V, V, optimize=True)
f = np.einsum('ai,bj,abA->Aij', V, V, ppk, optimize=True)

# ---- |[Y,Z]|^2 <= |Y|^2 |Z|^2 / 30 on p
best = 0
for _ in range(10):
    y = rng.normal(size=128); y /= np.linalg.norm(y)
    for _ in range(200):
        s = np.linalg.svd(np.einsum('Aij,i->Aj', f, y)); y = s[2][0]
    best = max(best, s[1][0]**2)
report('max |[Y,Z]|^2 (unit vectors) = 1/', '%.6f' % (1/best),
       abs(1/best - 30) < 1e-4)

# ---- random field values at a point
X = rng.normal(size=128); dX = rng.normal(size=(4, 128))
a = rng.normal(size=(4, 37)); T = .3; dT = rng.normal(size=4)
eps = .07; dtau = rng.normal(size=4)
def Yof(X, dX, a):
    return dX + np.einsum('ma,apq,p->mq', a, Z, X, optimize=True)
Y = Yof(X, dX, a)
G = (Y*h2) @ Y.T + 60*eps**2*np.outer(dT, dT)
Gi = np.linalg.inv(G); w = Gi @ dtau; q = dtau @ w
g = G - 2*np.outer(dtau, dtau)/q; gi = Gi - 2*np.outer(w, w)/q
r = abs(g @ gi - np.eye(4)).max()
report('inverse of g', '%.0e' % r, r < 1e-10)
r = abs(np.linalg.det(g)/np.linalg.det(G) + 1)
report('det g = - det G', '%.0e' % r, r < 1e-10)
r = abs(np.sum(gi*G) - 2)
report('trace identity g^{mn} G_mn = 2', '%.0e' % r, r < 1e-10)
sig = np.sign(np.linalg.eigvalsh(g)).sum()
report('signature (-+++)', int(sig), sig == 2)

def F_(Y):
    return np.einsum('Aij,mi,nj->Amn', f, Y, Y, optimize=True)
def up(F):
    return np.einsum('mr,ns,Ars->Amn', gi, gi, F, optimize=True)
F = F_(Y); Fu = up(F)
J = (gi @ Y)*h2 - np.einsum('Aij,nj,Amn->mi', f, Y, Fu, optimize=True)
lhs = np.sum(Y*J)
rhs = np.sum(gi*((Y*h2) @ Y.T)) - np.sum(F*Fu)
report('<Y_m,J^m> = <Y,LY> - <F,F>', '%.0e' % abs(lhs/rhs - 1),
       abs(lhs/rhs - 1) < 1e-9)

# ---- field equations from the action at fixed g
def Lag(X, dX, a, T, dT):
    Y = Yof(X, dX, a); F = F_(Y)
    return (-.5*np.sum(gi*((Y*h2) @ Y.T)) - .5*dT @ gi @ dT
            - .5*(1 + 2*eps*T)*np.sum(h2*X*X) + .25*np.sum(F*up(F)))
e = 1e-6
def test(name, plus, minus, exact):
    r = abs((plus - minus)/(2*e)/exact - 1)
    report(name, '%.0e' % r, r < 1e-5)
d = rng.normal(size=dX.shape)
test('dL/d(dX) = -J', Lag(X, dX + e*d, a, T, dT),
     Lag(X, dX - e*d, a, T, dT), -np.sum(J*d))
d = rng.normal(size=a.shape)
con = np.einsum('apq,p,mq->ma', Z, X, J, optimize=True)
test('dL/da = -<[Z_a,X],J>', Lag(X, dX, a + e*d, T, dT),
     Lag(X, dX, a - e*d, T, dT), -np.sum(con*d))
d = rng.normal(size=128)
ex = (-(1 + 2*eps*T)*np.sum(h2*X*d)
      - np.sum(J*np.einsum('ma,apq,p->mq', a, Z, d, optimize=True)))
test('dL/dX', Lag(X + e*d, dX, a, T, dT), Lag(X - e*d, dX, a, T, dT), ex)
test('dL/dT = -eps <X,LX>', Lag(X, dX, a, T + e, dT),
     Lag(X, dX, a, T - e, dT), -eps*np.sum(h2*X*X))
print('all checks passed')
