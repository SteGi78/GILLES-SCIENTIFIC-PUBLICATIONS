"""Checks for Section 5 (homogeneous branch with F=0).

Part 1: exact symbolic check of the identities used in the proof of the
        expansion bound.
Part 2: random numerical test of a(t2)/a(t1) <= 2^(1/6) for the ODE system.
Part 3: approach to the bound for epsilon = 0 (sharpness).
Part 4: data for Figure 1.

Requires numpy and sympy.  Run:  python verify_cosmology.py
"""
import numpy as np
import sympy as sp

# ---------------------------------------------------------------- Part 1
u, v, M, p, b, ep, Td = sp.symbols('u v M p b epsilon Td', real=True)
c = sp.sqrt(60)*ep**2*u
H = -(M*v/2 + c*p)/6
flow = {u: v,
        v: -3*H*v - 4 - 2*p**2 - 2*M*u,
        p: -3*H*p - c,
        M: 2*p/sp.sqrt(60),
        b: 6*H*b}
def ddt(f):
    return sum(sp.diff(f, x)*r for x, r in flow.items())
k = 4 - 4*p**2 - v**2/u
P = b*(1 - p**2/2)
S = b*(4 + k)
print('dP/dt + b M v/2           =', sp.simplify(ddt(P) + b*M*v/2))
print('dS/dt - b (v/u) (12 - k)  =', sp.simplify(ddt(S) - b*v/u*(12 - k)))
print('8P - S - b v^2/u          =', sp.simplify(8*P - S - b*v**2/u))

# energy conservation -> expansion equation
e = 60*ep**2
rho = 2 + (1 - e)*Td**2/2 + M*u/2
h = sp.symbols('h', real=True)
Tdd = -3*h*Td - ep*u
drho = (1 - e)*Td*Tdd + (2*ep*Td*u + M*v)/2
sol = sp.solve(sp.Eq(drho + 3*h*(2 + (1 - e)*Td**2), 0), h)[0]
print('H from conservation - H   =',
      sp.simplify(sol + (M*v/2 + e*ep*u*Td)/6))

# ---------------------------------------------------------------- Part 2
def rhs(y, eps):
    u, v, M, p, L = y
    c = np.sqrt(60.)*eps**2*u
    H = -(M*v/2 + c*p)/6
    return np.array([v, -3*H*v - 4 - 2*p*p - 2*M*u, 2*p/np.sqrt(60.),
                     -3*H*p - c, H])

def allowed(y):
    u, v, M, p, L = y
    return (u > 0) & (M > 0) & (v*v <= 4*u*(1 - p*p)) & (abs(p) <= 1)

def integrate(y, eps, sign=1., n=6000, h=.01):
    """RK4 with state-dependent step; returns ln a along each run."""
    alive = allowed(y)
    hist = [y[4].copy()]
    for _ in range(n):
        u, v, M, p, L = y
        rate = (2/np.sqrt(u) + (4 + 2*M*u)/(2*np.sqrt(u))
                + np.sqrt(60.)*eps**2*u + np.sqrt(M) + .3/M)
        dt = sign*h/rate
        k1 = rhs(y, eps); k2 = rhs(y + dt/2*k1, eps)
        k3 = rhs(y + dt/2*k2, eps); k4 = rhs(y + dt*k3, eps)
        new = y + dt*(k1 + 2*k2 + 2*k3 + k4)/6
        good = alive & allowed(new)
        y = np.where(good, new, y)
        alive = good
        hist.append(y[4].copy())
        if not alive.any():
            break
    return np.array(hist), alive

if __name__ == '__main__':
    np.seterr(all='ignore')
    rng = np.random.default_rng(1)
    n = 24000
    u0 = 10**rng.uniform(-3, 5, n)
    p0 = rng.uniform(-1, 1, n)
    v0 = rng.uniform(-1, 1, n)*2*np.sqrt(u0*(1 - p0**2))
    M0 = 10**rng.uniform(-3, 3, n)
    eps = 10**rng.uniform(-4, 1, n)
    y0 = np.array([u0, v0, M0, p0, np.zeros(n)])
    fw, a1 = integrate(y0, eps, 1., n=1500, h=.02)
    bw, a2 = integrate(y0, eps, -1., n=1500, h=.02)
    spread = (np.maximum(fw.max(0), bw.max(0))
              - np.minimum(fw.min(0), bw.min(0)))
    print('random runs:', n, ' still running at step limit:',
          int((a1 | a2).sum()))
    print('largest max(a)/min(a) = %.5f' % np.exp(spread.max()),
          '  bound 2^(1/6) = %.5f' % 2**(1/6))

    # ------------------------------------------------------------ Part 3
    U = np.array([1., 10., 1e2, 1e3, 1e4, 1e5])
    y = np.array([U, 0*U, 0*U + 1, 0*U, 0*U])
    f, al = integrate(y, 0*U, 1., n=40000, h=.002)
    for a, b_ in zip(U, np.exp(f.max(0))):
        print('epsilon=0, start at rest, u=%8g: a_end/a_start = %.5f'
              % (a, b_))

    # ------------------------------------------------------------ Part 4
    import sys
    if len(sys.argv) > 1:
        for name, uu in (('a', 1.), ('b', 10.), ('c', 100.)):
            y = np.array([uu, 0., 1., 0., 0.])
            t, dt, rows = 0., 2e-4, [(0., 1.)]
            while True:
                k1 = rhs(y, 0.); k2 = rhs(y + dt/2*k1, 0.)
                k3 = rhs(y + dt/2*k2, 0.); k4 = rhs(y + dt*k3, 0.)
                new = y + dt*(k1 + 2*k2 + 2*k3 + k4)/6
                if not allowed(new):
                    break
                y = new; t += dt; rows.append((t, np.exp(y[4])))
            rows = rows[::25] + [rows[-1]]
            np.savetxt(sys.argv[1] + '/fig_%s.dat' % name, rows, fmt='%.5f')
