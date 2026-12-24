"""Checks for the bound without the assumption F = 0 (X_45 = 0).
1. symbolic: conservation law, functionals Q and S, equation for y = V/sqrt(u)
2. numerical: random admissible histories W(t), chi(t), f(t) = <F,F>; every expansion phase stays below the bound."""
import numpy as np, sympy as sp, sys
sp.init_printing(False)
t=sp.symbols('t'); A,u,V,p,W,x,f,M=[sp.Function(n)(t) for n in 'A u V p W x f M'.split()]  # A = ln a, x = chi/sqrt(u)
k,c=sp.symbols('k c')                                  # c = sqrt(60) eps^2 u, symbol here
H=A.diff(t); b=sp.exp(6*A); chi=x*sp.sqrt(u); v=V+2*chi
dV=-3*H*V-4-2*p**2+2*f-2*M*u; dp=-3*H*p-c
eqH=sp.Eq(6*H,-M*v/2-c*p+W.diff(t)+4*H*W)
dW=sp.solve(eqH,W.diff(t))[0]
def D(e): return e.diff(t).subs({W.diff(t):dW}).subs({V.diff(t):dV,p.diff(t):dp,u.diff(t):v})
Q=b*(1-p**2/2-W); S=8*Q-b*V**2/u; y=V/sp.sqrt(u)
names={A.diff(t):sp.Symbol('h'),A:sp.Symbol('a_'),u:sp.Symbol('r_',positive=True)**2,V:sp.Symbol('V_'),p:sp.Symbol('p_'),W:sp.Symbol('W_'),x:sp.Symbol('x_'),f:sp.Symbol('f_'),M:sp.Symbol('M_')}
z=lambda e: sp.expand(sp.cancel(sp.together(sp.expand(e.subs(names)))))
print('dQ = -b M v/2 - 2 H b W          :',z(D(Q)-(-b*M*v/2-2*H*b*W))==0)
print('dS formula                       :',z(D(S)-(-8*b*M*chi-16*H*b*W+b*V/u*(8+4*p**2-4*f+V*v/u)))==0)
print('dy formula                       :',z(D(y)-(-3*H*y-(4+2*p**2-2*f+y**2/2+y*x)/sp.sqrt(u)-2*M*sp.sqrt(u)))==0)
# energy-momentum of the commutator term: F_{mu rho}F_nu^rho in an orthonormal frame, isotropic average
E2,B2=sp.symbols('E2 B2'); F2=2*(B2-E2); rho=-E2-F2/4; P=-(-E2+2*B2)/3+F2/4
print('rho_F = -(E^2+B^2)/2, P = rho/3  :',sp.simplify(rho+(E2+B2)/2)==0,sp.simplify(P-rho/3)==0)
K=sp.Rational(844,104); s=sp.symbols('s')
low=sp.expand(8-4*(1-s**2)-sp.Rational(8,10)-(2*s+sp.Rational(1,5))**2-sp.Rational(4,10)*(2*s+sp.Rational(1,5)))
print('lower estimate of S/b - 0.4|y|   :',low,'>= 37/25 on [0,1]:',low.subs(s,1)==sp.Rational(37,25)); print('bound K =',K,'K^(1/6) =',float(K)**(1/6))
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 1); n=int(sys.argv[2]) if len(sys.argv)>2 else 3000
eps=10**rng.uniform(-4,1,n); eps[:n//4]=0
u=10**rng.uniform(-2,4,n); M=10**rng.uniform(-3,3,n); p=rng.uniform(-1,1,n)*rng.integers(0,2,n); v=2*np.sqrt(u*(1-p*p))*rng.uniform(-1,1,n)
wf=10**rng.uniform(-1,2,(3,n)); ph=rng.uniform(0,6.283,(3,n)); am=rng.uniform(0,1,(3,n))
def ctl(t): 
    q=np.sin(wf*t+ph); return .05*(1+am[0]*q[0]),.05*am[0]*wf[0]*np.cos(wf[0]*t+ph[0]),.1*am[1]*q[1],.2*am[2]*q[2]
W,dW,x,f=ctl(np.zeros(n)); st=np.array([np.zeros(n),u,v-2*x*np.sqrt(u),p,M]); T=np.zeros(n)
def rhs(T,st):
    A,u,V,p,M=st; u=np.maximum(u,1e-12); W,dW,x,f=ctl(T); v=V+2*x*np.sqrt(u); c=np.sqrt(60)*eps**2*u
    H=(-M*v/2-c*p+dW)/(6-4*W); return np.array([H,v,-3*H*V-4-2*p*p+2*f-2*M*u,-3*H*p-c,2*p/np.sqrt(60)]),H,v
alive=np.ones(n,bool); lo=np.zeros(n); mx=np.zeros(n); up=np.zeros(n)
for i in range(2500):
    k1,H,v=rhs(T,st); uu=np.maximum(st[1],1e-12)
    alive&=(st[1]>0)&(v*v<=4*uu*(1-st[3]**2)*(1+1e-6)+1e-12)&(st[4]>0)
    if not alive.any(): break
    lo=np.where(H>=0,lo,st[0]); mx=np.where(alive&(H>=0),np.maximum(mx,st[0]-lo),mx)
    h=.02*np.minimum.reduce([np.sqrt(uu)/(1+np.abs(st[4])*uu),1/(1e-9+wf.max(0)),1/(1e-9+np.abs(H)),.3+0*uu,np.sqrt(uu),1/(1+np.sqrt(60)*eps**2*uu)])
    h=np.where(alive,np.maximum(h,1e-9),0)
    k2=rhs(T+h/2,st+h/2*k1)[0]; k3=rhs(T+h/2,st+h/2*k2)[0]; k4=rhs(T+h,st+h*k3)[0]; st=st+h/6*(k1+2*k2+2*k3+k4); T=T+h
i_=int(np.nanargmax(mx)); print('worst: eps %.2g u %.3g M %.3g p %.3g'%(eps[i_],st[1][i_],st[4][i_],st[3][i_]))
print('histories',n,'finished',int((~alive).sum()),'largest growth in one expansion phase %.4f'%np.exp(np.nanmax(mx)),'< %.4f:'%float(K)**(1/6) if False else '', bool(np.exp(np.nanmax(mx))<float(K)**(1/6)))
