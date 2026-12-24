"""Checks for "Einstein gravity and Yang-Mills fields from the connection of an E8(8) model with a clock field".
(1) R[g] = R[G] - 2 Ric[G](u,u) + divergence, g = G - 2uu, in ADM form (component test on random metrics).
(2) Elimination of the contorsion: exact effective Lagrangian as a function of c.
(3) Khronometric parameters, wave speeds. Requires sympy only."""
import itertools, random
import sympy as sp

def test_lemma():
    # exact identity  g^{mr}G^{ns} Riem[G]_{mnrs} = 3R + K_ij K^ij - K^2, tested at a point with polynomial metrics
    x=sp.symbols('t x y z'); random.seed(3)
    def pol(): return sum(sp.Rational(random.randint(-3,3),20)*m for m in list(x)+[a*b for a,b in itertools.combinations_with_replacement(x,2)])
    def riem(G,co):
        n=len(co); Gi0=G.subs({c:0 for c in x}).inv(); d=[G.diff(c) for c in co]; ze={c:0 for c in x}
        low=[[[ (d[k][i,j]+d[j][i,k]-d[i][j,k])/2 for k in range(n)] for j in range(n)] for i in range(n)]   # Gamma_{i jk}
        L0=[[[low[i][j][k].subs(ze) for k in range(n)] for j in range(n)] for i in range(n)]
        dd=lambda i,j,k,l: sp.diff(G[i,j],co[k],co[l]).subs(ze)
        def R(i,j,k,l):   # R_{ijkl}
            r=sp.Rational(1,2)*(dd(i,l,j,k)+dd(j,k,i,l)-dd(i,k,j,l)-dd(j,l,i,k))
            return r+sum(Gi0[a,b]*(L0[a][j][k]*L0[b][i][l]-L0[a][j][l]*L0[b][i][k]) for a in range(n) for b in range(n))
        return R,Gi0
    h=sp.Matrix(3,3,lambda i,j:0); 
    for i in range(3):
        for j in range(i,3): v=(1 if i==j else 0)+pol(); h[i,j]=v; h[j,i]=v
    N=1+pol(); S=[pol() for _ in range(3)]; Sl=h*sp.Matrix(S)
    G=sp.zeros(4,4); G[0,0]=N**2+(sp.Matrix(S).T*Sl)[0]
    for i in range(3): G[0,i+1]=G[i+1,0]=Sl[i]
    G[1:,1:]=h; ze={c:0 for c in x}
    R4,Gi=riem(G,x); N0=N.subs(ze); u=sp.Matrix([N0,0,0,0]); U=Gi*u; gi=Gi-2*U*U.T
    lhs=sum(gi[m,r]*Gi[n,s]*R4(m,n,r,s) for m in range(4) for n in range(4) for r in range(4) for s in range(4) if m!=n and r!=s)
    R3,hi=riem(h,x[1:]); r3=sum(hi[i,k]*hi[j,l]*R3(i,j,k,l) for i in range(3) for j in range(3) for k in range(3) for l in range(3) if i!=j and k!=l)
    Gam=[[[sum(hi[a,b]*((h[b,i].diff(x[j+1])+h[b,j].diff(x[i+1])-h[i,j].diff(x[b+1]))/2).subs(ze) for b in range(3)) for j in range(3)] for i in range(3)] for a in range(3)]
    D=lambda i,j: Sl[j].diff(x[i+1]).subs(ze)-sum(Gam[a][i][j]*Sl[a].subs(ze) for a in range(3))
    K=sp.Matrix(3,3,lambda i,j:(h[i,j].diff(x[0]).subs(ze)-D(i,j)-D(j,i))/(2*N0)); Ku=hi*K; rhs=r3+(Ku*Ku).trace()-Ku.trace()**2
    return sp.nsimplify(lhs-rhs)

def reduction():
    # orthonormal frame of G, u = e_0. kappa_{m ab} antisymmetric in ab. Sources: grad_s u_m = K_{sm} + u_s a_m
    c=sp.Symbol('c'); Ks={}; 
    K=sp.zeros(4,4); 
    for i in range(1,4):
        for j in range(i,4): K[i,j]=K[j,i]=sp.Symbol('K%d%d'%(i,j))
    a=[0]+list(sp.symbols('a1:4')); du=sp.Matrix(4,4,lambda s,m:K[s,m]+(a[m] if s==0 else 0)); trK=K.trace()
    kv={}; 
    def k(m,p,q):
        if p==q: return 0
        s=1 if p<q else -1; key=(m,min(p,q),max(p,q)); kv.setdefault(key,sp.Symbol('k%d_%d%d'%key)); return s*kv[key]
    I=range(4); u=[1,0,0,0]; P=lambda m,r:(1 if m==r else 0)-2*u[m]*u[r]
    # derivative terms after partial integration
    lin=2*sum(k(n,r,n)*(trK*u[r]+a[r]) for n in I for r in I)-2*sum(k(m,r,s)*(du[s,m]*u[r]+u[m]*du[s,r]) for m in I for r in I for s in I)
    # [k_m,k_n]_{rs} = k_{m r t}k_{n t s} - k_{n r t}k_{m t s}
    quad=sum(P(m,m)*(k(m,m,t)*k(n,t,n)-k(n,m,t)*k(m,t,n)) for m in I for n in I for t in I)
    T=lambda p,m,n: k(m,p,n)-k(n,p,m)
    tor=sum(P(m,m)*P(n,n)*T(p,m,n)**2 for p in I for m in I for n in I)
    L=sp.expand(lin+quad-c/2*tor); vs=list(kv.values())        # in units of y/2:  -(y c/4)|T|^2
    eqs=[sp.diff(L,v) for v in vs]; sol=sp.solve(eqs,vs,dict=True)[0]; eff=sp.simplify(sp.expand((L/1).subs(sol)))
    KK=sum(K[i,j]**2 for i in I for j in I); aa=sum(z**2 for z in a)
    A=c/(1+c); B=-(2*c/(3*(c-2))+c/(3*(1+c))); F=2/(1+c)
    return sp.simplify(eff+KK-trK**2-(A*KK+B*trK**2+F*aa)), len(vs), sp.factor(sp.det(sp.hessian(L,vs)))

if __name__=='__main__':
    print('(1) curvature identity, difference:',test_lemma())
    d,n,det=reduction(); print('(2) contorsion components:',n,'| effective Lagrangian minus formula:',d,'| determinant:',det)
    c=sp.Symbol('c',positive=True); al,be=2/(1+c),1/(1+c); la=2*c/(3*(c-2))+c/(3*(1+c))-1
    print('(3) tensor speed^2 =',sp.simplify(1/(1-be)),'| scalar speed^2 =',sp.simplify((2-al)*(be+la)/(al*(1-be)*(2+be+3*la))),'| kinetic sign (beta+lambda)/(2+beta+3lambda) =',sp.simplify((be+la)/(2+be+3*la)),'| alpha-2beta =',sp.simplify(al-2*be))
