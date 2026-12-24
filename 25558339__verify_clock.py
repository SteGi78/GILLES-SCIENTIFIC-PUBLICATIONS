"""Clock law q = N(phi) on a flat positive definite background: static solution, PPN, light."""
import sympy as sp, mpmath as mp
r,v,phi,P,k=sp.symbols('r v phi P k'); t=sp.symbols('t')
g=sp.Matrix([[1,0],[0,1]])-2*sp.Matrix([[1,v],[v,v**2]])/(1+v**2); F=sp.factor(-g[0,0])
print('F =',F,'| g_rr after shift = 1/F:',sp.simplify(g[1,1]-g[0,1]**2/g[0,0]-1/F)==0,'| det =',sp.simplify(g.det()),'| g^rr = F:',sp.simplify(g.inv()[1,1]-F)==0)
N=sp.Function('N'); f=sp.Function('f')(r); Lam=sp.Function('Lam')(r); w=sp.Function('w')(r)
Fw=F.subs(v,w); L=r**2*(-Fw*f.diff(r)**2/2+Lam*(1+w**2-N(f))/2)
lam=sp.solve(sp.diff(L,w),Lam)[0]; print('Lambda = -2 phi_r^2/(1+w^2)^2:',sp.simplify(lam+2*f.diff(r)**2/(1+w**2)**2)==0)
for name,Nf in (('1+phi',lambda q:1+q),('exp',sp.exp),('1/(1-phi)',lambda q:1/(1-q))):
    Ff=2/Nf(f)-1; eq=(r**2*Ff*f.diff(r)).diff(r)-r**2*lam.subs(w,sp.sqrt(Nf(f)-1))*sp.diff(Nf(phi),phi).subs(phi,f)/2
    print(name,': phi equation = sqrt(F) d_r( r^2 sqrt(F) phi_r ):',sp.simplify(eq-sp.sqrt(Ff)*(r**2*sp.sqrt(Ff)*f.diff(r)).diff(r))==0)
U=sp.symbols('U'); ser=1+phi+k*phi**2; psi=sp.integrate(sp.series(sp.sqrt(2/ser-1),phi,0,3).removeO(),phi); inv=U+U**2/2
print('psi(phi) =',sp.series(psi,phi,0,3),'| F =',sp.collect(sp.expand(sp.series((2/ser-1).subs(phi,inv),U,0,3).removeO()),U),'=> beta = (3-2k)/2')
mp.mp.dps=30
X=lambda n:2*(1-n)-2*(mp.pi/4-mp.atan(n)); print('closed form vs integral:',mp.nstr(X(mp.mpf('.5'))-mp.quad(lambda q:mp.sqrt(2*mp.exp(-q)-1),[0,mp.log(2/(1+mp.mpf('.25')))]),3))
rs=1/X(0); ns=mp.findroot(lambda n:X(n)-2*n**3/(1+n*n),.6); b=1/(ns*X(ns)); print('singular radius',mp.nstr(rs,8),'photon sphere',mp.nstr(1/X(ns),8),'b_crit',mp.nstr(b,8),'%+.3f %%'%float((b/mp.sqrt(27)-1)*100))
Fr=lambda R:mp.findroot(lambda n:X(n)-1/mp.mpf(R),(mp.mpf('1e-9'),1),solver='anderson')**2
print('photon sphere is the only maximum of F/r^2:',sum(1 for i in range(1,400) if (lambda h:h(i/400.)*h((i-1)/400.+1e-9)<0)(lambda n:float(X(n)-2*n**3/(1+n*n)))) )
for d in ('1e-3','1e-5','1e-7'):
    d=mp.mpf(d); n=mp.findroot(lambda n:X(n)-1/(rs*(1+d)),((3*d*float(1/rs)/2)**(mp.mpf(1)/3))); print('near r_s: F/(r-r_s)^(2/3) =',mp.nstr(n**2/(rs*d)**(mp.mpf(2)/3),7),end='; ')
print()
