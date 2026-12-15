"""Vector system diagram. Run with Python 3 and Matplotlib, no TeX dependency."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.font_manager import fontManager
from itertools import combinations
font=next(f for f in ['Arial','Helvetica','Arimo','Liberation Sans','DejaVu Sans'] if f in {a.name for a in fontManager.ttflist})
mpl.rcParams.update({'font.family':font,'mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'path','svg.hashsalt':'immkn'})
N,T,A,G='#1A365D','#2C7A7B','#D66853','#F4F6F9'
D,S,L,W='#172D46','#50667B','#CBD6E1','white'
C='#AC4937'
W0,H=1760,926-70
fig=plt.figure(figsize=(W0/100,H/100),dpi=100,facecolor=W)
ax=fig.add_axes([0,0,1,1],xlim=(0,W0),ylim=(H+70,70));ax.axis('off')
labels=[]
def tx(x,y,s,size=16,c=D,b=False,align='left',bg=None,rot=0):
    if '$' in s and size>=18 and not b: size*=1.04
    p=ax.text(x,y,s,fontsize=size*.72,color=c,weight='bold' if b else 'normal',ha=align,va='center',rotation=rot,zorder=8,
              bbox=None if not bg else dict(fc=bg,ec='none',pad=2))
    labels.append(p)
def box(x,y,w,h,fc=W,ec=L,r=5,lw=1.15,dash='solid',z=2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,edgecolor=ec,linewidth=lw,linestyle=dash,zorder=z))
def path(*p,c=N,ls='-',w=1.42,arrow=True,z=4):
    ax.plot(*zip(*p),color=c,lw=w,ls=ls,solid_capstyle='round',solid_joinstyle='round',zorder=z)
    if arrow:
        x,y=p[-1];u,v=p[-2];ax.add_patch(FancyArrowPatch((x+min(1,11/max(abs(u-x),abs(v-y)))*(u-x),y+min(1,11/max(abs(u-x),abs(v-y)))*(v-y)),(x,y),arrowstyle='-|>',shrinkA=0,shrinkB=0,mutation_scale=12,lw=1.15,color=c,zorder=z+.1))
def dot(x,y,c=N):
    ax.add_patch(Circle((x,y),3.3,fc=c,ec=W,lw=.6,zorder=6))
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
teal,coral='#E6F4F1','#FDF2EE'
dash=(0,(5,4))
def mid(x,y,s,size=19,c=D,**kw):tx(x,y,s,size,c,align='center',**kw)
def wire(*pts,c=N,ls='-',arrow=True,w=1.55,z=4):
    v=[pts[0]];cmd=[MPath.MOVETO]
    for (x0,y0),(x,y),(x1,y1) in zip(pts,pts[1:],pts[2:]):
        def corner(a,b):
            d=min(.45,6/max(abs(a-x),abs(b-y)))
            return x+d*(a-x),y+d*(b-y)
        v.extend([corner(x0,y0),(x,y),corner(x1,y1)])
        cmd.extend([MPath.LINETO,MPath.CURVE3,MPath.CURVE3])
    v.append(pts[-1]);cmd.append(MPath.LINETO)
    ax.add_patch(PathPatch(MPath(v,cmd),fill=False,lw=w,ec=c,ls=ls,zorder=z))
    if arrow:
        (u,v),(x,y)=pts[-2:]
        d=min(1,11/max(abs(x-u),abs(y-v)))
        ax.add_patch(FancyArrowPatch((x+d*(u-x),y+d*(v-y)),(x,y),arrowstyle='-|>',shrinkA=0,shrinkB=0,mutation_scale=13,lw=1.1,color=c,zorder=z+.1))
def rule(x,y,x2,c=L):wire((x,y),(x2,y),c=c,w=.85,arrow=False,z=3)
def module(x,y,w,h,title,expr,fs=18):
    box(x,y,w,h,W,N)
    box(x,y,w,43,N,N)
    mid(x+w/2,y+21,title,fs,W,b=True)
    mid(x+w/2,y+(h+43)/2,expr,23,N)
def phase(x,w,num,title,sub,c):
    box(x,115,w,723,G,c,5,1.1,dash,0)
    box(x+19,134,44,44,c,c)
    mid(x+41,156,num,20,W,b=True)
    tx(x+79,143,title,19.5 if num=="02" else 22,c,True)
    tx(x+79,170,sub,16,S)
    rule(x+19,194,x+w-19)
for x,y,c,l,t in [(385,91,N,'-','Current-step data'),(659,91,T,dash,'Memory and mask'),(923,91,A,dash,'Prior modulation'),(1181,91,T,'-','Current memory')]:
    wire((x,y),(x+54,y),c=c,ls=l)
    tx(x+68,y,t,17,c,True)

phase(25,614,'01','Interaction & Prediction','Prior modulation   /   Eqs. 2–5, 13–15',N)
phase(663,371,'02','Encoding & Shared Memory','Causal features   /   Eqs. 10–12',T)
phase(1058,677,'03','Mode-Conditioned Correction & Fusion','Update modulation   /   Eqs. 6–8, 16–20',N)
# One delayed IMM state bus, with separate ports for weights and branch moments.
wire((1708,435),(1722,435),(1722,887),(45,887),(45,235),(309,235),(309,329))
wire((146,235),(146,329));dot(146,235)
mid(146,278,r'$\mu_{k-1}$',23,N,bg=G)
mid(309,278,r'$\{\hat{x}_{i,k-1},P_{i,k-1}\}_{i=1}^n$',21,N,bg=G)
module(63,329,169,116,'Conditional Weights',r'$w_{i\mid j},\ c_j$',16.5)
module(267,329,126,116,r'Mixing  $(\Sigma)$',r'$\bar{x}_j,\ \bar{P}_j$')
module(428,329,189,116,'Mode-Conditioned',r'$\mathrm{Predict}\ (f_j)$',17)
wire((232,387),(267,387));wire((393,387),(428,387))
# Signal distribution takes place before any measurement-dependent processing.
wire((617,387),(691,387))
wire((650,387),(650,233),(1421,233),(1421,337),arrow=False);dot(650,387)
mid(857,233,r'$\{\hat{x}_j^-,\,P_j^-,\,u_{j,k}\}_{j=1}^n$',22,N,bg=G)
mid(1240,233,r'$m_k=0$   Prediction only',17.5,N,bg=G,b=True)
# The predictive head uses the delayed memory exclusively.
box(67,494,548,310,'#FFF9F7',A,5,1,(0,(2,4)),1)
mid(341,494,'Causal Split',17,C,b=True,bg=G)
box(115,636,453,132,coral,A)
mid(341,666,'Prediction Head',22,C,b=True)
mid(341,708,r'$h_{k-1}\ \mapsto\ (\delta q_k,\ \Delta A_k)$',24,C)
mid(341,745,'Historical memory only',16,S)
for x,formula,txt in [(166,r'$\tilde{\Pi}_k$','Row-stochastic, Eq. 14'),(523,r'$Q_{j,k}=e^{\delta q_k}Q_{0,j}$','Bounded scale, Eq. 14')]:
    wire((x,636),(x,445),c=A,ls=dash,w=1.85)
    mid(x,542,formula,22,C,bg='#FFF9F7')
    mid(x,576,txt,16,C,bg='#FFF9F7')
# Encoder and memory
mid(848,279,r'Current observation   $y_k,\ m_k$',18,T,b=True)
wire((848,299),(848,329))
box(691,329,314,116,teal,T)
mid(848,359,'Causal Feature Encoder',20,T,b=True)
mid(848,403,r'$F_{1,k}$–$F_{6,k}$   +   $\mathrm{asinh}(\cdot)$',22,T)
wire((848,445),(848,512))
mid(848,477,r'$b_k\in\mathbb{R}^{8+3n}$',20,N,bg=G)
box(706,512,264,106,T,T)
mid(838,543,'Shared GRU (24 units)',21,W,b=True)
mid(838,586,r'$h_k=\mathrm{GRU}(b_k,h_{k-1})$',22,W)
box(758,673,161,64,W,T)
mid(838,705,r'Delay  $z^{-1}$',22,T,b=True)
wire((970,563),(1018,563),(1018,342),(1102,342),c=T,w=1.9)
wire((1018,563),(1018,705),(919,705),c=T,ls=dash)
dot(1018,563,T)
mid(1018,484,r'$h_k$',22,T,bg=G)
wire((758,705),(568,705),c=A,ls=dash)
wire((725,705),(725,618),c=T,ls=dash)
dot(725,705,T)
mid(644,705,r'$h_{k-1}$',21,C,bg=W)
mid(840,785,r'$m_k=0$   Memory still updates',16,T)
# Measurement head and observation gate
box(1102,285,276,119,coral,A)
mid(1240,310,'Update Head',21,C,b=True)
mid(1240,347,r'$R_k^{\mathrm{eff}}=\rho_k R_k$',23,C)
mid(1240,382,r'Bounded $R_k$ & robust $\rho_k$, Eqs. 16, 18',15.5,C)
box(1040,247,70,32,W,T,4,1,dash)
mid(1075,263,r'$m_k=1$',18,T)
wire((1075,279),(1075,342),c=T,ls=dash)
wire((1240,404),(1240,466))
mid(1322,426,r'$y_k$',20,N)
wire((1322,441),(1322,466))
# Correction and feedback
box(1102,466,276,195,W,N)
box(1102,466,276,44,N,N)
mid(1240,488,'Mode-Conditioned Correct',18,W,b=True)
for i,(label,sym) in enumerate([('Innovation & gain',r'$K_j,\ S_j$'),('Joseph covariance update',r'$P_j$'),('Mode likelihood',r'$\Lambda_j$')]):
    y=536+i*49
    tx(1115,y,label,16.3,N)
    tx(1362,y,sym,20,N,align='right')
    if i<2:rule(1115,y+24,1364)
wire((1396,233),(1396,536),(1378,536));dot(1396,233)
wire((1240,661),(1240,706))
mid(1330,682,r'$\mu_k$',18,N)
wire((1330,695),(1330,706))
box(1102,706,276,98,teal,T)
mid(1240,733,'Base Covariance Update',17.5,T,b=True)
mid(1240,767,r'$B_{k+1}$   (Eq. 20)',19,T)
mid(1240,790,r'Hold $B_k$ if $m_k=0$',15,T)
wire((1102,754),(1080,754),(1080,381),(1102,381),c=T,ls=dash)
mid(1080,591,r'$B_k$',19,T,bg=G)
# The upper contact bypasses correction. Only branch moments pass through the switch.
wire((1378,585),(1421,585),(1421,443),arrow=False)
mid(1451,554,r'$m_k=1$',17,N)
for y in (337,443):
    ax.add_patch(Circle((1421,y),5,fc=W,ec=N,lw=1.7,zorder=6))
wire((1468,390),(1421,443),arrow=False,w=2.3)
dot(1468,390)
wire((1468,390),(1497,390))
mid(1456,264,'Switch',16,T,b=True)
mid(1456,294,r'$m_k\in\{0,1\}$',15,T)
wire((1454,313),(1454,406),c=T,ls=dash)
# Likelihood bypasses the state selector and enters the posterior directly.
wire((1378,634),(1435,634),(1435,656),(1497,656))
mid(1462,634,r'$\Lambda_j$',22,N)
mid(1546,526,r'$u_{j,k},\ m_k$',20,N)
wire((1546,547),(1546,579))
box(1497,579,211,125,W,N)
box(1497,579,211,41,N,N)
mid(1602,600,'Mode Posterior',18,W,b=True)
mid(1602,663,r'$\mu_{j,k}\propto u_{j,k}\,\Lambda_j^{m_k}$',21,N)
wire((1614,579),(1614,466))
mid(1614,526,r'$\mu_k$',20,N,bg=G)
box(1497,272,211,194,W,N)
box(1497,272,211,43,N,N)
mid(1602,293,'State Fusion',19,W,b=True)
mid(1602,350,r'$\hat{x}_k=\sum_j\mu_{j,k}\hat{x}_j$',20,N)
rule(1511,384,1694)
mid(1602,407,'Retain branch moments',15,S)
mid(1602,441,r'$\{\hat{x}_j,P_j\}_{j=1}^n$',20,N)
wire((1722,749),(1753,749))
dot(1722,749)
mid(1670,749,r'$\hat{x}_k,\ \mu_k$',20,N)
# Recurrent branch-state register
box(228,859,153,56,W,N,5,z=6)
mid(304,887,r'Delay  $z^{-1}$',22,N,b=True)
mid(888,887,r'Branch states, covariances and mode weights    $\{\hat{x}_j,P_j\}_{j=1}^n,\ \mu_k$',20,N,bg=W)
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for a,b in combinations(labels,2):
    if a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)):
        raise ValueError((a.get_text(),b.get_text()))
import sys
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
out.mkdir(parents=True,exist_ok=True)
for ext in ('png','pdf'):
    fig.savefig(out/('signal.'+ext),dpi=300,facecolor='white')
