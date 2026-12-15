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
W0,H=1760,839-70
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
from matplotlib.patches import Polygon
def poly(vertices,fc,ec):
    ax.add_patch(Polygon(vertices,closed=True,facecolor=fc,edgecolor=ec,linewidth=1.3,joinstyle='round',zorder=3))
def panel(x,w,idx,title,sub):
    box(x,115,w,710,G,T,5,1.1,dash,0)
    box(x+19,134,44,44,T,T)
    mid(x+41,156,idx,20,W,b=True)
    tx(x+79,143,title,19.5 if idx=='02' else 22,T,True)
    tx(x+79,170,sub,16,S)
    rule(x+19,194,x+w-19)
for x,y,c,l,t in [(385,91,N,'-','Analytical mapping'),(659,91,T,'-','Current memory'),(923,91,A,dash,'Previous memory'),(1181,91,A,'-','Learned residuals')]:
    wire((x,y),(x+54,y),c=c,ls=l)
    tx(x+68,y,t,17,c,True)

panel(25,512,'01','Causal Feature Encoding',r'Total dimension   $8+3n$    /    Eqs. 10–12')
panel(561,365,'02','Shared Recurrent Memory','Shared across modes   /   Eq. 12')
poly([(438,216),(510,260),(510,758),(438,802)],teal,T)
mid(474,524,r'Stack  +  $\mathrm{asinh}(\cdot)$',24,T,b=True,rot=90)
features=[
 ('2','Observation increment',r'$(y_k-y_{l(k)})\,/\,g_k$'),
 ('2n','Mode innovations',r'$[\nu_1^\top,\ldots,\nu_n^\top]^\top$'),
 ('4','Lagged fused residual',r'$\mathcal{P}(\hat{x}_{k-1})-x_{k-1}^{\mathrm{ref}}$'),
 ('n','Prior mode weights',r'$u_k$'),
 ('1','Availability mask',r'$m_k\in\{0,1\}$'),
 ('1','Log sampling gap',r'$\log(1+g_k)$')]
for i,(dim,title,expr) in enumerate(features):
    y=259+100*i
    box(43,y-44,357,88,W,L)
    box(53,y-29,106,58,teal,teal)
    mid(106,y,rf'$F_{{{i+1},k}}\in\mathbb{{R}}^{{{dim}}}$',19.5,T)
    tx(172,y-16,title,17,N,True)
    tx(172,y+17,expr,22,N)
    wire((400,y),(438,y),c=T)
# The delay has two read ports for the same previous state.
box(646,238,196,88,W,N)
mid(744,282,r'Delay   $z^{-1}$',24,N,b=True)
box(641,465,211,118,T,T)
mid(746,502,'Shared GRU (24 units)',18,W,b=True)
mid(746,547,r'$h_k=\mathrm{GRU}(b_k,h_{k-1})$',20,W)
wire((510,524),(641,524),c=T,w=1.85)
mid(579,496,r'$b_k\in\mathbb{R}^{8+3n}$',19.5,T,bg=W)
wire((719,326),(719,465),c=A,ls=dash,w=1.9)
mid(719,392,r'$h_{k-1}\in\mathbb{R}^{24}$',22,C,bg=G)
wire((842,282),(990,282),c=A,ls=dash,w=1.9)
mid(888,257,r'$h_{k-1}$',21,C)
wire((852,524),(891,524),(891,646),(990,646),c=T,w=1.9)
wire((891,524),(891,353),(807,353),(807,326),c=T,w=1.9)
dot(891,524,T)
mid(891,435,r'$h_k\in\mathbb{R}^{24}$',21,T,bg=G,rot=90)
mid(891,563,r'$h_k$',21,T,bg=G)
box(731,598,144,40,W,T,5,1.25,(0,(3,3)),6)
mid(803,618,r'gated by $m_k=1$',17,T,b=True)
wire((875,618),(891,618),c=T,ls=(0,(3,2)))
box(582,680,316,120,W,L)
tx(598,703,'Missing observation',17,N,True)
tx(880,703,r'$m_k=0$',19,N,align='right')
rule(598,721,882)
mid(740,746,r'$F_{1,k}=\mathbf{0}_2,\quad F_{2,k}=\mathbf{0}_{2n}$',19,T)
mid(740,777,'Update memory without position correction.',15.3,S)
def stage(top,idx,title,state,eq,dim,res,items):
    fc,c,ec=(coral,C,A) if idx==1 else (teal,T,T)
    box(950,top,785,346,fc,ec,5,1.15,dash,0)
    tx(970,top+32,f'Stage {idx}: {title}',22,c,True)
    tx(1714,top+32,'Using $'+state+'$    /    Eqs. '+eq,17.5,c,align='right')
    rule(970,top+61,1715,'#E5C5BC' if idx==1 else '#AECFCC')
    y=top+167
    poly([(990,y-59),(1116,y-38),(1116,y+38),(990,y+59)],'#F8DCD3',A)
    mid(1053,y-17,'FC',20,C,b=True)
    mid(1053,y+15,dim,19,C)
    wire((1116,y),(1185,y),c=A,w=1.8)
    mid(1150,y-20,r'$\tanh$',20,C)
    box(1185,y-59,178,118,coral,A)
    for j,s in enumerate(res):
        mid(1274,y+40*(j-(len(res)-1)/2),s,19.5,C)
    wire((1363,y),(1391,y),c=N)
    box(1391,top+74,324,257,W,N)
    rule(1406,top+202,1700)
    for j,(txt,math,note) in enumerate(items):
        yy=top+138+128*j
        mid(1553,yy-36,txt,17.6,N,b=True)
        mid(1553,yy,math,21,N)
        mid(1553,yy+37,note,15.7,N)
    tx(990,top+258,'Prior anchors' if idx==1 else 'Covariance baseline',17,N,True)
    box(990,top+280,373,51,G,N,5,1)
    mid(1176,top+305,r'$\Pi_0,\quad Q_{0,j}\succ0$' if idx==1 else r'$B_k\succ0$',20,N)
    wire((1363,top+305),(1391,top+305),c=N)
stage(115,1,'Prediction Modulation','h_{k-1}','13–15',r'$24\rightarrow 1+n^2$',
 [r'$\delta q_k\in(-1,1)$',r'$\Delta A_k\in(-1,1)^{n\times n}$'],
 [('Process Noise',r'$Q_{j,k}=e^{\delta q_k}Q_{0,j}$',r'Shared scale $\in(e^{-1},e)$ preserves shape'),
 ('Row-Stochastic Transition Matrix',r'$\tilde{\pi}_{ij,k}\propto\pi_{ij}^0\exp(\Delta A_{ij,k})$',r'Row-wise odds multiplier $\in(e^{-2},e^2)$')])
stage(479,2,'Update Modulation','h_k','16–17',r'$24\rightarrow 2$',
 [r'$\delta r_k\in(-1,1)^2$'],
 [('Diagonal Scaling',r'$D_k=\mathrm{diag}(\exp(\delta r_k/2))$',r'Axis-wise variance factor $\in(e^{-1},e)$'),
 ('Measurement Covariance',r'$R_k=D_k B_k D_k\succ0$','Positive definite by congruence')])
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for a,b in combinations(labels,2):
    if a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)):
        raise ValueError((a.get_text(),b.get_text()))
for t in labels:
    assert all(fig.bbox.contains(*p) for p in t.get_window_extent(renderer).get_points())
import sys
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
out.mkdir(parents=True,exist_ok=True)
for ext in ('png','pdf'):
    fig.savefig(out/('heads.'+ext),dpi=300,facecolor='white')
