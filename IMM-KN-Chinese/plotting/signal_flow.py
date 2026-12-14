"""Causal signal flow and tied readouts."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle,Circle,FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'dejavuserif','pdf.fonttype':42})
out=Path(__file__).resolve().parents[1]/'figures'
k,b,g,o='#24313E','#125787','#007C75','#B85B19'
def start(h):
    global f,a
    f,a=plt.subplots(figsize=(7.3,h/2));a.set_position([0,0,1,1]);a.set(xlim=(0,14.6),ylim=(0,h));a.axis('off')
def label(x,y,s,c=k,size=8):
    a.text(x,y,s,color=c,ha='center',va='center',fontsize=size)
def box(x,y,w,h,s,c=b,taper=0):
    a.add_patch(Polygon([(x-w/2,y-h/2),(x+w/2,y-h/2+taper),(x+w/2,y+h/2-taper),(x-w/2,y+h/2)],fc='white',edgecolor=c,lw=1.05))
    label(x,y,s,c)
def path(*v,c=k,end=True):
    x,y=zip(*v);a.plot(x[:-1],y[:-1],color=c,lw=1)
    a.add_patch(FancyArrowPatch(v[-2],v[-1],arrowstyle='-|>' if end else '-',mutation_scale=9,shrinkA=0,shrinkB=0,lw=1,color=c))
def dot(x,y):a.plot(x,y,'o',color=k,ms=2.6)
def save(name):
    for ext in ('png','pdf'):f.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.035)
    plt.close()
start(5.25)
for x,s in [(2,'Interaction'),(7.05,'Mode-conditioned filtering'),(12.25,'Fusion')]:label(x,4.94,s,b,9.6)
for x in [4.1,10.2]:a.plot([x,x],[.96,4.68],':',color='#A8BAC9')
label(1,4.18,r'$\mu_{k-1},\,\tilde{\Pi}_k$')
path((1,3.92),(1,3.47))
box(1,3,1.8,.92,'Conditional\nweights')
path((1.9,3),(2.53,3))
a.add_patch(Circle((2.88,3),.35,fc='white',ec=k));label(2.88,3,r'$\Sigma$',size=11)
label(2.85,4.18,r'$\hat{x}_i,\,P_i$');path((2.88,3.91),(2.88,3.35))
label(2.88,2.35,'Mixing')
path((3.23,3),(4.43,3));box(5.36,3,1.86,.94,'Predict\n'+r'$f_j,\ Q_{j,k}$')
path((6.29,3),(7.08,3));dot(6.67,3)
box(8.12,3,2.08,.94,'Correct\n'+r'$K_j,\ S_j$')
path((6.67,3),(6.67,4.17),(9.18,4.17));label(7.91,4.46,'Prediction only')
path((9.16,3),(9.33,3),end=False)
for x,y in [(9.22,4.17),(9.33,3),(9.94,3.5)]:a.add_patch(Circle((x,y),.055,fc=k))
path((9.94,3.5),(9.41,3.08),end=False);label(9.76,4.14,r'$m_k$')
path((9.94,3.5),(11.07,3.5));box(12.29,3.5,2.44,.97,'State fusion\n'+r'$\hat{x}_k,\ \{P_j\}$')
box(12.29,1.86,2.44,.9,'Mode posterior\n'+r'$\mu_k\propto u\,\Lambda^{m_k}$')
path((12.29,2.31),(12.29,3.01))
path((8.98,2.53),(8.98,1.86),(11.07,1.86));label(9.57,2.12,r'$\Lambda_j$')
box(6.09,1.6,3.39,.92,'Features, GRU and readouts',g)
path((6.67,2.99),(6.67,2.06),c=g);label(7.06,2.34,r'$\hat{x}_j^-$',g)
path((7.79,1.6),(8.12,1.6),(8.12,2.53),c=g);label(8.48,2.04,r'$R_k$',g)
path((3.04,1.6),(4.39,1.6));label(2.32,1.6,r'$y_k,\ m_k$')
path((13.51,3.5),(14.49,3.5))
path((13.95,3.5),(13.95,.52),(10.48,.52),c=o);dot(13.95,3.5)
box(9.85,.52,1.25,.65,r'$z^{-1}$',o)
path((9.22,.52),(1,.52),(1,2.54),c=o);label(5.2,.8,'Branch states, covariances and mode weights',o)
save('signal')
start(5.05)
for j,s in enumerate(['Observation increment','Mode innovations','Lagged fused residual','Prior mode weights','Availability mask','Log sampling gap']):
    y=4.53-j*.65; label(.35,y,'$F_'+str(j+1)+'$',b);a.text(.78,y,s,va='center',fontsize=8,color=k);path((4.36,y),(4.96,y))
box(5.42,2.91,.91,4.08,'',g,.62)
a.text(5.42,2.91,'Stack + asinh',rotation=90,va='center',ha='center',color=g,fontsize=8)
path((5.88,2.91),(6.55,2.91));box(7.46,2.91,1.82,1.25,'GRU\n24 units',b)
path((8.37,2.91),(9.36,2.91),(9.36,1.51),(10.32,1.51));dot(9.36,2.91);label(8.84,3.18,r'$h_k$')
path((9.36,2.91),(9.36,4.39),(8,4.39),c=o)
box(7.46,4.39,1.08,.67,r'$z^{-1}$',o)
path((6.92,4.39),(6.25,4.39),(6.25,3.83),(7.46,3.83),(7.46,3.54),c=o)
path((6.25,4.39),(6.25,4.95),(10.01,4.95),(10.01,3.92),(10.32,3.92),c=o);dot(6.25,4.39)
for y,w,txt,c in [(3.92,r'$1+n^2$','Prediction',b),(1.51,'2','Measurement',g)]:
    box(11.02,y,1.4,1.54,'FC\n'+w,c,.23);path((11.72,y),(12.44,y),c=c);label(12.08,y+.29,'tanh',c,7)
    label(13.48,y+.42,txt,c);label(13.48,y-.1,r'$\delta q_k,\ \Delta A_k$' if y>3 else r'$\delta r_k\in\mathbb{R}^2$',c,9)
    label(13.48,y-.65,r'$Q_{j,k},\ \tilde{\Pi}_k$' if y>3 else r'$D_k B_k D_k$',c)
label(9.03,1.02,r'$m_k=1$',g)
label(7.24,.37,' ',k,8)
label(6.02,4.64,r'$h_{k-1}$',o)
save('heads')
