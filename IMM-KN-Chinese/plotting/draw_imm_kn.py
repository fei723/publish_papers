"""Compact IMM-KN figures. Python 3.9+, matplotlib only.
Run: python draw_imm_kn.py --out figures
F3 in this manuscript is the buffered fused correction (legacy code key f4).
No model code or data required. The drawings follow the compact V3 forward pass.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams.update({"font.family":"DejaVu Serif","mathtext.fontset":"stix",
                     "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"path",
                     "axes.unicode_minus":False,"savefig.facecolor":"white"})
INK="#172e45"
BLUE="#184f90"
TEAL="#056961"
OCHRE="#914a17"
MUTE="#465d74"
BORDER="#93a6ba"
FILL={INK:"#f2f5f9",BLUE:"#edf4fd",TEAL:"#eaf6f2",OCHRE:"#fff3e6",MUTE:"#f6f8fb"}
W=1200
class Sheet:
    def __init__(self,name,height,widths,titles):
        self.name=name
        self.fig=plt.figure(figsize=(W/100,height/100))
        self.ax=self.fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(height,0))
        self.ax.axis("off")
        self.check=[]
        self.zones=[]
        x=10
        for i,(w,title) in enumerate(zip(widths,titles)):
            self.zones.append((x+18,w-36))
            self.rect(x,10,w,height-78,BORDER,"white",True)
            self.txt(x+w/2,39,title,21,INK,True,limit=w-14)
            self.ax.plot([x+14,x+w-14],[64,64],color="#c3cfdb",lw=.85)
            x+=w+40
        assert x==1230
        self.height=height

    def rect(self,x,y,w,h,edge,face,dash=False):
        self.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=8",
            fc=face,ec=edge,lw=1 if dash else 1.2,linestyle=(0,(5,4)) if dash else "-",
            zorder=0 if dash else 2))
    def txt(self,x,y,label,size=19,c=INK,bold=False,limit=None,bg=False):
        t=self.ax.text(x,y,label,va="center",ha="center",fontsize=.72*size,
                  weight="bold" if bold else "normal",color=c,zorder=6,
                  bbox=dict(facecolor="white",edgecolor="none",pad=1) if bg else None)
        if limit:self.check.append((t,limit))
    def box(self,z,y,h,title,*lines,c=BLUE,xw=None):
        x,w=self.zones[z] if xw is None else xw
        self.rect(x,y,w,h,c,FILL[c])
        step=min(44 if len(lines)==1 and h>100 else 33,(h-15)/(1+len(lines)))
        if len(lines)==1 and r"\dfrac" in str(lines[0]):
            step=43
        elif len(lines)==1 and r"\sum" in str(lines[0]):
            step=37
        if title in ("Fused estimate","State fusion"):step=36
        top=y+h/2-len(lines)*step/2
        self.txt(x+w/2,top,title,19.5,c,True,w-16)
        for i,l in enumerate(lines):
            if isinstance(l,tuple):l,size=l
            else:size=19 if r"\dfrac" in l else 22 if '$' in l else 18
            self.txt(x+w/2,top+step*(i+1),l,size,INK,limit=w-16)
        return (x,y,w,h)
    def arrow(self,*pts,c=INK,dash=False):
        if len(pts)>2:
            x,y=zip(*pts[:-1])
            self.ax.plot(x,y,color=c,lw=1.4,ls=(0,(5,3)) if dash else "-",zorder=3)
        self.ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle="-|>",
            mutation_scale=11,shrinkA=0,shrinkB=1,lw=1.4,color=c,
            linestyle=(0,(5,3)) if dash else "-",zorder=4))
    def down(self,z,a,b,**kw):
        x,w=self.zones[z];self.arrow((x+w/2,a),(x+w/2,b),**kw)
    def across(self,z,y,rev=False,**kw):
        x,w=self.zones[z];pts=((x+w,y),(self.zones[z+1][0],y))
        self.arrow(*(pts[::-1] if rev else pts),**kw)
    def dot(self,x,y,c=INK):
        self.ax.add_patch(Circle((x,y),4,fc=c,ec="white",lw=.6,zorder=5))
    def foot(self,label):
        self.txt(600,self.height-31,label,18,MUTE,limit=1155)
    def save(self,out,pdf):
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        for t,w in self.check:
            actual=t.get_window_extent(renderer).width
            if actual>w:
                t.set_fontsize(t.get_fontsize()*w/actual*.98)
                if t.get_fontsize()<10:print("Small text:",self.name,t.get_text(),t.get_fontsize())
        for ext in ("pdf","svg","png"):
            self.fig.savefig(out/(self.name+"."+ext),dpi=300)
        pdf.savefig(self.fig)
        plt.close(self.fig)

def overall():
    s=Sheet("fig1_overall_imm_kn",848,[340,410,350],
            ["Neural parameter learning","Model-based filter  "+r"$j$","Mode update and fusion"])
    s.box(0,89,78,"Recurrent memory",r"$h_{k-1}\in\mathbb{R}^{24}$")
    s.down(0,167,199,c=BLUE)
    s.box(0,199,99,"Prediction head",r"$\delta q_k,\ \Delta A_k\ \leftarrow\ h_{k-1}$",r"$Q_{j,k},\ \widetilde{\Pi}_k$")
    s.box(1,89,78,"Previous mode bank",r"$\{\hat x_{i,k-1},P_{i,k-1},\mu_{i,k-1}\}_{i=1}^{n}$",c=TEAL)
    s.down(1,167,199)
    s.across(0,246,c=BLUE)
    s.box(1,199,99,"Interaction and prediction",r"$w_{i\mid j}\ \longrightarrow\ \bar x_j,\ \bar P_j$",
          r"$\hat x_j^-=A_j\bar x_j,\quad P_j^-=A_j\bar P_jA_j^{\top}+Q_{j,k}$",c=TEAL)
    s.down(1,298,332)
    s.box(1,332,90,"Position innovation",r"$\nu_{j,k}=y_k-H_j\hat x_j^-$",c=TEAL)
    s.across(0,379,True,c=TEAL)
    s.txt(370,362,r"$\nu_j,u_j$",18,TEAL,bg=True)
    s.box(0,332,90,"Causal features",r"$b_k=\mathrm{asinh}([F_1,\ldots,F_6])$")
    s.down(0,422,458,c=BLUE)
    s.box(0,458,123,"Shared GRU and R head",r"$h_k=\mathrm{GRUCell}(b_k,h_{k-1})$",
          r"$R_k=D_k B_k D_k$",("Shared across all modes",16),c=OCHRE)
    s.down(1,422,458)
    s.across(0,516,c=OCHRE)
    s.txt(370,500,r"$R_k$",19,OCHRE,bg=True)
    s.box(1,458,123,"Gain for a valid observation",r"$S_j=H_jP_j^-H_j^\top+R_k^{\rm eff}$",
          r"$K_j=P_j^-H_j^\top S_j^{-1}$",c=TEAL)
    s.down(1,581,614)
    s.box(1,614,135,"Availability gate",r"$m_k=1:\quad\hat x_j=\hat x_j^-+K_j \nu_j$",
          r"$P_j=J_jP_j^-J_j^\top+K_jR_k^{\rm eff}K_j^\top$",
          r"$m_k=0:\quad(\hat x_j,P_j)=(\hat x_j^-,P_j^-)$",c=TEAL)
    s.box(0,614,135,"Measurement policy","If position is missing,",
          "skip its correction and", "retain the covariance base.",c=MUTE)
    s.across(0,684,c=MUTE)
    s.txt(370,666,r"$m_k$",18,MUTE,bg=True)
    s.box(2,89,101,"Predictive mode weights",r"$u_{j,k}$",("Before the position update",17),c=MUTE)
    s.down(2,190,237)
    s.box(2,237,114,"Gaussian score",r"$m_k=1:\ \Lambda_j=\mathcal{N}(\nu_j;0,S_j)$",
          r"$m_k=0:\ \Lambda_j=1$",c=TEAL)
    s.arrow((782,476),(820,476),(820,295),(858,295),c=TEAL)
    s.txt(820,384,r"$\nu_j,S_j$",18,TEAL,bg=True)
    s.down(2,351,405)
    s.box(2,405,112,"Posterior probabilities",
          r"$\mu_{j,k}=\dfrac{u_{j,k}\Lambda_j}{\sum_i u_{i,k}\Lambda_i}$",c=TEAL)
    s.down(2,517,614)
    s.across(1,670,c=TEAL)
    s.txt(820,653,r"$\hat x_j,P_j$",18,TEAL,bg=True)
    s.box(2,614,135,"State fusion",r"$\hat x_k=\sum_j\mu_{j,k}\hat x_{j,k}$",
          r"$\mathrm{Outputs:}\quad\hat x_k,\ \mu_k$",("Retain each mode covariance",16),c=TEAL)
    s.arrow((1015,749),(1015,795),(19,795),(19,129),(28,129),c=MUTE,dash=True)
    s.txt(550,795,r"Next slot: memory, mode bank, adaptive base and feature history",17,MUTE,bg=True)
    s.foot(r"$J_j=I-K_jH_j$.  Linear notation is shown. NCLT uses EKF propagation and a circular mean for heading.")
    return s

def transition():
    s=Sheet("fig2_transition_residual_unit",533,[312,394,394],
            ["Stored information","Transition correction","Interaction weights"])
    s.box(0,91,84,"Previous memory",r"$h_{k-1}\in\mathbb{R}^{24}$")
    s.across(0,133,c=BLUE)
    s.box(1,91,84,"Transition logits",r"$\Delta A_k=\mathrm{reshape}_{n\times n}[\tanh(W_A h_{k-1}+b_A)]$")
    s.box(0,215,89,"Nominal transitions",r"$\Pi_0=[\pi^0_{ij}]\in\mathbb{R}^{n\times n}$",c=MUTE)
    s.across(0,260)
    s.down(1,175,215,c=BLUE)
    s.box(1,215,89,"Add in log space",r"$a_{ij}=\log \pi^0_{ij}+\Delta A_{ij,k}$")
    s.down(1,304,345,c=BLUE)
    s.box(1,345,92,"Row-wise softmax",r"$\tilde{\pi}_{ij,k}=\mathrm{softmax}(a_{i,:})_j$")
    s.box(0,345,92,"Previous probabilities",r"$\mu_i^{\rm in},\quad\sum_i\mu_i^{\rm in}=1$",c=MUTE)
    s.across(1,389,c=BLUE)
    s.arrow((166,437),(166,477),(1014,477),(1014,437),c=MUTE)
    s.txt(582,477,r"Source-mode probabilities  $\mu_i^{\rm in}$",17,MUTE,bg=True)
    s.box(2,345,92,"Joint mode mass",r"$p_{ij}=\mu_i^{\rm in}\,\tilde{\pi}_{ij,k}$",c=TEAL)
    s.down(2,345,304,c=TEAL)
    s.box(2,215,89,"Destination probability",r"$c_j=\sum_i p_{ij}$",c=TEAL)
    s.down(2,215,175,c=TEAL)
    s.box(2,91,84,"Mixing probabilities",r"$w_{i\mid j}=p_{ij}/c_j,\quad\sum_i w_{i\mid j}=1$",c=TEAL)
    s.foot(r"Each row describes transitions from mode $i$.  NCLT reuses $\widetilde{\Pi}_k$ across five substeps and recomputes the weights.")
    return s

def features():
    s=Sheet("fig3_causal_features_gru",652,[436,300,364],
            ["Causal input groups","Feature encoding","Recurrent computation"])
    rows=[
        ("Observation difference",r"$(y_k-y_{\rm last})/g_k$","2"),
        ("Raw position innovations",r"$[y_k-H_j\hat x_{j,k}^-]_{j=1}^{n}$","2n"),
        ("Previous fused correction",r"$\mathcal{P}(\hat x_{k-1})-x^{\rm ref}_{k-1}$","4"),
        ("Pre-update mode probabilities",r"$[u_{1,k},\ldots,u_{n,k}]$","n"),
        ("Position availability",r"$m_k\in\{0,1\}$","1"),
        ("Observation interval",r"$\log(1+g_k)$","1")]
    for i,(title,expr,dim) in enumerate(rows):
        y=82+82*i
        s.rect(28,y,400,70,BLUE,FILL[BLUE])
        s.txt(60,y+35,r"$F_%d$"%(i+1),23,BLUE)
        s.txt(228,y+19,title,17,INK,True,262)
        s.txt(228,y+49,expr,20,INK)
        s.txt(390,y+35,"$"+dim+"$",20,BLUE)
        s.arrow((428,y+35),(466,y+35),c=BLUE)
    s.ax.plot([466,466],[117,527],lw=1.5,c=BLUE)
    s.dot(466,322,BLUE)
    s.arrow((466,322),(504,322),c=BLUE)
    s.box(1,88,123,"Validity rule",r"$m_k=0\ \Rightarrow\ F_1=F_2=0$",
          ("Keep the availability flag",16),("and the elapsed interval.",16),c=MUTE)
    s.down(1,211,264,c=MUTE)
    s.box(1,264,116,"Concatenate",r"$d=8+3n$",r"$z_k=[F_1;\ldots;F_6]$")
    s.down(1,380,433,c=BLUE)
    s.box(1,433,121,"Elementwise scaling",r"$b_k=\mathrm{asinh}(z_k)$",("No learned input layer",17))
    s.across(1,492,c=BLUE)
    s.box(2,433,121,"Shared GRU cell",r"$h_k=\mathrm{GRUCell}(b_k,h_{k-1})$",r"$h_k\in\mathbb{R}^{24}$")
    s.down(2,433,380,c=BLUE)
    s.box(2,264,116,"Current hidden state",r"$h_k\ \longrightarrow\ R_k$",r"$h_k\ \longrightarrow\ (Q_{j,k+1},\widetilde{\Pi}_{k+1})$")
    s.arrow((1172,325),(1182,325),(1182,578),(905,578),(905,554),c=BLUE,dash=True)
    s.txt(1046,578,r"Delay by one slot",16,BLUE,limit=240,bg=True)
    s.box(2,88,123,"Input dimensions",r"$n=2:\quad 14\ \mathrm{inputs}$",r"$n=4:\quad 20\ \mathrm{inputs}$",c=MUTE)
    s.foot(r"$g_k$ counts slots since the last valid observation.  $\mathcal{P}$ maps a state to planar position and velocity; $x^{\rm ref}$ is the planar forecast.")
    return s

def heads():
    s=Sheet("fig4_shared_gru_residual_heads",665,[297,380,423],
            ["Shared memory","Bounded residual heads","Filter parameters"])
    s.box(0,90,119,"Previous state",r"$h_{k-1}\in\mathbb{R}^{24}$",("Before prediction",17))
    s.box(0,268,131,"Current inputs",r"$b_k\in\mathbb{R}^{8+3n}$",("After model prediction",17),c=MUTE)
    s.down(0,399,458)
    s.box(0,458,112,"GRU cell",r"$h_k=\mathrm{GRUCell}(b_k,h_{k-1})$",("One update per slot",17))
    s.arrow((53,209),(53,237),(19,237),(19,511),(28,511),c=BLUE,dash=True)
    s.across(0,147,c=BLUE)
    s.box(1,90,119,"Prediction head",r"$[\delta q_k;\,\mathrm{vec}(\Delta A_k)]$",
          r"$=\tanh(W_p h_{k-1}+\beta_p)$",("Linear map: 24 to 1 + n²",17))
    s.across(1,147,c=BLUE)
    s.box(2,90,119,"Process covariance",r"$Q_{j,k}=\exp(\delta q_k)\,Q_{0,j}$",("One scale shared by all modes",17),c=TEAL)
    s.arrow((709,184),(747,184),(747,330),(785,330),c=BLUE)
    s.box(2,268,131,"Transition probabilities",r"$\widetilde{\Pi}_k=\mathrm{softmax}_{\rm row}(\log\Pi_0+\Delta A_k)$",
          ("One row per source mode",17),c=TEAL)
    s.box(1,268,131,"Adaptive covariance base",r"$B_k\in\mathbb{R}^{2\times 2}$",("Updated after valid positions",17),("by innovation matching",17),c=MUTE)
    s.across(0,513,c=OCHRE)
    s.box(1,458,112,"Measurement head",r"$\delta r_k=\tanh(W_r h_k+\beta_r)$",("Linear map: 24 to 2",17),c=OCHRE)
    s.across(1,513,c=OCHRE)
    s.arrow((529,399),(529,429),(858,429),(858,458),c=MUTE)
    s.txt(692,429,r"$B_k$",19,MUTE,bg=True)
    s.box(2,458,112,"Position covariance",r"$D_k=\mathrm{diag}(\exp(\delta r_k/2))$",
          r"$R_k=D_k B_k D_k$",c=OCHRE)
    s.foot(r"The two axes have separate variance multipliers in $(e^{-1},e)$.  NCLT applies additional robust weighting before the position update.")
    return s

def parallel():
    s=Sheet("fig5_parallel_imm_kn",700,[310,432,358],
            ["Shared parameters","Parallel model bank","Posterior fusion"])
    s.box(0,92,117,"Interaction weights",r"$w_{i\mid j},\quad c_j$",("Computed from the full bank",16),c=BLUE)
    s.box(0,257,117,"Process noise",r"$Q_{j,k}=e^{\delta q_k}Q_{0,j}$",("Mode-specific nominal priors",16))
    s.box(0,447,137,"Position update",r"$y_k,\quad R_k^{\rm eff},\quad m_k$",
          ("A missing position leaves",16),("each local prior unchanged.",16),c=OCHRE)
    for y in [154,317,522]:
        s.arrow((302,y),(340,y))
        s.dot(340,y)
    s.ax.plot([340,340],[150,522],lw=1.6,color=INK)
    for i,y in zip(['1','2','n'],[88,251,456]):
        s.box(1,y,133,"Mode  "+r"$"+i+r"$",("Mix    →    Predict    →    Correct",18),
              r"$\hat x_{"+i+r",k},\quad P_{"+i+r",k},\quad \Lambda_{"+i+r",k}$",c=TEAL)
        s.arrow((340,y+66),(378,y+66))
        s.ax.plot([774,812],[y+66,y+66],color=TEAL,lw=1.5)
        s.dot(812,y+66,TEAL)
    s.txt(576,418,r"$\vdots$",30,TEAL)
    s.ax.plot([812,812],[154,522],color=TEAL,lw=1.5)
    s.arrow((812,154),(850,154),c=TEAL)
    s.box(2,92,117,"Mode probabilities",r"$\mu_{j,k}=\dfrac{u_{j,k}\Lambda_{j,k}}{\sum_i u_{i,k}\Lambda_{i,k}}$",c=TEAL)
    s.down(2,209,257,c=TEAL)
    s.box(2,257,117,"Fused estimate",r"$\hat x_k=\sum_j\mu_{j,k}\hat x_{j,k}$",("Circular mean for heading",16),c=TEAL)
    s.down(2,374,447,c=TEAL)
    s.box(2,447,137,"Persistent state",r"$\{\hat x_{j,k},P_{j,k},\mu_{j,k}\}_{j=1}^{n}$",
          ("Store the fused correction",16),("for the next input group "+r"$F_3$.",16),c=MUTE)
    s.arrow((1011,584),(1011,645),(19,645),(19,149),(28,149),c=MUTE,dash=True)
    s.txt(562,645,"Mode-bank feedback to the next interaction",17,MUTE,bg=True)
    s.foot(r"CV/CT: CV and CT.   NCLT: STOP, CV, CA and CT.   Wheel and IMU updates continue during GPS outages.")
    return s

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("figures"))
    out=parser.parse_args().out
    out.mkdir(exist_ok=True,parents=True)
    with PdfPages(out/"IMM_KN_architecture.pdf") as pdf:
        for draw in (overall,transition,features,heads,parallel):
            draw().save(out,pdf)

if __name__=="__main__":
    main()

