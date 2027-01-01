# Redraws the CD diagram (average ranks and CD copied from artifacts/taskD/statistics.json) and crops the Grad-CAM figure for the report.
import json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
U='../../artifacts/'   # run from reports/report: python figs/make_report_figs.py
ranks={"M9 ResNet18 emb.+SVM":1.2,"M8 ResNet18":1.8,"M1 Softmax L1":3.8,"Ord. Frank–Hall":4.4,"M5 PCA+SVM":5.3,
"M7 PyTorch MLP":5.8,"M4 SVM-RBF (OvO)":5.9,"M6 XGBoost":8.0,"M7 NumPy MLP":9.2,"M2 KNN (cosine)":10.2,"M3 Tree (entropy)":10.4}
cd=6.7515
names=sorted(ranks,key=ranks.get); k=len(names)
fig,ax=plt.subplots(figsize=(5.6,2.7)); ax.set_xlim(0.2,12.4); ax.set_ylim(-6.8,1.6); ax.axis('off')
X=lambda r:12-r+0.2
ax.plot([X(1),X(11)],[0,0],'k',lw=1)
for r in range(1,12):
    ax.plot([X(r)]*2,[0,0.15],'k',lw=1); ax.text(X(r),0.3,str(r),ha='center',fontsize=8)
ax.plot([X(1),X(1+cd)],[1.15,1.15],color='#c0392b',lw=2); ax.text((X(1)+X(1+cd))/2,1.3,f'CD = {cd:.2f}',ha='center',fontsize=8,color='#c0392b')
left=names[:6]; right=names[6:]
for i,n in enumerate(left):
    y=-1.3-0.85*i; r=ranks[n]; ax.plot([X(r),X(r),X(1)+0.15],[0,y,y],'k',lw=0.7); ax.text(X(1)+0.2,y,f'{n} ({r:.1f})',va='center',fontsize=7.8)
for i,n in enumerate(right):
    y=-1.3-0.85*i; r=ranks[n]; ax.plot([X(r),X(r),X(11)-0.15],[0,y,y],'k',lw=0.7); ax.text(X(11)-0.2,y,f'({r:.1f}) {n}',va='center',ha='right',fontsize=7.8)
# cliques: maximal runs with rank span < cd
rs=[ranks[n] for n in names]; cl=[]
for i in range(k):
    j=max(j for j in range(i,k) if rs[j]-rs[i]<cd)
    if j>i and not any(a<=i and j<=b for a,b in cl): cl.append((i,j))
for t,(a,b) in enumerate(cl):
    y=-0.28-0.28*t; ax.plot([X(rs[a])+0.05,X(rs[b])-0.05],[y,y],color="#2c5f9e",lw=2.2)
fig.tight_layout(); fig.savefig('figs/cd_diagram.pdf'); print(cl)
im=Image.open(U+'explain/gradcam_P2_M8_resnet18.png'); W,H=im.size; print(W,H)
