"""The twelve relative-log prototypes and the one-site boundary correction."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':9})
fig,ax = plt.subplots(figsize=(8,2.12))
ax.set(xlim=(-1.75,18),ylim=(-1.4,4.35))
ax.axis('off')
ink = '#172c45'
colors = {1:'#115968',0:'#f2cb83',-1:'#e5edf4'}
rows = [(1,-1,-1),(1,0,-1),(1,1,-1),(0,1,-1)]


def col(i,x,label):
    ax.text(x+.5,3.22,label,ha='center',color=ink)
    for b in range(3):
        v = rows[i%4][(b-i//4)%3]
        ax.add_patch(Rectangle((x,2-b),.97,.96,facecolor=colors[v]))
        ax.text(x+.48,2.47-b,str(v).replace('-','−'),ha='center',va='center',
                color='white' if v==1 else ink)


ax.text(-1.65,3.92,'A   Ordered coordinates by phase',weight='bold',color=ink)
for i in range(12):
    col(i,i+.13*(i//4),i)
for j in range(3):
    ax.text(-.32,2.47-j,f'$x_{j}$',ha='right',va='center',color=ink)
ax.text(-1.65,-.75,'Each block of four rotates the same offsets by one bucket.',color=ink)
ax.plot([12.65]*2,[-1,4.15],color='#a4b6c2',linewidth=.65)
ax.text(12.95,3.92,'B   Three unit masses',weight='bold',color=ink)
col(4,13.5,'Original')
col(3,16.3,'Left guard')
ax.annotate('',xy=(16.15,1.5),xytext=(14.6,1.5),arrowprops=dict(arrowstyle='->',color=ink))
ax.text(15.4,-.75,'Phase 4 to phase 3',ha='center',color=ink)
fig.savefig(Path(__file__).with_name('phases.pdf'),bbox_inches='tight',pad_inches=.04)
