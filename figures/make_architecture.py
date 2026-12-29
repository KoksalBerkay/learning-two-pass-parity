#!/usr/bin/env python3
"""Vector schematic of the fixed inference graph and discrete expected-loss training."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'mathtext.fontset':'dejavusans','pdf.fonttype':42})
fig, ax = plt.subplots(figsize=(7.1,3.95)); ax.set(xlim=(0,12),ylim=(0,6.3)); ax.axis('off')
ink='#172c45'; blue='#e2eef8'; gold='#fdf0d8'; teal='#e0f0ea'
def box(x,y,w,h,body,face,fs=9):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07,rounding_size=0.09',facecolor=face,edgecolor=ink,linewidth=.9));ax.text(x+w/2,y+h/2,body,ha='center',va='center',color=ink,fontsize=fs,linespacing=1.35)
def arrow(x,y,x2,y2,style='-',lw=1):
 ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=12,color=ink,linewidth=lw,linestyle=style,shrinkA=1,shrinkB=1))
ax.text(.3,6.02,'TRAINING: integrate over shared lexical tables',weight='bold',color=ink)
box(.3,4.2,2.4,1.05,'raw word $x$\nterminal label $y$',blue)
box(3.2,4.2,2.4,1.05,'lexical logits $\\eta$\n$m_v\\in\\{1,2,3,4\\}$',gold)
box(6.1,4.2,2.45,1.05,'mass distribution\nexact DP',gold,8.5)
box(9.05,4.2,2.65,1.05,'$\\mathbb{E}_m[\\mathrm{BCE}(y,\\ell_m)]$\nupdate $\\eta,\\psi$',teal,8.6)
for a,b in [(5.6,6.1),(8.55,9.05)]:arrow(a,4.73,b,4.73)
ax.plot([1.5,1.5,7.325],[4.2,3.97,3.97],color=ink,lw=.85)
arrow(7.325,3.97,7.325,4.2,lw=.85)
ax.plot([1.5,1.5,10.375],[5.25,5.52,5.52],color=ink,lw=.85,linestyle='--')
arrow(10.375,5.52,10.375,5.25,style='--',lw=.85)
ax.text(7.4,5.56,'terminal label',ha='center',va='bottom',fontsize=8,color=ink)
ax.plot([.3,11.7],[3.75,3.75],color='#9aabb9',linewidth=.75)
ax.text(.3,3.45,'DEPLOYMENT: one MAP table, two shared endpoint queries',weight='bold',color=ink)
box(.3,1.35,2.23,1.55,'tokens + PE\nMAP masses\n$\\hat{m}_v=\\arg\\max_a p_{v,a}$',blue,8.4)
box(3.05,1.35,2.5,1.55,'Pass 1\nlog-mass keys\nreciprocal values\n$R=n/S$',gold,8.5)
box(6.08,1.35,2.55,1.55,'Pass 2\nGaussian scores\n$z_b=\\sum_{i\\;\\mathrm{mod}\\;3=b}P_i$',gold,8.2)
box(9.15,1.35,2.55,1.55,'learned symmetric\ntwo-stage reader\n$\\ell_\\psi(z,R)$',teal,8.5)
for a,b in [(2.53,3.05),(5.55,6.08),(8.63,9.15)]:arrow(a,2.13,b,2.13)
# A thin line encodes identical fixed input K/V memory for both endpoint queries.
ax.plot([1.415,1.415,7.355],[1.35,.72,.72],color=ink,lw=.9)
arrow(7.355,.72,7.355,1.35)
ax.text(4.65,.40,'same fixed raw key/value memory',ha='center',color=ink,fontsize=8)
# Annotate R bypass rather than seeming to discard it on Pass 2.
ax.plot([4.3,4.3,10.425],[2.90,3.10,3.10],color=ink,lw=.85,linestyle='--')
arrow(10.425,3.10,10.425,2.90,style='--',lw=.85)
ax.text(7.35,3.14,'$R$ skip',ha='center',va='bottom',fontsize=8,color=ink)
fig.savefig(Path(__file__).with_name('architecture.pdf'),bbox_inches='tight',pad_inches=.05);plt.close(fig)
