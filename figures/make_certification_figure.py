"""Deterministic vector figure from the previously locked binary and V16 reports."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from zipfile import ZipFile

with ZipFile(Path(__file__).resolve().parents[1]/'two-pass-parity-cpu-evidence-v1.zip') as archive:
    def read(path):
        return json.loads(archive.read('two-pass-parity-cpu-evidence-v1/experiments/parity_learning/a4/'+path))
    b = read('direct_binary_challenge/summary.json')['iid']
    o = read('ordinary_challenge/paired_stats.json')['statistics']['iid']
    oc = read('ordinary_challenge/certificates.json')
    n = read('ordinary_native_supplement/paired_stats.json')['statistics']['iid']
    r = read('ordinary_rnn_supplement/paired_stats.json')['statistics']['iid']
# Label, exact all-length certificates /12, measured long IID accuracy.
B=[('Set8, exact loss', b['set8_iid_dp']['certificates']['PASS'],b['set8_iid_dp']['accuracy']),('DeepRaw8, exact loss',b['deepraw8_iid_dp']['certificates']['PASS'],b['deepraw8_iid_dp']['accuracy']),('Set8, sampled gradient',b['set8_iid_score']['certificates']['PASS'],b['set8_iid_score']['accuracy']),('Serial RNN',b['rnn_iid']['certificates']['PASS'],b['rnn_iid']['accuracy']),('Set8, continuous',0,b['set8_iid_continuous']['accuracy']),('Dense native model',0,b['dense_native_iid']['accuracy'])]
O=[]
for label,k,src,passed in [('Set8, exact sparse','set8_forward_dp',o,None),('Set8, fixed support','set8_constant3_dp',o,None),('DeepRaw8, exact loss','deepraw8_forward_dp',o,None),('Set8, exact IID','set8_iid_dp',o,None),('Set8, sampled gradient','set8_forward_score',o,None),('Dense native model','native16',n,0),('Learned sum/mean','pool16',n,0),('Serial RNN','rnn_forward',r,0)]:
 if passed is None:passed=sum(v[k]['status']=='PASS' for v in oc.values())
 O.append((label,passed,src[k]['mean']))
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(10.1,3.85),gridspec_kw={'wspace':0.82})
for ax,data,title in zip(axs,[B,O],['(a) Raw bits','(b) Opaque lexical roles']):
 y=np.arange(len(data));q=np.array([i[1]/12*100 for i in data]);a=np.array([i[2]*100 for i in data]);
 ax.barh(y+.17,a,height=.28,color='#8ab4d4',label='Long IID accuracy');ax.barh(y-.17,q,height=.28,color='#1f596b',label='All-length certified fits');ax.set_yticks(y,[i[0] for i in data]);ax.invert_yaxis();ax.set_xlim(0,113);ax.set_xticks([0,25,50,75,100]);ax.set_xticklabels(['0','25','50','75','100']);ax.set_xlabel('Percent');ax.set_title(title,loc='left',fontweight='bold',pad=10);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.16)
 for i,(_,k,p) in enumerate(data):
  ax.text(q[i]+1.5,i-.17,f'{k}/12',va='center',fontsize=8,color='#1f596b');ax.text(a[i]+1.5,i+.17,f'{p*100:.1f}',va='center',fontsize=8,color='#3b5f7c')
 ax.tick_params(axis='y',length=0);ax.axvline(50,color='#899399',linestyle='--',linewidth=.75,alpha=.7)
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='lower center',frameon=False,bbox_to_anchor=(.50,.008));fig.subplots_adjust(left=.16,right=.97,bottom=.18,top=.88);fig.savefig(Path(__file__).with_name('certification_vs_accuracy.pdf'),bbox_inches='tight',metadata={'Title':'Observed long-input accuracy and exact all-length certification','Creator':'Locked experiment figure'})
