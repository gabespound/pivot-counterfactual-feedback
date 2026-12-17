"""Generate publication figures and compact plotting data from public evidence."""
import sys, csv, io, json, math
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

repo=Path(__file__).resolve().parents[1]
output=repo/'paper/figures'
output.mkdir(exist_ok=True,parents=True)
stats=repo/'stats'
a=json.loads((stats/'audit.json').read_text())
with ZipFile(sys.argv[1]) as z:
    def read_csv(n):
        return list(csv.DictReader(io.StringIO(z.read('runs/study2/'+n+'.csv').decode())))
    all_s,b,c,prices=[read_csv(f) for f in ('summary','by_block_seed','contrasts','costs')]
def prim(r):
    return (r["split"],r["regime"],r["menu"])==("test","capacity","unseen")
def save_csv(n,rows):
    with (stats/(n+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
cf,term='counterfactual','terminal'
sm={(r["size"],r['method']):r for r in all_s if prim(r)}
values=[r for r in b if prim(r) and r['size']=='1.5B' and r['method'] in (cf,term)]
save_csv('primary_by_block_seed',values)
save_csv('primary_summary',list(sm.values()))
save_csv('regret_contrasts',[r for r in c if r['metric']=='expected_regret' and (prim(r) or r['id']=='counterfactual-terminal')])
ink='#173249'; teal='#006E68'; warm='#AA492A'; light='#D6E2E6'; blue='#406590'; gray='#566D7D'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'axes.labelsize':8.4,'text.color':ink,'axes.labelcolor':ink,
     'xtick.color':gray,'ytick.color':ink,'xtick.labelsize':8,'ytick.labelsize':8.4,'axes.edgecolor':light,
     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
     'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'pdf.compression':9,'axes.titlepad':8})
def finish(fig,n):
    fig.savefig(output/(n+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def head(ax,s):
    ax.set_title(s,loc='left',weight='bold',fontsize=9.3,color=ink)
def hgrid(ax):
    ax.grid(axis='x',color=light,linewidth=.55)
fig,ax=plt.subplots(figsize=(6.5,1.62))
fig.subplots_adjust(left=.20,right=.98,bottom=.24,top=.81)
for y,lab,metric in [(1,'Observed','expected_regret'),(0,'Reassigned','shuffled_regret')]:
    l,h=[float(sm['1.5B',m][metric])*100 for m in [cf,term]]
    ax.plot((l,h),(y,y),color='#A6BCC4',lw=2,zorder=1)
    for x,color,marker,align,dx in [(l,teal,'o','right',-.28),(h,warm,'s','left',.28)]:
        ax.scatter(x,y,s=36,marker=marker,color=color,zorder=2)
        ax.text(x+dx,y,f'{x:.2f}',ha=align,va='center',color=color,fontweight='bold')
    ax.text((l+h)/2,y+.10,'−%.2f'%(h-l),ha='center',va='bottom',fontsize=8)
ax.set(xlim=(6,18),xticks=np.arange(6,19,2),ylim=(-.47,1.62),yticks=[1,0],yticklabels=['Observed','Reassigned'])
hgrid(ax)
fig.text(.012,.905,'Expected regret in points',weight='bold',fontsize=9.5)
fig.legend(handles=[Line2D([],[],marker=m,ls='',markersize=6,color=col,label=lab) for lab,m,col in [('Expected utility','o',teal),('Terminal','s',warm)]],ncol=2,loc='upper right',bbox_to_anchor=(.989,1.01),frameon=False,handlelength=.9,columnspacing=1.4)
finish(fig,'reassignment')
fig,axs=plt.subplots(1,2,figsize=(6.5,2.2),gridspec_kw={'width_ratios':[1.16,1]})
fig.subplots_adjust(left=.066,right=.979,bottom=.23,top=.805,wspace=.42)
x=axs[0]
def avg(d):
    return 100*math.fsum(d)/len(d)
def gap(rows):
    return avg([float(r['expected_regret']) for r in rows if r['method']==cf])-avg([float(r['expected_regret']) for r in rows if r['method']==term])
byblock=sorted((gap([r for r in values if r["block"]==name]),name) for name in sorted({r['block'] for r in values}))
save_csv('block_deltas',[dict(block=n,regret_delta_points=d) for d,n in byblock])
u=np.array([w for w,n in byblock])
x.bar(range(1,37),u,width=.78,color=[teal if t<0 else warm for t in u],zorder=2)
x.axhline(0,color=ink,lw=.7)
x.axhline(gap(values),color=ink,lw=.95,ls='--',zorder=3)
x.set(xlim=(0,37),ylim=(-11.7,2.2),xticks=[1,12,24,36],yticks=[-10,-5,0],xlabel='Workload block, sorted by effect')
x.grid(axis='y',lw=.6,color=light)
head(x,'A   Paired differences by block')
x=axs[1]
for k,s in enumerate(sorted({int(r['seed']) for r in values},reverse=True)):
    w=gap([r for r in values if int(r['seed'])==s])
    x.plot([w,0],[k,k],lw=1.8,color=light)
    x.scatter(w,k,s=22,color=teal)
    x.text(w+.34,k,('%.2f'%w).replace('-','−'),va='center',fontsize=7.7)
x.set(ylim=(-.55,4.55),yticks=range(5),yticklabels=['505','404','303','202','101'],xlim=(-11.7,.2),xticks=[-10,-5,0],xlabel='Regret difference (points)')
x.axvline(0,color=ink,lw=.7)
hgrid(x)
head(x,'B   By training seed')
finish(fig,'blocks')
fig,axs=plt.subplots(1,2,figsize=(6.5,2.43),gridspec_kw={'width_ratios':[1,1.05]})
fig.subplots_adjust(left=.121,right=.975,bottom=.216,top=.774,wspace=.52)
m=['terminal','counterfactual','composition','win']
labels=['Terminal','EU','Matched','Win']
x=axs[0]
color=[warm,teal,blue,gray]
for j,v in enumerate(m):
    y=3-j
    pct=100*float(sm['1.5B',v]['ship'])
    x.barh(y,pct,color=color[j],height=.53)
    x.text(pct+1,y,f'{pct:.2f}%',va='center',fontsize=7.9)
x.set(ylim=(-.6,3.6),xlim=(0,46),xticks=[0,10,20,30,40],yticks=range(4),yticklabels=labels[::-1],xlabel='Direct deployments (%)')
head(x,'A   First action')
hgrid(x)
x=axs[1]
for j,v in enumerate(m):
    y=3-j
    base=100*a['primary_scope'][v]['conflict_agreement']
    restricted=100*a['post_hoc_neither_is_deploy']['agreement'][v]
    x.plot([base,restricted],[y,y],color='#9AB3BD',lw=1.5)
    x.scatter(base,y,color=color[j],marker='o',s=32,zorder=3)
    x.scatter(restricted,y,edgecolor=color[j],facecolor='white',marker='s',s=25,zorder=3)
x.axvline(50,lw=.75,ls='--',color=ink)
x.set(ylim=(-.6,3.6),xlim=(32,100),xticks=[40,50,60,70,80,90],yticks=range(4),yticklabels=labels[::-1],xlabel='Agreement with expected utility (%)')
head(x,'B   Conflict pairs')
hgrid(x)
fig.legend(handles=[Line2D([],[],marker=m,color=ink,markerfacecolor=f,markersize=5,ls='',label=lab) for lab,m,f in [('All pairs','o',ink),('Neither action is direct deployment','s','white')]],loc='upper right',bbox_to_anchor=(1,1.023),ncol=2,frameon=False,columnspacing=1,handlelength=1,fontsize=7.9)
finish(fig,'conflict')
fig,axs=plt.subplots(1,2,figsize=(6.5,2.23))
fig.subplots_adjust(left=.073,right=.97,bottom=.23,top=.735,wspace=.235)
for ax,fam,lab,vals in zip(axs,['ask','probe'],['A   Ask','B   Test either option'],[['0','1.5','16'],['0','4','16']]):
    for met,c1,marker,desc in [(cf,teal,'o','EU'),(term,warm,'s','Terminal'),('ridge',blue,'^','Ridge')]:
        idx={r['price']:100*float(r[fam]) for r in prices if prim(r) and r['size'] in ('1.5B','rule') and r['method']==met}
        ax.plot(range(3),[idx[fam+'_low'],idx['center'],idx[fam+'_high']],marker=marker,lw=1.45,ms=4.6,color=c1,label=desc)
    ax.set(xticks=range(3),xticklabels=vals,xlabel='Fee (points)',yticks=[0,20,40,60],yticklabels=['0%','20%','40%','60%'],ylim=(-2,70),xlim=(-.1,2.1))
    ax.grid(axis='y',lw=.55,color=light)
    head(ax,lab)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper right',ncol=3,bbox_to_anchor=(1,1.025),frameon=False,columnspacing=1.5,handlelength=1.7)
finish(fig,'price')
