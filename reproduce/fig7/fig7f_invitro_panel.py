#!/usr/bin/env python3
"""Fig. 7f - in-vitro co-culture RNA-seq: Hallmark EMT score and selected genes in the direct
culture series (HCT-only, hCAF-only, HCT+hCAF) at 24 h, 72 h without and 72 h with irradiation.

Source script   : emt_fig_combined_direct.py of the in-vitro RNA-seq analysis (kept as it was
                  run; the file locations come from config.py; the plotted replicate values and
                  the adjusted P values of the brackets are also written to tables)
Environment     : envs/invitro.pip.txt  (Python 3.12)
Inputs (config) : invitro_tpm_tsv
                  tables written by fig7f_invitro_emt_analysis.py in <out_dir>/fig7/invitro/
                  (sample_metadata.tsv, emt_scores_per_sample.tsv, de/Direct_HCTplushCAF__*.tsv,
                  gsea_hallmark_all_contrasts.tsv)
Outputs         : <out_dir>/fig7/invitro/fig_combined_<tag>_direct.(png|pdf)
                  <out_dir>/fig7/invitro/fig_combined_<tag>_direct_values.tsv       mean and SD
                  <out_dir>/fig7/invitro/fig_combined_<tag>_direct_replicates.tsv   plotted values
                  <out_dir>/fig7/invitro/fig_combined_<tag>_direct_statistics.tsv   brackets
                  <out_dir>/summary/fig7f.json

The published panel is the output of
    python fig7f_invitro_panel.py --annot-time --hallmark-gsea --tight
(values relative to the mean of the 24-h samples of each series; brackets for the HCT+hCAF
series: DESeq2 adjusted P for genes, FDR q of the preranked GSEA for the Hallmark EMT set;
* < 0.05, ** < 0.01, *** < 0.001).  Other options of the original script: --absolute (values
not relative to 24 h), without --hallmark-gsea (Welch t tests of the scores with
Benjamini-Hochberg adjustment for the Hallmark EMT panel), --annot-vshct (stars for HCT+hCAF
versus HCT-only at each time point; needs three tables, de/Direct_HCTplushCAF_vs_HCT-only__
<stage>.tsv, that are written by none of the released scripts; not used for the published
panel and not run for this release).
"""
import os, time
import pandas as pd, numpy as np, matplotlib, sys; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, config
t0 = time.time()
plt.rcParams.update({"font.size":9})
from invitro_style import *
OUT=config.out_dir("fig7","invitro"); RELATIVE="--absolute" not in sys.argv
ANNOT="time" if "--annot-time" in sys.argv else ("vshct" if "--annot-vshct" in sys.argv else None)
HALLMARK_GSEA="--hallmark-gsea" in sys.argv
from scipy import stats; from statsmodels.stats.multitest import multipletests
D=f"{OUT}/de"; L=lambda f: pd.read_csv(f,sep="\t",index_col=0)
de_time={(0,1):L(f"{D}/Direct_HCTplushCAF__sham72_vs_base.tsv"),(1,2):L(f"{D}/Direct_HCTplushCAF__rt72_vs_sham72.tsv"),(0,2):L(f"{D}/Direct_HCTplushCAF__rt72_vs_base.tsv")}
de_vs={0:L(f"{D}/Direct_HCTplushCAF_vs_HCT-only__base.tsv"),1:L(f"{D}/Direct_HCTplushCAF_vs_HCT-only__sham72.tsv"),2:L(f"{D}/Direct_HCTplushCAF_vs_HCT-only__rt72.tsv")} if ANNOT=="vshct" else None
def stars(p): return "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else None
genes=["EPCAM","VIM","TWIST2","ZEB2","POSTN","WNT5A","TGFB2"]
tpm=pd.read_csv(config.path("invitro_tpm_tsv"),sep="\t",index_col=0); gn=tpm.pop("gene_name"); tpm=tpm.groupby(gn.values).max()
meta=pd.read_csv(f"{OUT}/sample_metadata.tsv",sep="\t",index_col=0)
sc=pd.read_csv(f"{OUT}/emt_scores_per_sample.tsv",sep="\t",index_col=0)["hallmark_EMT_ssGSEA_NES"]
SER=[("Direct HCT-only","HCT-only","#000000"),("Direct hCAF-only","hCAF-only","#c9a97a"),("Direct HCT+hCAF","HCT+hCAF","#c8102e")]
STG=["base","sham72","rt72"]; XL=["24h\n0Gy","72h\n0Gy×5fr","72h\n5Gy×5fr"]
def grp(ser,st): return meta.index[(meta.series==ser)&(meta.stage==st)]
panels=[("Hallmark EMT",lambda idx: sc.loc[idx],"Δ score" if RELATIVE else "ssGSEA score")]+[(g,(lambda g: lambda idx: np.log2(tpm.loc[g,idx]+1))(g),"log2 FC" if RELATIVE else "log2(TPM+1)") for g in genes]
ncol=4; nrow=2; fig,axes=plt.subplots(nrow,ncol,figsize=((2.85 if "--tight" in sys.argv else 3.1)*ncol,2.7*nrow)); axes=axes.ravel(); rows=[]; rep_rows=[]; stat_rows=[]
for k,(ax,(title,getter,ylab)) in enumerate(zip(axes,panels)):
    for ser,lab,col in SER:
        base=getter(grp(ser,"base")).mean() if RELATIVE else 0.0; m=[];sd=[]
        for st in STG:
            v=getter(grp(ser,st))-base; m.append(v.mean()); sd.append(v.std(ddof=1))
            ax.scatter(np.full(len(v),STG.index(st))+np.random.default_rng(1).uniform(-.08,.08,len(v)),v,color=col,s=9,alpha=.6,zorder=3,edgecolors="#555555" if col=="#c9a97a" else "none",linewidths=0.4)
            rows.append(dict(panel=title,series=lab,stage=st,mean=v.mean(),sd=v.std(ddof=1)))
            rep_rows += [dict(panel=title,series=lab,stage=st,sample=s_,value=float(x_)) for s_,x_ in v.items()]
        ax.errorbar(range(3),m,yerr=sd,color=col,lw=1.8,marker="o",ms=5.5,mec="#555555" if col=="#c9a97a" else "white",mew=0.8 if col=="#c9a97a" else 1.2,capsize=2,label=lab,zorder=4 if col=="#c8102e" else 3)
    if RELATIVE: ax.axhline(0,color="#52514e",lw=0.7,ls="--",zorder=1)
    if ANNOT:
        allv=[getter(grp(ser,st))-(getter(grp(ser,"base")).mean() if RELATIVE else 0.0) for ser,_,_ in SER for st in STG]
        ymax=max(v.max() for v in allv); ymin=min(v.min() for v in allv); rng=max(ymax-ymin,1e-6); h=0.05*rng
        if ANNOT=="time":
            red=[getter(grp("Direct HCT+hCAF",st)) for st in STG]
            if title=="Hallmark EMT" and HALLMARK_GSEA:
                gs=pd.read_csv(f"{OUT}/gsea_hallmark_all_contrasts.tsv",sep="\t"); gs=gs[(gs.series=="Direct HCT+hCAF")&(gs.Term=="HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION")].set_index("contrast")["FDR q-val"]
                padj={(0,1):gs["sham72_vs_base"],(1,2):gs["rt72_vs_sham72"],(0,2):gs["rt72_vs_base"]}
            elif title=="Hallmark EMT":
                praw=[stats.ttest_ind(red[a].values,red[b].values,equal_var=False).pvalue for a,b in [(0,1),(1,2),(0,2)]]; padj=dict(zip([(0,1),(1,2),(0,2)],multipletests(praw,method="fdr_bh")[1]))
            else: padj={pr:(de_time[pr].loc[title,"padj"] if title in de_time[pr].index and pd.notna(de_time[pr].loc[title,"padj"]) else 1.0) for pr in [(0,1),(1,2),(0,2)]}
            stat_rows += [dict(panel=title,comparison=f"{STG[b]} vs {STG[a]}",adjusted_P=float(padj[(a,b)]),stars=stars(padj[(a,b)]) or "") for a,b in [(0,1),(1,2),(0,2)]]
            y=ymax+0.12*rng; n=0
            for a,b in [(0,1),(1,2),(0,2)]:
                sg=stars(padj[(a,b)])
                if sg is None: continue
                ax.plot([a,a,b,b],[y,y+h*0.5,y+h*0.5,y],color="black",lw=0.8,clip_on=False); ax.text((a+b)/2,y+h*0.7,sg,ha="center",va="bottom",fontsize=10,color="black"); y+=h*4.0; n+=1
            ax.set_ylim(ymin-0.08*rng,y+(h*0.5 if n else 0.1*rng))
        else:
            for i,st in enumerate(STG):
                if title=="Hallmark EMT": p=stats.ttest_ind(getter(grp("Direct HCT+hCAF",st)).values,getter(grp("Direct HCT-only",st)).values,equal_var=False).pvalue
                else: p=de_vs[i].loc[title,"padj"] if title in de_vs[i].index and pd.notna(de_vs[i].loc[title,"padj"]) else 1.0
                sg=stars(p)
                if sg: ax.text(i,ymax+0.08*rng,sg,ha="center",va="bottom",fontsize=10,color="#c8102e")
            ax.set_ylim(ymin-0.08*rng,ymax+0.28*rng)
    ax.set_title(title,fontsize=13); ax.set_xticks(range(3)); ax.set_xticklabels(XL,fontsize=11); ax.tick_params(axis="y",labelsize=11); ax.set_xlim(-0.4,2.4)
    if k==0 or k%ncol==0: ax.set_ylabel(ylab,fontsize=12)
    elif k==1: ax.set_ylabel(ylab,fontsize=12)
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=3,bbox_to_anchor=(0.5,0.005),fontsize=12,markerscale=1.3)
fig.subplots_adjust(left=0.06,right=0.995,top=0.94,bottom=0.17,wspace=0.22,hspace=0.42) if "--tight" in sys.argv else fig.tight_layout(rect=[0,0.09,1,1],w_pad=0.2,h_pad=0.5); tag=("relative" if RELATIVE else "absolute")+({"time":"_annotTime","vshct":"_annotVsHCT"}.get(ANNOT,""))+("_hallmarkGSEA" if HALLMARK_GSEA else ""); fig.savefig(f"{OUT}/fig_combined_{tag}_direct.png"); plt.close(fig)
pd.DataFrame(rows).to_csv(f"{OUT}/fig_combined_{tag}_direct_values.tsv",sep="\t",index=False,float_format="%.4g"); print("ok")
pd.DataFrame(rep_rows).to_csv(f"{OUT}/fig_combined_{tag}_direct_replicates.tsv",sep="\t",index=False,float_format="%.6g")
pd.DataFrame(stat_rows).to_csv(f"{OUT}/fig_combined_{tag}_direct_statistics.tsv",sep="\t",index=False,float_format="%.6g")
common.write_summary("fig7f" if tag=="relative_annotTime_hallmarkGSEA" else f"fig7f_{tag}", {
    "options": tag, "panels": [p[0] for p in panels], "series": [x[1] for x in SER], "stages": STG,
    "n_mean_sd_rows": int(len(rows)), "n_replicate_values": int(len(rep_rows)),
    "n_comparisons": int(len(stat_rows)), "n_comparisons_with_stars": int(sum(1 for r in stat_rows if r["stars"])),
    "stars": {f"{r['panel']} | {r['comparison']}": r["stars"] for r in stat_rows},
}, t0)
