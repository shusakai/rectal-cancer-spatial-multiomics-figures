#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N rnaseq_agg
#$ -l s_vmem=4G,mem_req=4G
#$ -pe def_slot 16
#$ -o logs/04_aggregate.out
#$ -e logs/04_aggregate.err
# In-vitro co-culture RNA-seq (Fig. 7f), upstream processing, step 3 of 3: all samples: featureCounts -> count / TPM matrices -> MultiQC -> PCA
# Record of the pipeline as it was run on an HPC cluster (Grid Engine array / batch jobs);
# not re-run for this release.  Tool locations are taken from PATH or from the environment
# variables below (versions used: featureCounts (Subread) 2.0.6; MultiQC from the virtual environment of step 1).
# WORK_DIR is the working directory of the pipeline; samples.tsv (one line per sample, tab
# separated: sample name, R1 FASTQ file(s), R2 FASTQ file(s); several lanes comma separated)
# is expected there.
# Writes results/gene_counts_featureCounts.tsv and results/gene_tpm_featureCounts.tsv, the two
# matrices read by fig7f_invitro_emt_analysis.py (config keys invitro_counts_tsv, invitro_tpm_tsv).
set -uo pipefail
cd "${WORK_DIR:?set WORK_DIR}"
FC=${FC:-featureCounts}
mkdir -p counts results
# check for samples that are not finished
n_ok=0; n_ng=0
while IFS=$'\t' read -r S R1 R2; do
  if [ -s star/$S/done ]; then n_ok=$((n_ok+1)); else n_ng=$((n_ng+1)); echo "NOT DONE: $S"; fi
done < samples.tsv
echo "samples done=$n_ok notdone=$n_ng"
# --- strandedness inferred from STAR ReadsPerGene (col2 unstranded, col3 = read1 sense, col4 = read1 antisense)
python3 - <<'PY' > counts/strandedness.tsv
import glob,os
print("sample\tunstranded\tstrand_yes\tstrand_reverse\tinferred")
for f in sorted(glob.glob("star/*/ReadsPerGene.out.tab")):
    s=f.split("/")[1]; u=y=r=0
    for line in open(f):
        if line.startswith("N_"): continue
        a=line.split(); u+=int(a[1]); y+=int(a[2]); r+=int(a[3])
    inf = "reverse" if r>2*y else ("forward" if y>2*r else "unstranded")
    print(f"{s}\t{u}\t{y}\t{r}\t{inf}")
PY
cat counts/strandedness.tsv
rev=$(awk 'NR>1 && $5=="reverse"' counts/strandedness.tsv | wc -l); fwd=$(awk 'NR>1 && $5=="forward"' counts/strandedness.tsv | wc -l); tot=$(awk 'NR>1' counts/strandedness.tsv | wc -l)
if [ $rev -eq $tot ]; then SFLAG=2; elif [ $fwd -eq $tot ]; then SFLAG=1; else SFLAG=0; echo "WARNING: mixed/unstranded"; fi
echo "featureCounts -s $SFLAG"
BAMS=$(cut -f1 samples.tsv | while read s; do echo star/$s/Aligned.sortedByCoord.out.bam; done | tr '\n' ' ')
$FC -T 16 -p --countReadPairs -s $SFLAG -t exon -g gene_id -a ref/annotation.gtf -o counts/featureCounts.txt $BAMS 2> counts/featureCounts.log
tail -3 counts/featureCounts.log
# --- library type inferred by salmon, for the record
for s in $(cut -f1 samples.tsv); do printf "%s\t%s\n" $s "$(grep -o '"expected_format": "[A-Z]*"' salmon/$s/lib_format_counts.json | cut -d'"' -f4)"; done > counts/salmon_libtype.tsv
echo "salmon libtypes: $(cut -f2 counts/salmon_libtype.tsv | sort | uniq -c | tr '\n' ' ')"
# --- matrices
source venv/bin/activate
python3 -c "import pandas, numpy, matplotlib" 2>/dev/null || pip -q install pandas numpy matplotlib
python3 - <<'PY'
import pandas as pd, numpy as np, glob, os
samples=[l.split("\t")[0] for l in open("samples.tsv")]
gi=pd.read_csv("ref/gene_info.tsv",sep="\t",header=None,names=["gene_id","gene_name","gene_type","chr","start","end","strand"]).set_index("gene_id")
# featureCounts
fc=pd.read_csv("counts/featureCounts.txt",sep="\t",comment="#")
fc=fc.set_index("Geneid"); L=fc["Length"]; fc=fc.iloc[:,5:]
fc.columns=[c.split("/")[1] for c in fc.columns]
fc=fc[samples]
out=fc.copy(); out.insert(0,"gene_type",gi.loc[out.index,"gene_type"].values); out.insert(0,"gene_name",gi.loc[out.index,"gene_name"].values)
out.to_csv("results/gene_counts_featureCounts.tsv",sep="\t")
# TPM from featureCounts
rpk=fc.div(L,axis=0); tpm=rpk/rpk.sum()*1e6
o=tpm.copy(); o.insert(0,"gene_name",gi.loc[o.index,"gene_name"].values); o.to_csv("results/gene_tpm_featureCounts.tsv",sep="\t",float_format="%.4f")
# STAR ReadsPerGene (reverse strand column chosen per strandedness file)
st=pd.read_csv("counts/strandedness.tsv",sep="\t"); col={"reverse":3,"forward":2,"unstranded":1}[st["inferred"].mode()[0]]
d={}
for s in samples:
    t=pd.read_csv(f"star/{s}/ReadsPerGene.out.tab",sep="\t",header=None,index_col=0); d[s]=t.iloc[4:,col-1]
sc=pd.DataFrame(d); sc.index.name="gene_id"
o=sc.copy(); o.insert(0,"gene_name",gi.reindex(o.index)["gene_name"].values); o.to_csv("results/gene_counts_STAR.tsv",sep="\t")
# salmon gene-level (as tximport: sum of NumReads, sum of TPM)
tx=pd.read_csv("ref/tx2gene.tsv",sep="\t",header=None,names=["tx","gene","gene_name","type"]).set_index("tx")
nr={}; tp={}; ttpm={}
for s in samples:
    q=pd.read_csv(f"salmon/{s}/quant.sf",sep="\t",index_col=0)
    g=tx.reindex(q.index)["gene"]
    nr[s]=q["NumReads"].groupby(g).sum(); tp[s]=q["TPM"].groupby(g).sum(); ttpm[s]=q["TPM"]
nr=pd.DataFrame(nr); tp=pd.DataFrame(tp); ttpm=pd.DataFrame(ttpm)
for df,name,fmt in [(nr,"gene_counts_salmon.tsv","%.2f"),(tp,"gene_tpm_salmon.tsv","%.4f")]:
    o=df.copy(); o.index.name="gene_id"; o.insert(0,"gene_name",gi.reindex(o.index)["gene_name"].values); o.to_csv("results/"+name,sep="\t",float_format=fmt)
ttpm.index.name="transcript_id"; ttpm.to_csv("results/transcript_tpm_salmon.tsv",sep="\t",float_format="%.4f")
# --- summary table (fastp, STAR, salmon)
import json
rows=[]
for s in samples:
    j=json.load(open(f"qc/fastp/{s}.fastp.json"))
    r={"sample":s,"raw_reads_M":j["summary"]["before_filtering"]["total_reads"]/2e6,"clean_reads_M":j["summary"]["after_filtering"]["total_reads"]/2e6,
       "q30_rate":j["summary"]["after_filtering"]["q30_rate"],"gc":j["summary"]["after_filtering"]["gc_content"],"dup_rate":j.get("duplication",{}).get("rate",np.nan)}
    for line in open(f"star/{s}/Log.final.out"):
        if "|" in line:
            k,v=[x.strip() for x in line.split("|")]
            if k=="Uniquely mapped reads %": r["star_unique_pct"]=float(v.rstrip("%"))
            if k=="% of reads mapped to multiple loci": r["star_multi_pct"]=float(v.rstrip("%"))
            if k=="Uniquely mapped reads number": r["star_unique_M"]=int(v)/1e6
    mi=json.load(open(f"salmon/{s}/aux_info/meta_info.json")); r["salmon_map_pct"]=mi["percent_mapped"]; r["salmon_libtype"]=json.load(open(f"salmon/{s}/lib_format_counts.json"))["expected_format"]
    r["fc_assigned_M"]=fc[s].sum()/1e6; r["genes_detected_count>=10"]=int((fc[s]>=10).sum())
    rows.append(r)
sm=pd.DataFrame(rows).set_index("sample"); sm.to_csv("results/sample_summary.tsv",sep="\t",float_format="%.2f"); print(sm.round(2).to_string())
# --- PCA / correlation (log2 CPM, protein_coding + lncRNA, top 2000 var genes)
keep=fc.index[(fc>=10).sum(axis=1)>=3]
cpm=np.log2(fc.loc[keep]/fc.loc[keep].sum()*1e6+1)
top=cpm.loc[cpm.var(axis=1).sort_values(ascending=False).index[:2000]]
X=(top.T-top.T.mean()); U,S,Vt=np.linalg.svd(X,full_matrices=False); pc=U*S; ve=S**2/(S**2).sum()
pca=pd.DataFrame(pc[:,:5],index=top.columns,columns=[f"PC{i+1}" for i in range(5)]); pca.to_csv("results/pca_scores.tsv",sep="\t",float_format="%.3f")
open("results/pca_variance_explained.txt","w").write("\n".join(f"PC{i+1}\t{v:.4f}" for i,v in enumerate(ve[:10])))
cpm.corr(method="pearson").to_csv("results/sample_correlation_log2cpm.tsv",sep="\t",float_format="%.4f")
cpm.to_csv("results/log2cpm_filtered.tsv",sep="\t",float_format="%.4f")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,7)); ax.scatter(pca.PC1,pca.PC2,s=30)
    for s,row in pca.iterrows(): ax.annotate(s,(row.PC1,row.PC2),fontsize=6)
    ax.set_xlabel(f"PC1 ({ve[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({ve[1]*100:.1f}%)"); ax.set_title("PCA (log2 CPM, top 2000 var genes)")
    fig.tight_layout(); fig.savefig("results/pca.png",dpi=150)
    fig,ax=plt.subplots(figsize=(10,9)); c=cpm.corr(); im=ax.imshow(c.values,cmap="viridis"); ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns,rotation=90,fontsize=6); ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index,fontsize=6); fig.colorbar(im); fig.tight_layout(); fig.savefig("results/sample_correlation.png",dpi=150)
except Exception as e: print("plot skipped:",e)
print("MATRICES_DONE")
PY
# --- MultiQC
multiqc -f -o results/multiqc -n multiqc_report qc/fastqc qc/fastp star salmon counts > results/multiqc.log 2>&1 && echo "multiqc ok" || tail results/multiqc.log
cp counts/strandedness.tsv counts/salmon_libtype.tsv counts/featureCounts.txt.summary results/ 2>/dev/null
echo "[$(date)] AGG_DONE"
