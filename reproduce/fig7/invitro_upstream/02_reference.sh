#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N ref_build
#$ -l s_vmem=5G,mem_req=5G
#$ -pe def_slot 16
#$ -o logs/02_reference.out
#$ -e logs/02_reference.err
# In-vitro co-culture RNA-seq (Fig. 7f), upstream processing, step 1 of 3: reference (GENCODE v50, GRCh38 primary assembly), STAR index, salmon index with genome decoys
# Record of the pipeline as it was run on an HPC cluster (Grid Engine array / batch jobs);
# not re-run for this release.  Tool locations are taken from PATH or from the environment
# variables below (versions used: STAR 2.7.11a, salmon 1.10.0, samtools 1.19, Python 3.12.0 for MultiQC).
# WORK_DIR is the working directory of the pipeline; samples.tsv (one line per sample, tab
# separated: sample name, R1 FASTQ file(s), R2 FASTQ file(s); several lanes comma separated)
# is expected there.
set -euo pipefail
cd "${WORK_DIR:?set WORK_DIR}"
STAR=${STAR:-STAR}
SALMON=${SALMON:-salmon}
SAMTOOLS=${SAMTOOLS:-samtools}
for t in $STAR $SALMON $SAMTOOLS; do command -v $t >/dev/null || { echo "tool not found: $t"; exit 1; }; done
REL=50
G=https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_${REL}
mkdir -p ref && cd ref
for f in GRCh38.primary_assembly.genome.fa.gz gencode.v${REL}.primary_assembly.annotation.gtf.gz gencode.v${REL}.transcripts.fa.gz; do
  remote=$(curl -sI --retry 5 "$G/$f" | grep -i '^content-length' | awk '{print $2}' | tr -d '\r')
  for try in 1 2 3 4 5; do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    [ "$have" = "$remote" ] && break
    [ "$have" -gt "$remote" ] && rm -f "$f"
    curl -sf --retry 5 -C - -o "$f" "$G/$f" || true
  done
  have=$(stat -c %s "$f" 2>/dev/null || echo 0)
  [ "$have" = "$remote" ] || { echo "$f size $have != remote $remote"; exit 1; }
  gzip -t "$f" || { echo "$f gzip corrupt"; exit 1; }
  echo "$f $have OK"
done
rm -f genome.fa annotation.gtf transcripts.fa   # always rebuilt when the script is run again
[ -s genome.fa ] || gunzip -c GRCh38.primary_assembly.genome.fa.gz > genome.fa
[ -s annotation.gtf ] || gunzip -c gencode.v${REL}.primary_assembly.annotation.gtf.gz > annotation.gtf
[ -s transcripts.fa ] || gunzip -c gencode.v${REL}.transcripts.fa.gz > transcripts.fa
$SAMTOOLS faidx genome.fa
# table gene_id -> gene_name / gene_type
awk -F'\t' '$3=="gene"{match($9,/gene_id "[^"]+"/);gid=substr($9,RSTART+9,RLENGTH-10);match($9,/gene_name "[^"]+"/);gn=substr($9,RSTART+11,RLENGTH-12);match($9,/gene_type "[^"]+"/);gt=substr($9,RSTART+11,RLENGTH-12);print gid"\t"gn"\t"gt"\t"$1"\t"$4"\t"$5"\t"$7}' annotation.gtf > gene_info.tsv
echo "genes: $(wc -l < gene_info.tsv)"
# STAR index (read length 150 -> sjdbOverhang 149)
if [ ! -s star_index/SAindex ]; then
  mkdir -p star_index
  $STAR --runMode genomeGenerate --runThreadN 16 --genomeDir star_index \
    --genomeFastaFiles genome.fa --sjdbGTFfile annotation.gtf --sjdbOverhang 149 \
    --outFileNamePrefix star_index/ 
fi
echo "STAR index done: $(ls star_index | wc -l) files"
# salmon index with genome decoys
if [ ! -s salmon_index/versionInfo.json ]; then
  grep '^>' genome.fa | cut -d' ' -f1 | sed 's/>//' > decoys.txt
  cat transcripts.fa genome.fa > gentrome.fa
  $SALMON index -t gentrome.fa -d decoys.txt -i salmon_index -k 31 -p 16 --gencode
  rm -f gentrome.fa
fi
echo "salmon index done"
# tx2gene
grep '^>' transcripts.fa | sed 's/^>//' | awk -F'|' '{print $1"\t"$2"\t"$6"\t"$8}' > tx2gene.tsv
echo "tx2gene: $(wc -l < tx2gene.tsv)"
# virtual environment for MultiQC
cd "${WORK_DIR:?set WORK_DIR}"
if [ ! -x venv/bin/multiqc ]; then
  ${PYTHON3:-python3} -m venv venv
  venv/bin/pip -q install --upgrade pip
  venv/bin/pip -q install multiqc
fi
venv/bin/multiqc --version
echo "REF_DONE"
