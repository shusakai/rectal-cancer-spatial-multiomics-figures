#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N rnaseq_smp
#$ -l s_vmem=6G,mem_req=6G
#$ -pe def_slot 8
#$ -o logs/03_sample.$TASK_ID.out
#$ -e logs/03_sample.$TASK_ID.err
# In-vitro co-culture RNA-seq (Fig. 7f), upstream processing, step 2 of 3: one sample per array task: FastQC (raw reads) -> fastp -> STAR (GeneCounts) -> samtools -> salmon
# Record of the pipeline as it was run on an HPC cluster (Grid Engine array / batch jobs);
# not re-run for this release.  Tool locations are taken from PATH or from the environment
# variables below (versions used: fastp 0.23.4, FastQC 0.12.1 (Java 17), STAR 2.7.11a, salmon 1.10.0, samtools 1.19).
# WORK_DIR is the working directory of the pipeline; samples.tsv (one line per sample, tab
# separated: sample name, R1 FASTQ file(s), R2 FASTQ file(s); several lanes comma separated)
# is expected there.
set -uo pipefail
cd "${WORK_DIR:?set WORK_DIR}"
FASTP=${FASTP:-fastp}; FASTQC=${FASTQC:-fastqc}; STAR=${STAR:-STAR}
SALMON=${SALMON:-salmon}; SAMTOOLS=${SAMTOOLS:-samtools}
T=8
line=$(sed -n "${SGE_TASK_ID}p" samples.tsv)
S=$(echo "$line" | cut -f1); R1=$(echo "$line" | cut -f2); R2=$(echo "$line" | cut -f3)
[ -n "$S" ] || { echo "no sample for task $SGE_TASK_ID"; exit 1; }
echo "[$(date)] sample=$S host=$(hostname)"
W=work/$S; mkdir -p $W qc/fastqc qc/fastp star/$S salmon
if [ -s star/$S/done ] && [ -s salmon/$S/quant.sf ]; then echo "already done"; exit 0; fi
# --- fastqc on raw
$FASTQC -q -t $T -o qc/fastqc $(echo $R1 $R2 | tr ',' ' ') 2>&1 | grep -v -i "warn" || true
# --- fastp (several lanes are concatenated with cat)
if [[ "$R1" == *,* ]]; then
  IN1=<(cat $(echo $R1 | tr ',' ' ')); IN2=<(cat $(echo $R2 | tr ',' ' '))
  cat $(echo $R1 | tr ',' ' ') > $W/raw_1.fq.gz; cat $(echo $R2 | tr ',' ' ') > $W/raw_2.fq.gz
  IN1=$W/raw_1.fq.gz; IN2=$W/raw_2.fq.gz
else IN1=$R1; IN2=$R2; fi
$FASTP -i $IN1 -I $IN2 -o $W/trim_1.fq.gz -O $W/trim_2.fq.gz \
  --detect_adapter_for_pe --trim_poly_x --length_required 36 --qualified_quality_phred 15 \
  -w $T -j qc/fastp/$S.fastp.json -h qc/fastp/$S.fastp.html -R "$S" 2> $W/fastp.log || { echo "fastp failed"; cat $W/fastp.log; exit 1; }
rm -f $W/raw_1.fq.gz $W/raw_2.fq.gz
# --- STAR
$STAR --runThreadN $T --genomeDir ref/star_index --readFilesIn $W/trim_1.fq.gz $W/trim_2.fq.gz --readFilesCommand zcat \
  --outFileNamePrefix star/$S/ --outSAMtype BAM SortedByCoordinate --outSAMunmapped Within \
  --outSAMattributes NH HI AS nM NM MD --outSAMstrandField intronMotif --quantMode GeneCounts \
  --outBAMsortingThreadN 4 --limitBAMsortRAM 20000000000 --outSAMattrRGline ID:$S SM:$S PL:ILLUMINA \
  || { echo "STAR failed"; exit 1; }
$SAMTOOLS index -@ $T star/$S/Aligned.sortedByCoord.out.bam
$SAMTOOLS flagstat -@ $T star/$S/Aligned.sortedByCoord.out.bam > star/$S/flagstat.txt
$SAMTOOLS idxstats star/$S/Aligned.sortedByCoord.out.bam > star/$S/idxstats.txt
# --- salmon (transcript-level, library type auto-detect)
$SALMON quant -i ref/salmon_index -l A -1 $W/trim_1.fq.gz -2 $W/trim_2.fq.gz -p $T \
  --validateMappings --gcBias --seqBias -o salmon/$S 2> $W/salmon.log || { echo "salmon failed"; tail $W/salmon.log; exit 1; }
grep -E "Mapping rate|library type" $W/salmon.log salmon/$S/logs/salmon_quant.log 2>/dev/null | tail -3
rm -f $W/trim_1.fq.gz $W/trim_2.fq.gz
echo "$(date)" > star/$S/done
echo "[$(date)] SAMPLE_DONE $S"
