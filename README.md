# G-ALN

G-ALN runs `bwa aln/index` on NVIDIA GPUs. The output files are byte-identical to that of BWA 0.7.19.


![Benchmarks](docs/benchmarks.png)

Benchmarks of G-ALN 0.2.8 against BWA 0.7.19 (A, B) and Bowtie2 2.5.5 (C), with 50 M reads of at least 30 bp per
dataset. G-ALN ran on a GPU node with 4× NVIDIA GH200 (indexing in A and B on one GH200); BWA and Bowtie2 on CPU nodes
with 2× AMD EPYC 7742 (128 cores) or 2× AMD EPYC 9755 (256 cores). Above each bar is its value and, in green, how G-ALN
compares with it. A, B: `aln -l 1024 -n 0.01 -o 2` (aDNA settings) for both tools; G-ALN's output files are
byte-identical to BWA's. C: a database of 99 mammal, bird and fish genomes (195.6 Gbp), which `galn index` split into 3
parts; G-ALN with the default settings ("default") or `aln -l 1024 -n 0.01 -o 2` ("aDNA"), both with `samse -k 1000
--no-unal`; Bowtie2 with the default settings and `-k 1000 --no-unal`; `bowtie2-build --large-index --threads 16` on the
EPYC 9755 node. Total: building the index and mapping. Energy: G-ALN the GH200 modules; BWA and Bowtie2 the CPU sockets
(EPYC 9755) or the whole node (EPYC 7742). Peak RAM: host memory.

## Requirements

- An NVIDIA GPU of compute capability 7.0 or newer (tested on NVIDIA GH200 and H100 NVL)
- CUDA toolkit 11.8 or newer
- CMake 3.18 or newer and a C/C++ compiler with OpenMP (e.g. GCC)

## Install

```
git clone https://github.com/bilalbioinfo/galn.git
cd galn
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

The program is `build/galn`.

## Run

1. Index the reference:

```
galn index -p ref ref.fa
```

`galn index` uses the fastest GPU builder that fits in GPU memory; `-a` chooses one (run `galn index` to see the
options). If no GPU builder fits, it stops: use `galn index -a cpu` to index on the CPU. Tie-rich references (long
exact repeats) need host memory for the sorting of the tied suffixes (about 35 bytes each, on top of 1.25 bytes per
base for the BWT and SA samples); if it is too small, `galn index` stops with a `--part-size` that fits. The largest
reference tested so far as one index is 66.7 Gbp, on a node with four GH200s; larger references are split
into parts (see below; tested with 195.6 Gbp in 3 parts).

2. Map the reads (example for aDNA reads):

```
galn aln -l 1024 -n 0.01 -o 2 ref reads.fq.gz > reads.sai
```

3. Make BAM (unsorted):

```
galn samse -f reads.bam ref reads.sai reads.fq.gz
```

For paired-end reads, map both files with `galn aln`, then:

```
galn sampe -f pairs.bam ref reads_1.sai reads_2.sai reads_1.fq.gz reads_2.fq.gz
```

`galn samse/sampe` run `bwa samse/sampe` on the CPU cores of the GPU node and write BAM directly, with the same
alignments as BWA. `galn samse/sampe` take the same options as `bwa samse/sampe`, plus `-k`, `--no-unal`,
`--tmp-dir`, `--sam` (write SAM instead of BAM), `-l` (BAM compression level) and `-v`.

To keep multi-mapping reads in the BAM file as `bowtie2 -k` does, use `galn samse -k INT` or `galn sampe -k INT`: up
to INT records per read, best first. The first is the main alignment, the same as BWA's; the rest, up to INT-1 more
hits, are secondary alignments (flag 256, MAPQ 0, with NM and MD tags) instead of the XA tag. For pairs, a secondary
record carries the pair flags and points to its mate's main alignment; it is never flagged as properly paired.
`--no-unal` leaves out reads that did not align (`galn sampe`: pairs in which neither read aligned).

All `bwa aln` options have the same meaning and defaults as in BWA 0.7.19 (not supported: `-q`, BAM input
(`-b`/`-0`/`-1`/`-2`), `-I`, `-Y`, `-B`).
Run `galn aln` without arguments to see all options, including `--gpus`, `--cpu-only` and `--gpu-only`.

## Large references (multi-part index)

A reference that is too large for the GPU memory is split by `galn index` into parts of about equal size (a sequence
is never split). Each part is a normal BWA index. The commands stay the same:

```
galn index -p db db.fa                                           # db.plan + db.p00, db.p01, ... (one BWA index per part)
galn aln -l 1024 -n 0.01 -o 2 db reads.fq.gz > reads.sai         # searches every part, writes one .sai
galn samse -k 1000 --no-unal -f reads.bam db reads.sai reads.fq.gz   # one BAM, coordinates of the whole database
galn sampe -k 1000 --no-unal -f pairs.bam db r1.sai r2.sai r1.fq.gz r2.fq.gz   # pairs, whole-database coordinates
```

- **Part size.** It is chosen from the GPU memory of the node that runs `galn index`: 70 Gbp on GH200 and H100 80 GB,
  34 Gbp on L40S (48 GB), 29 Gbp on A100 40 GB and 16 Gbp on GPUs of 24 GB or less. References of up to 16 Gbp are
  never split. `galn index` prints the part size when it splits.
- **Set it yourself** with `--part-size` (e.g. `--part-size 40G`); `--part-size none` always builds one index.
- **Map on the same or larger GPUs** than the node that built the index. If a part does not fit, `galn aln` stops
  with a message; index again on the mapping node with `--force`.
- **Interrupted builds:** run the same command again; finished parts are kept. `--force` starts anew.
- **Input files:** use a plain (not gzip) FASTA file as the reference. The reads given to `galn samse/sampe` must be
  files, not pipes (they are read twice).
- **Temporary files** of `galn samse/sampe` go next to the output (`-f`), or to `--tmp-dir DIR`. `galn sampe` can
  need a lot of space on repetitive genomes (often over 10 KB per pair; a lower `-o` needs less). The size is
  printed after the first pass.
- **Results:** each part's index and `.sai` are byte-identical to BWA on that part. The BAM merges the best hits of
  all parts, so it can differ slightly from BWA on one index of the whole database (e.g. which of several equally
  good hits is reported first, or hits at the end of a part). References that are not split give the same output as
  BWA.

## Checking byte-identical output (optional)

This is only needed if you want to confirm that G-ALN gives byte-identical files to `bwa aln`.
`bwa aln` writes its `-t` value (number of threads) into the header of the `.sai` file.
`galn aln -dt` (dummy threads) sets this header value; it does not change how many threads G-ALN uses.
G-ALN always uses all GPUs and internal CPUs cores given to the job.
Give `galn aln -dt` the same value as `bwa aln -t`:

```
bwa  aln -t 16  -l 1024 -n 0.01 -o 2 ref reads.fq.gz > bwa.sai
galn aln -dt 16 -l 1024 -n 0.01 -o 2 ref reads.fq.gz > galn.sai
md5sum bwa.sai galn.sai
```

## Changelog

Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use G-ALN, please cite:

Sharif B., Hedfors K., van der Valk T., Heintzman P.D. and Dalén L. (2026) G-ALN: a GPU-accelerated BWA-aln
algorithm for palaeogenomics. *bioRxiv*. https://doi.org/10.64898/2026.10.18.759956

G-ALN is adapted from the BWA source code, so please also cite BWA:

Li H. and Durbin R. (2009) Fast and accurate short read alignment with Burrows-Wheeler transform.
*Bioinformatics*, 25, 1754-1760.
