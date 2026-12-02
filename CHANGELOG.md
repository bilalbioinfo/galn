# Changelog

## 0.2.8 (2026-11-27)

- `galn aln` needs much less memory: 32 GiB instead of 183 GiB for 50 M aDNA reads on the elephant genome, at 5-12%
  more time.
- Large databases: `galn index` splits a reference that does not fit in GPU memory into parts by itself (parts of up to
  70 Gbp on GH200 and H100 80 GB). The commands stay the same: `galn aln` searches all parts and writes one `.sai`, and
  `galn samse`/`galn sampe` write one BAM for the whole database. Each part is a normal BWA index. Use a plain FASTA
  file as the reference, and read files (not pipes) with `galn samse`/`galn sampe`.
- `galn index` no longer fails on references with many long repeats (e.g. both haplotypes of one genome).
- `galn aln` reads the input in blocks when the reads do not fit in memory.

## 0.2.7 (2026-11-06)

- New `galn samse -k INT`: keeps multi-mapping reads in the BAM file like `bowtie2 -k`. Up to INT records per read, best
  first: the main alignment (the same as `bwa samse`'s) and up to INT-1 more hits as secondary alignments (flag 256,
  MAPQ 0, NM and MD tags). Hits that run past the end of a reference sequence are left out.
- New `galn samse --no-unal`: leaves out reads that did not align.
- `galn index` no longer falls back to the CPU when the reference does not fit in GPU memory: it stops and asks for
  `galn index -a cpu`. Every GPU error is now reported.
- `galn samse` and `galn sampe` print one summary line at the end; `-v` gives the details.
- `galn aln` on GH200 nodes: the host-memory budget now counts only the CPU memory (the GPU memory is a NUMA node
  too), so large indexes no longer run out of memory (50M reads against a 67 Gbp index: 234 GB, before: killed).
- `galn aln` keeps the `.bwt` in the page cache (since 0.2.6 it dropped it after loading), so the next program on the
  same index (`galn samse/sampe`, another `galn aln`, `bwa`) no longer reads it from disk again.
  `GALN_DROP_BWT_CACHE=1` drops the cached `.bwt` as before.

## 0.2.6 (2026-10-27)

- `galn index` builds the index of large references on the GPU: when a genome does not fit the fastest GPU builder,
  a memory-light builder runs on all GPUs of the node instead of falling back to the CPU.
- New `galn index -a auto|gpu|gpu-lowmem|cpu` to choose the index builder (default `auto`: the fastest that fits).
- `galn index` reads and parses the FASTA file on all CPU cores.
- `galn aln` searches on the GPUs also for references over 34 Gbp. On a GH200 the limit is about 94 GB of
  `.bwt` (about 94 Gbp) with 50 M reads, and about 60 Gbp at full speed; larger references need a multi-part index
  (0.2.8).

## 0.2.4 (2026-10-22)

- `galn index` builds the BWT on the GPU also for genomes over 1 Gbp (before, the suffix array was built on the
  CPU): the Asian elephant genome is indexed in 19 s instead of 82 s on one GH200.
- Faster read input: reads are decompressed with zlib-ng (included) on a separate thread while they are parsed.
- New `galn samse` and `galn sampe`: `bwa samse/sampe` on the CPU cores of the GPU node, writing BAM directly.
- New `galn aln -dt` (dummy threads): sets the thread count written to the `.sai` header, for comparing files with
  `bwa aln -t`.

## 0.2.1 (2026-10-18)

- Version described in the bioRxiv preprint (Sharif et al. 2026).
