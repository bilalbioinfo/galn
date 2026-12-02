/* host_io.h — host-side plumbing: load the .bwt index, read/encode FASTQ, bind host memory to CPU NUMA nodes. */
#ifndef HOST_IO_H
#define HOST_IO_H

#include <stdint.h>
#include <stdio.h>
#include "bwtsearch.h"

typedef struct {
    char    *name;      /* read name (without leading '@', up to first whitespace) */
    int      len;       /* read length */
    int      batch;     /* upstream batch index (bwa_read_seq: 0x40000 reads, or fewer before a malformed record) */
    uint8_t *query;     /* len bytes: nt4 -> reverse -> complement, exactly as BWA feeds the search */
} read_t;

/* bwa_aln_core reads 0x40000 reads per batch */
#define HOST_ALN_BATCH 0x40000

/* Load a .bwt file into a freshly-malloc'd uint32 array + fill the descriptor.
 * Returns the bwt array (caller frees) or NULL on error. */
uint32_t *load_bwt(const char *fn, bwtgpu_meta_t *m);

/* Drop all cached pages of a file (also those other programs cached), as load_bwt does with GALN_DROP_BWT_CACHE=1:
 * galn aln on a multi-part index, for each part once it is loaded. */
void     drop_page_cache(const char *fn);

/* ---- FASTQ/FASTA input in blocks of whole bwa batches ----
 * Reads plain or gzip input ("-": stdin) with bwa's own kseq parser and bwa_read_seq's rules: empty reads are
 * skipped, a malformed record (kseq_read == -2) is dropped and ends the current batch, and reading stops if a
 * batch would be empty. Each read gets its batch index. Encodes each read's search query =
 * complement(nt4(read[len-1-j])). A block is a run of whole batches, so the per-batch options are the same in
 * any block size. */

/* the size of a set of reads, as the block limits count it (FQ_NOLIMIT: no limit) */
typedef struct {
    uint64_t n;      /* reads */
    uint64_t gpu;    /* bytes on each GPU: bases + 32 per read (galn aln's GPU memory check) */
    uint64_t host;   /* host bytes while the reads are searched (estimate): bases twice + name + FQ_HOST_READ per read */
} fq_size_t;
#define FQ_NOLIMIT UINT64_MAX
#define FQ_HOST_READ 192

typedef struct fq_reader_s fq_reader_t;
typedef struct fq_batch_s fq_batch_t;
typedef struct {
    read_t *reads;      /* the block's reads, numbered from 0 (NULL if none) */
    int n;
    fq_size_t size;
    uint64_t hash;      /* of the names, bases and qualities (fq_open with hash != 0), else 0 */
    int last;           /* no read follows this block */
    fq_batch_t *mem;    /* the names and queries (fq_block_free) */
} fq_block_t;

/* Open `fn` ("-": stdin, as bwa). hash: compute fq_block_t.hash. Returns NULL if `fn` cannot be opened (reported). */
fq_reader_t *fq_open(const char *fn, int hash);
/* Input that cannot be read twice (a pipe): from now on, write every batch to `out` (a temporary file the caller
 * owns, opened for writing and reading): first those of block 0 (`blk0`, just returned by fq_next_block, not yet
 * freed) and the batches read ahead, then each batch as it is read. Only the reads (name, length, query) and the
 * batch hashes are kept. Returns 0, or -1 on a write error (reported; the reader then fails). */
int  fq_copy_start(fq_reader_t *f, FILE *out, const fq_block_t *blk0);
/* A reader of that copy, from its start (`label`: the input's name, for messages): the same batches, sizes and
 * hashes as the pass that wrote it, so fq_next_block cuts the same blocks. fq_close does not close `in`. */
fq_reader_t *fq_open_copy(FILE *in, const char *label);
/* The next block: whole batches while the block fits `lim`, at least one. `one` (NULL, or a limit >= lim, for the
 * first block): if the whole input fits `one`, the block is all of it; otherwise it is cut at `lim` as always (the
 * batches read beyond it are kept for the next blocks). The input is read ahead by at most `one` (or `lim`) and a
 * batch, so `last` is exact. Returns 1 (a block), 0 (no more reads; b->n = 0, b->last = 1) or -1 (a read error,
 * reported). */
int  fq_next_block(fq_reader_t *f, const fq_size_t *lim, const fq_size_t *one, fq_block_t *b);
void fq_block_free(fq_block_t *b);
/* Stop reading and free the reader (also any batches read ahead). Returns 0, or -1 if the copy (fq_copy_start)
 * could not be written (reported); the copy's file stays open. */
int  fq_close(fq_reader_t *f);

/* Contiguous batch ranges: *start gets n_batch+1 entries (start[b]..start[b+1]-1). Returns n_batch. */
int     read_batch_ranges(const read_t *r, int n, int **start);

/* Bind host memory to the NUMA nodes with CPUs when there are memory-only nodes (a GH200's GPU memory).
 * Returns the number of nodes kept, or 0 if nothing was changed. */
int     host_mem_cpu_nodes_only(void);

#endif
