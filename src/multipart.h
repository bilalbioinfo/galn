/* multipart.h: the multi-part index of G-ALN 0.2.8, shared by galn index, aln, samse and sampe.
 *
 * Here: the --part-size parser, the part names, the scan and the split
 * of a FASTA file, <prefix>.plan, the <prefix>.pNN.done markers, the index kind seen by aln/samse/sampe and the
 * .sai container. Plain C; the single-index (0.2.7) code paths only ever call galn_index_kind(), which costs one
 * stat() when there is no <prefix>.plan.
 *
 * Every function that can fail returns a negative value (or NULL) and, if err is not NULL, writes a message of at
 * most GALN_ERRLEN bytes into err (no "[galn ...]" tag and no newline: the caller adds them).
 *
 * ---- The scan (galn_scan_*): records and bases exactly as the FASTA step (index/fasta_pac.c, i.e. kseq_read())
 *      sees them. tests/galn_multipart.py implements the same rules; both are checked against galn index 0.2.7.
 *   1. Records: the first '>' or '@' anywhere in the input starts the first record (kseq skips what is before it);
 *      after that, a line that starts with '>' or '@' starts a record. The record starts at that byte.
 *   2. The header is the rest of that line; the sequence is every following line up to the next record start.
 *   3. A '>' or '@' that is the very last byte of the input is not a record (kseq_read() gives none).
 *   4. Bases of a record = the bytes of its sequence lines without the '\n's, and without a '\r' that ends a line
 *      when kseq drops it: a line "..x\r" (two or more bytes) always loses its '\r'; a line that is only "\r"
 *      loses it if the record's sequence already has a byte before this line and the line ends with '\n' (a "\r"
 *      line that is the first sequence line, or the last bytes of the input, keeps it). Every other byte is a base
 *      (non-ACGT bytes are bases that get the random fill).
 *   5. A line that starts with '+' after the first record start marks FASTQ (s->fastq): refused in multi-part mode.
 *   gzip input is not scanned (galn index spills it to a plain file first, SPEC section 1).
 *
 * ---- The split (galn_plan_split, SPEC section 1): L = total bases, T = part size, k = ceil(L / T). For
 *   j = 1 .. k-1 the cut j is the record start r (1 <= r <= n-1) whose base offset cum[r] (bases of the records
 *   before r) is nearest to j * L / k; on a tie the smaller r. A cut with cum[r] = 0 or cum[r] = L, or one at or
 *   before the previous cut, is dropped, so no part is empty and n_parts can be less than k (it is 1 when the input
 *   is one record). Part j holds records cut[j-1] .. cut[j]-1; its bytes run from the start of its first record
 *   (byte 0 for part 0) to the start of the next part's first record (the end of the input for the last part).
 *   Its index is that of a FASTA file holding exactly those bytes.
 *
 * ---- <prefix>.plan (format 1, text, tab-separated, every line ends with '\n'):
 *     @galn_plan	1
 *     @version	0.2.8
 *     @part_size	70000000000
 *     @input	<absolute path>	<bytes>	<mtime seconds>
 *     @total	<l_pac>	<n_seqs>	<n_parts>
 *     #part	byte_start	byte_end	first_rid	n_seqs	l_pac	base_offset
 *     0	0	<b1>	0	<n0>	<l0>	0
 *     1	<b1>	<b2>	<n0>	<n1>	<l1>	<l0>
 *   Numbers are decimal. The plan fingerprint is FNV-1a 64 of all bytes of the file.
 *
 * ---- <prefix>.pNN.done: 5 lines "<file name>\t<size in bytes>\n" for .pac .ann .amb .bwt .sa, in that order.
 *   Verification reads the extension of each name only (a renamed prefix still verifies), checks the size of the
 *   file on disk, and checks .pac/.bwt/.sa against the sizes that follow from the part's l_pac.
 *
 * ---- The container (one .sai for a multi-part index, SPEC section 3; little-endian):
 *     header (32 B): char magic[4] = "GSA\1"; uint32 version = 1; uint32 n_parts; uint32 reserved = 0;
 *                    uint64 n_reads; uint64 plan_fp
 *     sections:      for part 0..P-1: exactly the bytes of a bwa/galn .sai for prefix.pNN
 *                    ("SAI\1" + gap_opt_t (64 B) + per read: int32 n_aln + n_aln x 24 B)
 *     trailer:       for part 0..P-1: uint64 offset, uint64 length (offset from the file start);
 *                    then uint64 n_parts; char magic[4] = "GSAE"
 */
#ifndef GALN_MULTIPART_H
#define GALN_MULTIPART_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include "index/idxcommon.h"   /* GALN_PART_BASES */
#include "sai_format.h"        /* sai_gap_opt_t */

#ifdef __cplusplus
extern "C" {
#endif

#define GALN_ERRLEN 1024           /* size of every err buffer */
#define GALN_PLAN_FORMAT 1
#define GALN_MAX_PARTS 1000000     /* k = ceil(L / T) above this is refused (a far too small --part-size) */

/* ---- sizes and names ---- */

/* --part-size: "none" gives *size = 0 (one index, as 0.2.7). Otherwise digits, an optional '.' and digits, and an
 * optional suffix K/M/G/T (also k/m/g/t) = 1e3/1e6/1e9/1e12, e.g. "70G", "1.2G", "1500000"; the value must be a
 * whole number of bases, >= 1 and < 2^63. Returns 0, or -1 for anything else. */
int galn_parse_size(const char *s, int64_t *size);

/* The default part size on a node whose smallest visible GPU has min_gpu_bytes of memory
 * (total, not free), n_gpus of them: GALN_PART_BASES with no GPU, else min(70e9, max(16e9, (M - 12 GiB) rounded
 * down to whole Gbp)). A part's .bwt (about 1 byte per base) must fit on every GPU galn aln uses. */
int64_t galn_auto_part_size(double min_gpu_bytes, int n_gpus);

/* Digits of a part number: max(2, digits of n_parts - 1) */
int galn_part_width(int n_parts);

/* "<prefix>.pNN" of part j (malloc'd) */
char *galn_part_prefix(const char *prefix, int j, int n_parts);

/* ---- FNV-1a 64 ---- */

#define GALN_FNV_INIT 0xcbf29ce484222325ULL
uint64_t galn_fnv1a64(uint64_t h, const void *buf, size_t n);   /* h = GALN_FNV_INIT for a new hash */
int galn_fnv1a64_file(const char *fn, uint64_t *fp, char *err);

/* ---- the scan (rules in the comment at the top) ---- */

typedef struct {
	int64_t n;          /* records */
	int64_t *start;     /* byte offset of the '>' or '@' that starts record i */
	int64_t *bases;     /* bases of record i */
	int64_t bytes;      /* bytes scanned (the file size) */
	int fastq;          /* a line starts with '+' after the first record start */
	/* state of the streaming scan (internal) */
	int64_t m, hdr_len, line_len;
	int st, last_cr, any;
} galn_scan_t;

/* Scan a plain (not gzip) FASTA file. Returns 0, or -1 with err. */
int galn_scan_fasta(const char *fn, galn_scan_t *s, char *err);
/* The same in steps, for bytes read elsewhere (e.g. while spilling a pipe to disk): init, feed the bytes in order
 * in any pieces, end. feed returns -1 when out of memory. */
void galn_scan_init(galn_scan_t *s);
int galn_scan_feed(galn_scan_t *s, const void *buf, size_t n);
void galn_scan_end(galn_scan_t *s);
void galn_scan_free(galn_scan_t *s);

/* ---- the plan ---- */

typedef struct {
	int64_t byte_start, byte_end;   /* bytes [byte_start, byte_end) of the input */
	int64_t first_rid, n_seqs;      /* global id of its first record; its records */
	int64_t l_pac, base_offset;     /* its bases; the bases of all earlier parts */
} galn_part_t;

typedef struct {
	int format;                     /* @galn_plan */
	char version[32];               /* @version: the galn that wrote it (information only) */
	int64_t part_size;              /* @part_size: T */
	char *input;                    /* @input: absolute path (malloc'd), bytes, mtime in seconds */
	int64_t input_bytes, input_mtime;
	int64_t l_pac, n_seqs;          /* @total */
	int n_parts;
	galn_part_t *part;              /* n_parts (malloc'd) */
	uint64_t fp;                    /* FNV-1a 64 of the plan file (set by galn_plan_write/read/parse) */
} galn_plan_t;

/* The split of a scanned input (rules at the top). Fills everything but input and input_mtime (set those, e.g.
 * from galn_file_identity(), before galn_plan_write). Refuses FASTQ, an input without bases and k > GALN_MAX_PARTS. */
int galn_plan_split(const galn_scan_t *s, int64_t part_size, galn_plan_t *p, char *err);

/* realpath() and stat() of a file: *abs is malloc'd; bytes and mtime (seconds) as the plan records them */
int galn_file_identity(const char *fn, char **abs, int64_t *bytes, int64_t *mtime, char *err);

/* The plan text (malloc'd, *len bytes); NULL if the plan cannot be written (a tab or newline in a field). */
char *galn_plan_format(const galn_plan_t *p, size_t *len);
/* Parse and validate plan text (all fields; parts contiguous from byte 0 to input_bytes; first_rid and base_offset
 * the sums of the earlier parts; totals; n_seqs >= 1 and l_pac >= 1 per part). Sets p->fp. */
int galn_plan_parse(const char *buf, size_t len, galn_plan_t *p, char *err);
/* Validate, then write <prefix>.plan atomically (a temporary file, then rename). Sets p->fp. */
int galn_plan_write(const char *prefix, galn_plan_t *p, char *err);
/* Read and validate a plan file (e.g. "<prefix>.plan"). */
int galn_plan_read(const char *fn, galn_plan_t *p, char *err);
/* Resume check: 1 if the plan has this format, input (absolute path, bytes, mtime) and part size, else 0 with err
 * naming the field that differs. */
int galn_plan_matches(const galn_plan_t *p, const char *input_abs, int64_t bytes, int64_t mtime, int64_t part_size, char *err);
void galn_plan_free(galn_plan_t *p);

/* ---- .done markers ---- */

/* Sizes of a part's .pac, .bwt and .sa for l_pac bases (as bwa writes them) */
void galn_part_file_sizes(int64_t l_pac, int64_t *pac, int64_t *bwt, int64_t *sa);
/* Write <part_prefix>.done (atomically) from the 5 files on disk; call it after all 5 are closed. */
int galn_done_write(const char *part_prefix, char *err);
/* 0 if <part_prefix>.done exists and matches the 5 files on disk (and, for l_pac >= 0, the sizes for l_pac). */
int galn_done_verify(const char *part_prefix, int64_t l_pac, char *err);

/* ---- the index kind, for aln / samse / sampe (SPEC section 2), before any other work ----
 *  0: no <prefix>.plan: the 0.2.7 path, unchanged (it finds <prefix>.bwt or <prefix>.64.bwt, or reports a missing
 *     index as before). Costs one stat().
 *  1: multi-part: <prefix>.plan read into *plan (if plan is not NULL; free it with galn_plan_free), no
 *     <prefix>.bwt or <prefix>.64.bwt, and every part has a .done that matches and 5 readable files (access R_OK).
 * <0: error, err says why: -1 both a single index and a plan; -2 the plan cannot be read; -3 a part is missing,
 *     incomplete or cannot be read. */
int galn_index_kind(const char *prefix, galn_plan_t *plan, char *err);

/* ---- the .sai container ---- */

#define GALN_CTR_MAGIC "GSA\1"
#define GALN_CTR_END_MAGIC "GSAE"
#define GALN_CTR_VERSION 1
#define GALN_CTR_HEADER_BYTES 32
#define GALN_SAI_HEADER_BYTES 68   /* "SAI\1" + gap_opt_t */
static inline uint64_t galn_ctr_trailer_bytes(uint32_t n_parts) { return 16 * (uint64_t)n_parts + 12; }
static inline uint64_t galn_sai_read_bytes(int32_t n_aln) { return 4 + 24 * (uint64_t)n_aln; }   /* one read's block */

/* Low level: the 32-byte header and the trailer */
int galn_ctr_write_header(FILE *fp, uint32_t n_parts, uint64_t n_reads, uint64_t plan_fp);
int galn_ctr_write_trailer(FILE *fp, uint32_t n_parts, const uint64_t *off, const uint64_t *len);

/* Writer that counts the bytes (works on stdout and pipes):
 *   galn_ctrw_open(&w, fp, P, n_reads, plan_fp);           header
 *   for each part: galn_ctrw_begin(&w);                     section w.cur starts at w.pos
 *       galn_ctrw_write(&w, buf, n)                         fwrite + count, or
 *       write to w.fp yourself (e.g. sai_write_header/sai_write_read) and galn_ctrw_add(&w, bytes)
 *     galn_ctrw_end(&w);
 *   galn_ctrw_close(&w);                                    trailer (after exactly P sections), fflush, frees */
typedef struct {
	FILE *fp;
	uint32_t n_parts, cur;     /* sections; sections finished */
	int in_section;
	uint64_t pos;              /* bytes written so far */
	uint64_t *off, *len;
} galn_ctrw_t;
int galn_ctrw_open(galn_ctrw_t *w, FILE *fp, uint32_t n_parts, uint64_t n_reads, uint64_t plan_fp);
int galn_ctrw_begin(galn_ctrw_t *w);
int galn_ctrw_write(galn_ctrw_t *w, const void *buf, size_t n);
void galn_ctrw_add(galn_ctrw_t *w, uint64_t n);
int galn_ctrw_end(galn_ctrw_t *w);
int galn_ctrw_close(galn_ctrw_t *w);

/* 1: fn starts with the container magic; 0: a plain .sai ("SAI\1"); -1 neither, or unreadable (err) */
int galn_sai_kind(const char *fn, char *err);

typedef struct {
	uint32_t version, n_parts;
	uint64_t n_reads, plan_fp, bytes;   /* bytes: file size */
	uint64_t *off, *len;                /* sections (malloc'd) */
	sai_gap_opt_t *opt;                 /* the gap_opt_t of each section (malloc'd) */
} galn_ctr_t;

/* Read the header and trailer of a container (a regular file) and the 68-byte .sai header of each section.
 * Checks the magics, version, reserved = 0, n_parts in header = trailer, sections contiguous from byte 32 to the
 * trailer, each section at least 68 bytes and starting with "SAI\1". With a plan: n_parts and plan_fp must equal
 * the plan's (the container was made for this index). Does not read the per-read blocks. */
int galn_ctr_read(const char *fn, const galn_plan_t *plan, galn_ctr_t *c, char *err);
/* 0 if the gap_opt_t of all sections are equal except n_threads */
int galn_ctr_same_opts(const galn_ctr_t *c, char *err);
/* Walk every section: exactly n_reads read blocks (n_aln >= 0) ending at the section end. Reads the whole file. */
int galn_ctr_verify_sections(const char *fn, const galn_ctr_t *c, char *err);
/* fopen(fn) positioned at the start of section j (its "SAI\1") */
FILE *galn_ctr_open_section(const char *fn, const galn_ctr_t *c, uint32_t j, char *err);
void galn_ctr_free(galn_ctr_t *c);

#ifdef __cplusplus
}
#endif

#endif
