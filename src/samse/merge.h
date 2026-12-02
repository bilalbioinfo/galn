/* merge.h — `galn samse` and `galn sampe` on a multi-part index (merge.c): the per-read merge of the parts' .sai
 * records (M1-M5), the spool files of SA rows, the positions one part index at a time (pass 2), and the global bns
 * and .pac. galn_samse_multi (merge.c) and galn_sampe_multi (galn_sampe.c) are built from these. */
#ifndef GALN_SAMSE_MERGE_H
#define GALN_SAMSE_MERGE_H

#include <stdio.h>
#include <stdint.h>
#include "bwtaln.h"
#include "bntseq.h"
#include "multipart.h"

typedef struct {
	const char *prefix, *fn_sai, *fn_reads;   /* the three positional arguments */
	const char *fn_out, *tmp_dir, *rg_line;   /* -f, --tmp-dir, -r (NULL if not given) */
	int n_occ, k, no_unal, sam_out, level, verbose;
	int argc;
	char **argv;                              /* the arguments after `galn samse`, for @PG */
} samse_args_t;

/* galn_samse.c: -k, the first k hits of a .sai record list, best first (no random numbers) */
void list_hits(int n_aln, const bwt_aln1_t *aln, bwa_seq_t *s, int k);

/* galn samse on the multi-part index whose plan galn_index_kind() read (it returned 1). Returns the exit code;
 * plan is not freed. */
int galn_samse_multi(const samse_args_t *a, const galn_plan_t *plan);

/* ---- the multi-part machinery (merge.c), shared by galn samse and galn sampe ---- */

/* one SA row whose position is needed (24 bytes in a spool file) */
typedef struct {
	uint64_t sa;          /* virtual SA row (pass 1) */
	int32_t ref_len;      /* the length given to bwa_sa2pos: len + ref_shift (0: a raw row, see mp_pass2) */
	int32_t strand;       /* pass 2 */
	uint64_t pos;         /* pass 2: global position, or (uint64_t)-1; a raw row: pos_f in its part's BWT */
} mp_row_t;

/* a record of the merged list: the .sai record, its part and its place in that part's list */
typedef struct {
	bwt_aln1_t a;
	int part, idx;
} mp_rec_t;

/* a set of spool files, one per part (deleted at once, used through the descriptors) */
typedef struct {
	int P;
	char **fn;                    /* <dir>/<name>.<part> */
	int *fd;
	FILE **fr;                    /* pass 1: written; pass 3: read in the same order */
	uint64_t *n_rows, *i_rows;    /* rows written; rows read in pass 3 */
} mp_spool_t;

/* one container (one .sai of the reads) on a multi-part index */
typedef struct {
	int P;
	const galn_plan_t *plan;
	char **pp;                    /* part prefixes */
	uint64_t *vbase, *seq_len;    /* virtual SA space: first row and 2 l_pac of each part */
	gap_opt_t opt;                /* the container's options (section 0) */
	int n_occ, k;                 /* galn samse: -n, -k */
	/* the sections of the container */
	const char *fn_sai;
	galn_ctr_t ctr;
	FILE **fp;
	uint64_t *left;               /* bytes not read yet */
	bwt_aln1_t **a;               /* the current read's records of each part */
	int *n_a, *m_a;
	/* the merged list */
	mp_rec_t *mr;
	bwt_aln1_t *aln;
	int m_mr;
	mp_spool_t sp;                /* galn samse: the SA rows of its reads */
	FILE *dump;
	uint64_t n_reads;             /* reads of this pass so far */
} mp_t;

/* "samse" or "sampe": the tag of mp_die's and pass 2's messages, "[galn <tool>]" */
void mp_set_tool(const char *tool);
/* the message with the tool's tag, the temporary files removed, exit(1) */
void mp_die(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));

/* m->P, plan, pp, vbase, seq_len and the section arrays for the container fn_sai (not read here: m->ctr is the
 * caller's). Returns 0, or -1 when out of memory. */
int mp_init(mp_t *m, const galn_plan_t *plan, const char *prefix, const char *fn_sai);
void mp_free(mp_t *m);   /* what mp_init allocated, the merge scratch and the container */

/* the temporary directory <place>/galn_<tool>.XXXXXX: in tmp_dir (only there), else in the first place where it can
 * be made: the directory of fn_out (when it is a regular file or does not exist yet; the current directory without
 * fn_out), $TMPDIR, the current directory, /tmp. Returns it (malloc'd), or NULL after a message. */
char *mp_tmpdir(const char *fn_out, const char *tmp_dir);
/* the files removed after an error, exit() or a signal: the directory dir and up to two spools (NULL: none);
 * installs the atexit handler and the signal handlers. dir is not copied. */
void mp_register(char *dir, mp_spool_t *sp0, mp_spool_t *sp1);
/* the files of mp_register, removed now (unlink and rmdir only); the registry is cleared */
void mp_cleanup(void);
/* rmdir() of the registered directory once its spool files are deleted; returns 1 if it is gone */
int mp_remove_dir(void);

/* spool files <dir>/<name>.<part>, created (O_EXCL) and deleted at once; mp_die on failure */
void mp_spool_create(mp_spool_t *sp, int P, const char *dir, const char *name);
void mp_spool_write(mp_spool_t *sp);           /* pass 1: buffered writers */
uint64_t mp_spool_end_write(mp_spool_t *sp);   /* pass 1 done: flushed; returns the rows of all parts */
void mp_spool_read(mp_spool_t *sp);            /* pass 3: buffered readers from the start */
void mp_spool_close(mp_spool_t *sp);           /* pass 3 done: every row read (else mp_die); space freed */
void mp_spool_free(mp_spool_t *sp);
void mp_put_row(const mp_t *g, mp_spool_t *sp, uint64_t sa, int ref_len);
/* the next row of sa's part, which must be (sa, ref_len) (else mp_die: an internal error at read g->n_reads) */
void mp_get_row(const mp_t *g, mp_spool_t *sp, uint64_t sa, int ref_len, mp_row_t *r);

/* pass 1 and 3: the sections of a container */
void mp_open_sections(mp_t *m);
void mp_close_sections(mp_t *m);   /* every section read to its end */
/* M1-M5 for read p: its records of every part, merged into m->aln (virtual SA rows). Returns their number. */
int mp_merge(mp_t *m, const bwa_seq_t *p);
/* the part of a virtual SA row */
int mp_part(const mp_t *m, uint64_t sa);
/* a GALN_*_MERGE_DUMP line of read number rd (format in merge.c) */
void mp_dump(const mp_t *m, FILE *fp, uint64_t rd, const bwa_seq_t *p, int n);

/* pass 2: one part index at a time, the rows of the n_sp spools. raw = 0: bwa_sa2pos with each row's ref_len (a -1
 * at the part's own forward/reverse junction stays -1, otherwise + base_offset); raw = 1: pos = pos_f = bwt_sa() in
 * the part, for mp_pf2pos later. */
void mp_pass2(const mp_t *g, mp_spool_t *const *sp, int n_sp, int raw, int verbose);

/* the global bns (the part .ann/.amb, offsets shifted, holes appended) and the global .pac of the whole database */
bntseq_t *mp_global_bns(const mp_t *m);
ubyte_t *mp_global_pac(const mp_t *m);

/* the rest of bwa_sa2pos for a raw row of part i: pos_f in the part's forward/reverse text (L = the part's l_pac) as
 * a global position, or -1 across the part's own junction; the reverse clamp goes to the part's start */
static inline bwtint_t mp_pf2pos(const mp_t *g, int i, uint64_t pf, int ref_len, int *strand)
{
	uint64_t L = (uint64_t)g->plan->part[i].l_pac;
	int rev;
	*strand = 0;
	if (pf < L && L < pf + ref_len) return (bwtint_t)-1;
	rev = pf >= L;
	if (rev) pf = (L << 1) - 1 - pf; // bns_depos
	*strand = !rev;
	if (rev) pf = pf + 1 < (uint64_t)ref_len? 0 : pf - ref_len + 1;
	return pf + (uint64_t)g->plan->part[i].base_offset;
}

#endif
