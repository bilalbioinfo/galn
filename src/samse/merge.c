/* merge.c — `galn samse` on a multi-part index (G-ALN 0.2.8, merge rules
 * M1-M10 below).
 *
 * The index is <prefix>.plan with one bwa index per part (<prefix>.pNN), and the .sai is a container with one
 * section per part, each the .sai of that part (multipart.h). The output is one SAM/BAM in whole-database
 * coordinates: the header lists the records of all parts in input order (global rid = first_rid + local rid), and
 * a position is the part's base_offset + the position in the part. Three passes, so that one part index at a time
 * is in memory and the work per read stays that of 0.2.7:
 *   1. Read the FASTQ in batches and, side by side, each read's records in every section. Merge them (M1-M5,
 *      mp_merge), with the SA rows of part i moved to a virtual SA space: k += vbase[i], l += vbase[i], where
 *      vbase[i] = sum over j < i of (2 l_pac_j + 1) (the rows of part j's BWT). Then bwa_aln2seq_core and list_hits
 *      run unchanged on the merged list, as in 0.2.7's reader_main (galn_samse.c), with one srand48(seed) for the
 *      whole run (M6, M8, M9). The SA rows whose positions are needed (the main hit, s->multi) go to the spool
 *      file of their part.
 *   2. Per part: load its .bwt and .sa once and turn its rows into positions with bwa_sa2pos (a -1 at the part's own
 *      forward/reverse junction stays -1, otherwise + base_offset), in place in the spool file.
 *   3. Build the global bns (the part .ann/.amb, offsets shifted, holes appended) and the global .pac (the part .pac
 *      texts one after another, bit by bit), read the FASTQ and the sections again, merge and draw again (srand48
 *      again: the same draws), take each row's position from the spool in order (it must be the SA row of pass 1),
 *      and write the reads in input order with 0.2.7's per-read code (refine_read, sam_secondary, sam_line,
 *      bam_out) on the global bns and .pac. MAPQ comes from the merged c1/c2 (M7); the multi-hit filter compares
 *      global positions (M10).
 * Temporary files: one per part, 24 bytes per SA row, in a directory galn_samse.XXXXXX (galn sampe:
 * galn_sampe.XXXXXX) made in --tmp-dir (only there), else in the first of these where it can be made: the directory of -f (when -f is a regular file or does not
 * exist yet; the current directory without -f), $TMPDIR, the current directory, /tmp. The files are deleted (and the
 * directory removed) as soon as they are open, and used through their descriptors: their space is freed however galn
 * ends, SIGKILL and crashes included. (Where a file system keeps the directory until the files are closed, it is
 * removed at the end, after an error and on SIGINT, SIGTERM, SIGHUP and SIGPIPE.)
 * GALN_SAMSE_MERGE_DUMP=FILE: the merged records and the draw of every read in pass 1 (format at mp_dump).
 * The merge, the spools, pass 2 and the global bns/.pac are exported (merge.h): galn sampe on a multi-part index
 * (galn_sampe.c) is built from them, with one mp_t per end and two spools (main hits, other rows).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <limits.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <signal.h>
#include <pthread.h>
#include <omp.h>
#include "sam_common.h"
#include "bwase.h"
#include "utils.h"
#include "version.h"
#include "bam_out.h"
#include "khash.h"
#include "merge.h"

KHASH_MAP_INIT_STR(mp_name, int64_t)

int bwa_approx_mapQ(const bwa_seq_t *p, int mm);   /* bwase.c */

#define MP_BATCH 0x40000      /* reads per batch, as galn_samse.c */
#define MP_QUEUE 2            /* batches the reader may prepare ahead */
#ifndef MP_CHUNK
#define MP_CHUNK (1 << 20)    /* rows per step of pass 2 (both chunk sizes can be set at compile time, for tests) */
#endif
#ifndef MP_PAC_CHUNK
#define MP_PAC_CHUNK (64 << 20)  /* bytes of a part .pac per step */
#endif

static const char *mp_tool = "samse";   /* the tag of the messages: "[galn samse]" or "[galn sampe]" */

void mp_set_tool(const char *tool) { mp_tool = tool; }

/* the run whose temporary files are removed after an error, exit() or a signal: its directory (NULL: none) and
 * spools */
static struct {
	char *volatile dir;
	volatile int dir_gone;            /* the directory was removed at once */
	mp_spool_t *volatile sp[2];
} mp_reg;

void mp_cleanup(void)   /* unlink() and rmdir() only: also called from the signal handler */
{
	int s, i;
	char *dir = mp_reg.dir;
	if (!dir) return;
	if (!mp_reg.dir_gone) {
		for (s = 0; s < 2; ++s) {
			mp_spool_t *sp = mp_reg.sp[s];
			if (sp && sp->fn)
				for (i = 0; i < sp->P; ++i)
					if (sp->fn[i]) unlink(sp->fn[i]);
		}
		rmdir(dir);
	}
	mp_reg.dir = 0;
}

/* exit() anywhere (err_fatal, xopen, ... of the bwa code) and the signals that end the process (Ctrl-C, Slurm's
 * SIGTERM at the time limit, SIGPIPE when the reader of stdout stops early) remove the temporary files too; after
 * the clean-up the signal is raised again with its default action, so the exit status is unchanged */
static void mp_atexit(void) { mp_cleanup(); }

static void mp_on_signal(int sig)
{
	mp_cleanup();
	signal(sig, SIG_DFL);
	raise(sig);
}

static void mp_catch(int sig)
{
	struct sigaction sa, old;
	if (sigaction(sig, 0, &old) == 0 && old.sa_handler == SIG_IGN) return; // ignored by the caller (nohup, ...): keep it
	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = mp_on_signal;
	sigemptyset(&sa.sa_mask);
	sigaction(sig, &sa, 0);
}

void mp_register(char *dir, mp_spool_t *sp0, mp_spool_t *sp1)
{
	mp_reg.sp[0] = sp0;
	mp_reg.sp[1] = sp1;
	mp_reg.dir_gone = 0;
	mp_reg.dir = dir;
	atexit(mp_atexit);
	mp_catch(SIGINT); mp_catch(SIGTERM); mp_catch(SIGHUP); mp_catch(SIGPIPE);
}

int mp_remove_dir(void)
{
	return mp_reg.dir_gone = rmdir(mp_reg.dir) == 0;
}

void mp_die(const char *fmt, ...)
{
	va_list ap;
	fprintf(stderr, "[galn %s] ", mp_tool);
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
	fputc('\n', stderr);
	mp_cleanup();
	exit(1);
}

/* ---- the container on a multi-part index, and the spool files ---- */

int mp_init(mp_t *m, const galn_plan_t *plan, const char *prefix, const char *fn_sai)
{
	uint64_t vb = 0;
	int i;
	m->P = plan->n_parts;
	m->plan = plan;
	m->fn_sai = fn_sai;
	m->pp = (char**)calloc(m->P, sizeof(char*));
	m->vbase = (uint64_t*)calloc(m->P, sizeof(uint64_t));
	m->seq_len = (uint64_t*)calloc(m->P, sizeof(uint64_t));
	m->fp = (FILE**)calloc(m->P, sizeof(FILE*));
	m->left = (uint64_t*)calloc(m->P, sizeof(uint64_t));
	m->a = (bwt_aln1_t**)calloc(m->P, sizeof(bwt_aln1_t*));
	m->n_a = (int*)calloc(m->P, sizeof(int));
	m->m_a = (int*)calloc(m->P, sizeof(int));
	if (!m->pp || !m->vbase || !m->seq_len || !m->fp || !m->left || !m->a || !m->n_a || !m->m_a) return -1;
	for (i = 0; i < m->P; ++i) { // the virtual SA space: part i's rows 0..2 l_pac_i start at vbase[i]
		m->pp[i] = galn_part_prefix(prefix, i, m->P);
		m->seq_len[i] = 2 * (uint64_t)plan->part[i].l_pac;
		m->vbase[i] = vb;
		vb += m->seq_len[i] + 1;
	}
	return 0;
}

void mp_free(mp_t *m)
{
	int i;
	for (i = 0; i < m->P; ++i) { free(m->pp[i]); free(m->a[i]); }
	free(m->pp); free(m->vbase); free(m->seq_len); free(m->fp); free(m->left); free(m->a); free(m->n_a); free(m->m_a);
	free(m->mr); free(m->aln);
	galn_ctr_free(&m->ctr);
}

char *mp_tmpdir(const char *fn_out, const char *tmp_dir)
{
	kstring_t s = {0, 0, 0}, fdir = {0, 0, 0}, tried = {0, 0, 0};
	const char *cand[5], *tmp = getenv("TMPDIR");
	struct stat so;
	int nc = 0, c;
	if (tmp_dir) cand[nc++] = tmp_dir;
	else {
		if (!fn_out) cand[nc++] = ".";
		else if (stat(fn_out, &so) == 0? S_ISREG(so.st_mode) : errno == ENOENT) { // not /dev/stdout, /dev/null, ...
			if (strrchr(fn_out, '/')) kputsn(fn_out, strrchr(fn_out, '/') == fn_out? 1 : (int)(strrchr(fn_out, '/') - fn_out), &fdir);
			else kputc('.', &fdir);
			cand[nc++] = fdir.s;
		}
		if (tmp && *tmp) cand[nc++] = tmp;
		if (fn_out) cand[nc++] = ".";
		cand[nc++] = "/tmp";
	}
	for (c = 0; c < nc; ++c) {
		s.l = 0;
		kputs(cand[c], &s);
		ksprintf(&s, "/galn_%s.XXXXXX", mp_tool);
		if (mkdtemp(s.s)) break;
		ksprintf(&tried, "%s%s: %s", tried.l? "; " : "", s.s, strerror(errno));
	}
	free(fdir.s);
	if (c == nc) {
		fprintf(stderr, "[galn %s] cannot make a temporary directory (%s); choose another place with --tmp-dir\n", mp_tool, tried.s);
		free(tried.s); free(s.s);
		return 0;
	}
	free(tried.s);
	return s.s;
}

void mp_spool_create(mp_spool_t *sp, int P, const char *dir, const char *name)
{
	int i;
	sp->P = P;
	sp->fn = (char**)calloc(P, sizeof(char*));
	sp->fr = (FILE**)calloc(P, sizeof(FILE*));
	sp->fd = (int*)malloc(P * sizeof(int));
	sp->n_rows = (uint64_t*)calloc(P, sizeof(uint64_t));
	sp->i_rows = (uint64_t*)calloc(P, sizeof(uint64_t));
	if (!sp->fn || !sp->fr || !sp->fd || !sp->n_rows || !sp->i_rows) mp_die("out of memory");
	for (i = 0; i < P; ++i) sp->fd[i] = -1;
	for (i = 0; i < P; ++i) {
		kstring_t f = {0, 0, 0};
		ksprintf(&f, "%s/%s.%d", dir, name, i);
		sp->fn[i] = f.s;
	}
	for (i = 0; i < P; ++i) { // deleted at once, used through the descriptor: nothing is left however galn ends
		if ((sp->fd[i] = open(sp->fn[i], O_RDWR | O_CREAT | O_EXCL, 0600)) < 0) mp_die("cannot write %s: %s", sp->fn[i], strerror(errno));
		unlink(sp->fn[i]);
	}
}

void mp_spool_write(mp_spool_t *sp)
{
	int i;
	for (i = 0; i < sp->P; ++i) {
		int d = dup(sp->fd[i]);
		if (d < 0 || !(sp->fr[i] = fdopen(d, "wb"))) mp_die("cannot write %s: %s", sp->fn[i], strerror(errno));
		setvbuf(sp->fr[i], 0, _IOFBF, 1 << 20);
	}
}

uint64_t mp_spool_end_write(mp_spool_t *sp)
{
	uint64_t n = 0;
	int i;
	for (i = 0; i < sp->P; ++i) {
		if (fclose(sp->fr[i]) != 0) mp_die("cannot write %s: %s", sp->fn[i], strerror(errno));
		sp->fr[i] = 0;
		n += sp->n_rows[i];
	}
	return n;
}

void mp_spool_read(mp_spool_t *sp)
{
	int i;
	for (i = 0; i < sp->P; ++i) { // (a dup shares the file offset: back to the start)
		int d = lseek(sp->fd[i], 0, SEEK_SET) == 0? dup(sp->fd[i]) : -1;
		if (d < 0 || !(sp->fr[i] = fdopen(d, "rb"))) mp_die("cannot read %s: %s", sp->fn[i], strerror(errno));
		setvbuf(sp->fr[i], 0, _IOFBF, 1 << 20);
	}
}

void mp_spool_close(mp_spool_t *sp)
{
	int i;
	for (i = 0; i < sp->P; ++i) {
		if (sp->i_rows[i] != sp->n_rows[i]) mp_die("internal error: part %d: %llu of %llu SA rows used in pass 3", i,
		                                           (unsigned long long)sp->i_rows[i], (unsigned long long)sp->n_rows[i]);
		fclose(sp->fr[i]);
		sp->fr[i] = 0;
		close(sp->fd[i]); // its space is freed now
		sp->fd[i] = -1;
	}
}

void mp_spool_free(mp_spool_t *sp)
{
	int i;
	if (sp->fn) for (i = 0; i < sp->P; ++i) free(sp->fn[i]);
	free(sp->fn); free(sp->fr); free(sp->fd); free(sp->n_rows); free(sp->i_rows);
	memset(sp, 0, sizeof(*sp));
}

/* ---- pass 1 and 3: the records of a read in every section, merged ---- */

void mp_open_sections(mp_t *m)
{
	int i;
	for (i = 0; i < m->P; ++i) {
		FILE *fp = fopen(m->fn_sai, "rb");
		if (!fp) mp_die("cannot open %s: %s", m->fn_sai, strerror(errno));
		setvbuf(fp, 0, _IOFBF, 1 << 20);
		if (fseeko(fp, (off_t)(m->ctr.off[i] + GALN_SAI_HEADER_BYTES), SEEK_SET) != 0) mp_die("cannot seek in %s", m->fn_sai);
		m->fp[i] = fp;
		m->left[i] = m->ctr.len[i] - GALN_SAI_HEADER_BYTES;
	}
}

/* every section read to its end (after the last read) */
void mp_close_sections(mp_t *m)
{
	int i;
	for (i = 0; i < m->P; ++i) {
		if (m->left[i] != 0)
			mp_die("%s: section %d holds more reads than the %llu in the FASTQ: the .sai was made from other reads", m->fn_sai, i,
			       (unsigned long long)m->n_reads);
		fclose(m->fp[i]);
		m->fp[i] = 0;
	}
}

/* the records of the next read in section i */
static void mp_read_block(mp_t *m, int i)
{
	int32_t n;
	int j;
	if (m->left[i] < 4)
		mp_die("%s: section %d ends at read %llu: the .sai has fewer reads than the FASTQ (made from other reads?)", m->fn_sai, i,
		       (unsigned long long)m->n_reads);
	err_fread_noeof(&n, 4, 1, m->fp[i]);
	if (n < 0 || 24 * (uint64_t)n > m->left[i] - 4)
		mp_die("%s: section %d, read %llu: bad number of records (%d)", m->fn_sai, i, (unsigned long long)m->n_reads, n);
	m->left[i] -= 4 + 24 * (uint64_t)n;
	if (n > m->m_a[i]) {
		m->m_a[i] = n;
		m->a[i] = (bwt_aln1_t*)realloc(m->a[i], sizeof(bwt_aln1_t) * n);
		if (!m->a[i]) mp_die("out of memory");
	}
	err_fread_noeof(m->a[i], sizeof(bwt_aln1_t), n, m->fp[i]);
	for (j = 0; j < n; ++j)
		if (m->a[i][j].k > m->a[i][j].l || m->a[i][j].l > m->seq_len[i])
			mp_die("%s: section %d, read %llu: SA interval [%llu, %llu] outside part %d (%llu rows): the .sai was not made for this index",
			       m->fn_sai, i, (unsigned long long)m->n_reads, (unsigned long long)m->a[i][j].k,
			       (unsigned long long)m->a[i][j].l, i, (unsigned long long)m->seq_len[i] + 1);
	m->n_a[i] = n;
}

static inline int mp_diff(const bwt_aln1_t *a, int gape) { return a->n_mm + a->n_gapo + (gape? a->n_gape : 0); }

/* M5: score, then part, then the place in the part's .sai */
static int mp_rec_cmp(const void *x, const void *y)
{
	const mp_rec_t *a = (const mp_rec_t*)x, *b = (const mp_rec_t*)y;
	if (a->a.score != b->a.score) return a->a.score < b->a.score? -1 : 1;
	if (a->part != b->part) return a->part < b->part? -1 : 1;
	return a->idx < b->idx? -1 : a->idx > b->idx;
}

/* M1-M5 for read p: read its records of every part and merge them into m->aln (virtual SA rows), as bwa's search
 * on one index would have stopped (bwt_match_gap, bwtgap.c:143-175). Returns the number of merged records. */
int mp_merge(mp_t *m, const bwa_seq_t *p)
{
	int i, j, n = 0, tot = 0, S = INT_MAX, D = INT_MAX, max_diff;
	int gape = m->opt.mode & BWA_MODE_GAPE, nonstop = m->opt.mode & BWA_MODE_NONSTOP;
	int64_t c1 = 0;
	for (i = 0; i < m->P; ++i) {
		mp_read_block(m, i);
		tot += m->n_a[i];
	}
	for (i = 0; i < m->P; ++i) // M2: the best score
		if (m->n_a[i] && (int)m->a[i][0].score < S) S = m->a[i][0].score;
	if (S == INT_MAX) return 0; // M1: no hit in any part
	for (i = 0; i < m->P; ++i) // M3: the smallest diff among the parts' first records with the best score
		if (m->n_a[i] && (int)m->a[i][0].score == S && mp_diff(m->a[i], gape) < D) D = mp_diff(m->a[i], gape);
	if (tot > m->m_mr) {
		m->m_mr = tot;
		m->mr = (mp_rec_t*)realloc(m->mr, sizeof(mp_rec_t) * tot);
		m->aln = (bwt_aln1_t*)realloc(m->aln, sizeof(bwt_aln1_t) * tot);
		if (!m->mr || !m->aln) mp_die("out of memory");
	}
	// M4 (not with -N): score <= S + s_mm and diff <= min(max_diff of the read, D + 1), as bwa_cal_sa_reg_gap and bwt_match_gap
	max_diff = m->opt.fnr > 0.0? bwa_cal_maxdiff(p->len, BWA_AVG_ERR, m->opt.fnr) : m->opt.max_diff;
	if (D + 1 < max_diff) max_diff = D + 1;
	for (i = 0; i < m->P; ++i)
		for (j = 0; j < m->n_a[i]; ++j) {
			const bwt_aln1_t *q = m->a[i] + j;
			if (!nonstop && ((int)q->score > S + m->opt.s_mm || mp_diff(q, gape) > max_diff)) continue;
			m->mr[n].a = *q;
			m->mr[n].part = i;
			m->mr[n++].idx = j;
			if ((int)q->score == S) c1 += q->l - q->k + 1;
		}
	if (!nonstop && c1 > m->opt.max_top2) { // the top2 break: more than max_top2 best hits leave no worse ones
		for (i = j = 0; i < n; ++i)
			if ((int)m->mr[i].a.score == S) m->mr[j++] = m->mr[i];
		n = j;
	}
	qsort(m->mr, n, sizeof(mp_rec_t), mp_rec_cmp); // M5
	for (i = 0; i < n; ++i) {
		m->aln[i] = m->mr[i].a;
		m->aln[i].k += m->vbase[m->mr[i].part];
		m->aln[i].l += m->vbase[m->mr[i].part];
	}
	return n;
}

/* the part of a virtual SA row */
int mp_part(const mp_t *m, uint64_t sa)
{
	int lo = 0, hi = m->P - 1;
	while (lo < hi) {
		int mid = (lo + hi + 1) >> 1;
		if (m->vbase[mid] <= sa) lo = mid;
		else hi = mid - 1;
	}
	return lo;
}

/* GALN_SAMSE_MERGE_DUMP (galn sampe: GALN_SAMPE_MERGE_DUMP): one line per read in pass 1, tab-separated:
 *   1 read number (0-based; galn sampe: 2i for read 1 of pair i, 2i+1 for read 2)  2 read name
 *   3 the merged list after M1-M5, in its order: part:score:n_mm:n_gapo:n_gape:n_ins:n_del:k:l per record, separated by
 *     ',' ("-" if empty); k and l are rows of the part's own BWT (as in its .sai)
 *   4 type (0 no hit, 1 unique, 2 repeat)  5 c1  6 c2
 *   7 the drawn main hit part:sa (sa in the part's own BWT; "-" if no hit)
 *   8 s->multi before positions are known (XA hits, or the -k list): part:sa:gap:mm:ref_shift separated by ',' ("-")
 */
void mp_dump(const mp_t *m, FILE *fp, uint64_t rd, const bwa_seq_t *p, int n)
{
	int i;
	fprintf(fp, "%llu\t%s\t", (unsigned long long)rd, p->name);
	for (i = 0; i < n; ++i) {
		const mp_rec_t *r = m->mr + i;
		fprintf(fp, "%s%d:%d:%d:%d:%d:%d:%d:%llu:%llu", i? "," : "", r->part, (int)r->a.score, (int)r->a.n_mm, (int)r->a.n_gapo,
		        (int)r->a.n_gape, (int)r->a.n_ins, (int)r->a.n_del, (unsigned long long)r->a.k, (unsigned long long)r->a.l);
	}
	fprintf(fp, "%s\t%d\t%d\t%d\t", n? "" : "-", p->type, (int)p->c1, (int)p->c2);
	if (p->type == BWA_TYPE_NO_MATCH) fputc('-', fp);
	else {
		int j = mp_part(m, p->sa);
		fprintf(fp, "%d:%llu", j, (unsigned long long)(p->sa - m->vbase[j]));
	}
	fputc('\t', fp);
	for (i = 0; i < p->n_multi; ++i) {
		const bwt_multi1_t *q = p->multi + i;
		int j = mp_part(m, q->pos);
		fprintf(fp, "%s%d:%llu:%d:%d:%d", i? "," : "", j, (unsigned long long)(q->pos - m->vbase[j]), (int)q->gap, (int)q->mm,
		        q->ref_shift);
	}
	fprintf(fp, "%s\n", p->n_multi? "" : "-");
}

/* M6, M8, M9: the main hit and the alternative hits of read p, as 0.2.7's reader_main (galn_samse.c) */
static void mp_draw(mp_t *m, bwa_seq_t *p)
{
	int n = mp_merge(m, p);
	bwa_aln2seq_core(n, m->aln, p, 1, m->k? 0 : m->n_occ);
	if (m->k) list_hits(n, m->aln, p, m->k);
	if (m->dump) mp_dump(m, m->dump, m->n_reads, p, n);
}

void mp_put_row(const mp_t *g, mp_spool_t *sp, uint64_t sa, int ref_len)
{
	mp_row_t r;
	int i = mp_part(g, sa);
	r.sa = sa; r.ref_len = ref_len; r.strand = 0; r.pos = (uint64_t)-1;
	err_fwrite(&r, sizeof(r), 1, sp->fr[i]);
	++sp->n_rows[i];
}

void mp_get_row(const mp_t *g, mp_spool_t *sp, uint64_t sa, int ref_len, mp_row_t *r)
{
	int i = mp_part(g, sa);
	if (sp->i_rows[i] >= sp->n_rows[i] || fread(r, sizeof(*r), 1, sp->fr[i]) != 1 || r->sa != sa || r->ref_len != ref_len)
		mp_die("internal error: read %llu: SA row %llu (part %d, length %d) is not the row of pass 1", (unsigned long long)g->n_reads,
		       (unsigned long long)sa, i, ref_len);
	++sp->i_rows[i];
}

/* the SA rows whose positions bwa_cal_pac_pos_core and process_read (galn_samse.c) need, in their order:
 * pass 1 spools them, pass 3 takes their positions */
static void mp_rows(mp_t *m, bwa_seq_t *p, int pass)
{
	int j;
	mp_row_t r;
	if (p->type == BWA_TYPE_UNIQUE || p->type == BWA_TYPE_REPEAT) {
		if (pass == 1) mp_put_row(m, &m->sp, p->sa, p->len + p->ref_shift);
		else {
			mp_get_row(m, &m->sp, p->sa, p->len + p->ref_shift, &r);
			p->pos = r.pos;
			p->strand = r.strand;
		}
	}
	for (j = 0; j < p->n_multi; ++j) {
		bwt_multi1_t *q = p->multi + j;
		if (pass == 1) mp_put_row(m, &m->sp, q->pos, p->len + q->ref_shift);
		else {
			mp_get_row(m, &m->sp, q->pos, p->len + q->ref_shift, &r);
			q->pos = r.pos;
			q->strand = r.strand;
		}
	}
}

/* ---- reader thread (as galn_samse.c): batches of reads with their hits, in input order ---- */

typedef struct mp_batch_s {
	int n;                      /* reads; 0 marks the end of the input */
	bwa_seq_t *seqs;
	struct mp_batch_s *next;
} mp_batch_t;

typedef struct {
	mp_t *m;
	int pass;
	bwa_seqio_t *ks;
	pthread_mutex_t mu;
	pthread_cond_t c;
	mp_batch_t *head, *tail, *done;
	int n_queued;
} mp_reader_t;

static void mp_free_done(mp_reader_t *R)
{
	mp_batch_t *b, *next;
	pthread_mutex_lock(&R->mu);
	b = R->done; R->done = 0;
	pthread_mutex_unlock(&R->mu);
	for (; b; b = next) {
		next = b->next;
		bwa_free_read_seq(b->n, b->seqs);
		free(b);
	}
}

static void mp_batch_done(mp_reader_t *R, mp_batch_t *b)
{
	pthread_mutex_lock(&R->mu);
	b->next = R->done; R->done = b;
	pthread_cond_broadcast(&R->c);
	pthread_mutex_unlock(&R->mu);
}

static void *mp_reader_main(void *arg)
{
	mp_reader_t *R = (mp_reader_t*)arg;
	mp_t *m = R->m;
	for (;;) {
		int i, n_seqs = 0;
		mp_free_done(R);
		bwa_seq_t *seqs = bwa_read_seq(R->ks, MP_BATCH, &n_seqs, m->opt.mode, m->opt.trim_qual);
		mp_batch_t *b = (mp_batch_t*)calloc(1, sizeof(mp_batch_t));
		if (seqs) {
			for (i = 0; i < n_seqs; ++i) { // the only use of drand48, in input order
				mp_draw(m, seqs + i);
				mp_rows(m, seqs + i, R->pass);
				++m->n_reads;
			}
			b->n = n_seqs;
			b->seqs = seqs;
		}
		pthread_mutex_lock(&R->mu);
		while (R->n_queued >= MP_QUEUE) {
			if (R->done) {
				pthread_mutex_unlock(&R->mu);
				mp_free_done(R);
				pthread_mutex_lock(&R->mu);
				continue;
			}
			pthread_cond_wait(&R->c, &R->mu);
		}
		if (R->tail) R->tail->next = b; else R->head = b;
		R->tail = b;
		++R->n_queued;
		pthread_cond_broadcast(&R->c);
		pthread_mutex_unlock(&R->mu);
		if (!seqs) break;
	}
	return 0;
}

static mp_batch_t *mp_next_batch(mp_reader_t *R)
{
	mp_batch_t *b;
	pthread_mutex_lock(&R->mu);
	while (!R->head) pthread_cond_wait(&R->c, &R->mu);
	b = R->head;
	R->head = b->next;
	if (!R->head) R->tail = 0;
	--R->n_queued;
	pthread_cond_broadcast(&R->c);
	pthread_mutex_unlock(&R->mu);
	return b;
}

/* process_read of galn_samse.c with the positions of pass 2 (global, set by mp_rows) in place of bwa_sa2pos */
static int mp_process_read(const bntseq_t *bns, ubyte_t *pac, const gap_opt_t *opt, int k, int no_unal,
                           bwa_seq_t *s, kstring_t *md, kstring_t *sec, kstring_t *out)
{
	int j, n_multi, len = s->len, n_sec = 0;
	// bwa_cal_pac_pos_core: mapping quality from the merged c1 and c2 (M7)
	if (s->type == BWA_TYPE_UNIQUE || s->type == BWA_TYPE_REPEAT) {
		int max_diff = opt->fnr > 0.0? bwa_cal_maxdiff(s->len, BWA_AVG_ERR, opt->fnr) : opt->max_diff;
		s->seQ = s->mapQ = bwa_approx_mapQ(s, max_diff);
		if (s->pos == (bwtint_t)-1) s->type = BWA_TYPE_NO_MATCH;
	}
	for (j = n_multi = 0; j < s->n_multi; ++j) { // global positions (M10)
		bwt_multi1_t *q = s->multi + j;
		if (q->pos != s->pos && q->pos != (bwtint_t)-1)
			s->multi[n_multi++] = *q;
	}
	s->n_multi = n_multi;
	refine_read(bns, pac, s, md); // bwa_refine_gapped
	if (k > 0) {
		sec->l = 0;
		if (s->type != BWA_TYPE_NO_MATCH) n_sec = sam_secondary(sec, bns, pac, s, 0, len, k - 1, opt->mode, md);
		for (j = 0; j < s->n_multi; ++j) free(s->multi[j].cigar);
		s->n_multi = 0; // no XA tag
	}
	// bwa_print_sam1
	out->l = 0;
	sam_line(out, bns, s, 0, opt->mode, opt->max_top2);
	if (no_unal && n_sec == 0 && (atoi(strchr(out->s, '\t') + 1) & SAM_FSU)) out->l = 0;
	else if (n_sec) kputsn(sec->s, sec->l, out);
	return n_sec;
}

/* ---- pass 2: positions, one part index at a time ---- */

static void mp_pio(int fd, void *buf, size_t n, uint64_t off, int wr, const char *fn)
{
	size_t d = 0;
	while (d < n) {
		ssize_t r = wr? pwrite(fd, (char*)buf + d, n - d, (off_t)(off + d)) : pread(fd, (char*)buf + d, n - d, (off_t)(off + d));
		if (r < 0 && errno == EINTR) continue;
		if (r <= 0) mp_die("cannot %s %s: %s", wr? "write" : "read", fn, r < 0? strerror(errno) : "end of file");
		d += (size_t)r;
	}
}

void mp_pass2(const mp_t *g, mp_spool_t *const *sp, int n_sp, int raw, int verbose)
{
	mp_row_t *buf = (mp_row_t*)malloc(sizeof(mp_row_t) * MP_CHUNK);
	int i, s;
	if (!buf) mp_die("out of memory");
	for (i = 0; i < g->P; ++i) {
		const galn_part_t *pt = g->plan->part + i;
		double t = omp_get_wtime(), t_load;
		uint64_t r0, base = g->vbase[i], n_junction = 0, n_rows = 0;
		bntseq_t lb;
		bwt_t *bwt;
		for (s = 0; s < n_sp; ++s) n_rows += sp[s]->n_rows[i];
		if (n_rows == 0) continue;
		bwt = load_bwt_sa(g->pp[i]);
		if (bwt->seq_len != g->seq_len[i])
			mp_die("%s.bwt has %llu bases, the plan says %lld (2 x l_pac)", g->pp[i], (unsigned long long)bwt->seq_len, 2 * (long long)pt->l_pac);
		t_load = omp_get_wtime() - t;
		memset(&lb, 0, sizeof(lb));
		lb.l_pac = pt->l_pac; // bwa_sa2pos needs only l_pac
		for (s = 0; s < n_sp; ++s) {
			int fd = sp[s]->fd[i];
			const char *fn = sp[s]->fn[i];
			for (r0 = 0; r0 < sp[s]->n_rows[i]; r0 += MP_CHUNK) {
				int64_t j, n = sp[s]->n_rows[i] - r0 < MP_CHUNK? (int64_t)(sp[s]->n_rows[i] - r0) : MP_CHUNK;
				mp_pio(fd, buf, n * sizeof(mp_row_t), r0 * sizeof(mp_row_t), 0, fn);
				if (raw) {
					#pragma omp parallel for schedule(dynamic, 1024)
					for (j = 0; j < n; ++j) buf[j].pos = bwt_sa(bwt, buf[j].sa - base); // pos_f, for mp_pf2pos
				} else {
					#pragma omp parallel for schedule(dynamic, 1024) reduction(+:n_junction)
					for (j = 0; j < n; ++j) {
						mp_row_t *r = buf + j;
						int strand;
						bwtint_t pos = bwa_sa2pos(&lb, bwt, r->sa - base, r->ref_len, &strand);
						r->pos = pos == (bwtint_t)-1? pos : pos + (bwtint_t)pt->base_offset; // a -1 (junction) stays -1
						r->strand = strand;
						n_junction += pos == (bwtint_t)-1;
					}
				}
				mp_pio(fd, buf, n * sizeof(mp_row_t), r0 * sizeof(mp_row_t), 1, fn);
			}
		}
		bwt_destroy(bwt);
		if (verbose) {
			if (raw)
				fprintf(stderr, "[galn %s] pass 2, part %d: %llu rows, index %.2f s, positions %.2f s\n", mp_tool, i,
				        (unsigned long long)n_rows, t_load, omp_get_wtime() - t - t_load);
			else
				fprintf(stderr, "[galn %s] pass 2, part %d: %llu rows (%llu across the part's forward/reverse junction), index %.2f s, "
				        "positions %.2f s\n", mp_tool, i, (unsigned long long)n_rows, (unsigned long long)n_junction, t_load,
				        omp_get_wtime() - t - t_load);
		}
	}
	free(buf);
}

/* ---- the global bns and .pac (the whole database, as one bwa index would have them) ---- */

bntseq_t *mp_global_bns(const mp_t *m)
{
	const galn_plan_t *plan = m->plan;
	bntseq_t *g = (bntseq_t*)calloc(1, sizeof(bntseq_t));
	khash_t(mp_name) *h = kh_init(mp_name);
	int64_t n_holes = 0;
	int i, j, absent;
	if (plan->n_seqs > INT32_MAX) mp_die("the index has %lld sequences, more than SAM/BAM allow (2^31-1)", (long long)plan->n_seqs);
	g->l_pac = plan->l_pac;
	g->n_seqs = (int32_t)plan->n_seqs;
	g->anns = (bntann1_t*)calloc(g->n_seqs, sizeof(bntann1_t));
	if (!g->anns) mp_die("out of memory");
	for (i = 0; i < m->P; ++i) {
		const galn_part_t *pt = plan->part + i;
		bntseq_t *b = bns_restore(m->pp[i]);
		if (!b) mp_die("cannot read %s.ann/.amb", m->pp[i]);
		if (b->l_pac != pt->l_pac || b->n_seqs != pt->n_seqs)
			mp_die("%s.ann has %lld bases in %d sequences, the plan %lld in %lld: the part does not belong to this plan", m->pp[i],
			       (long long)b->l_pac, b->n_seqs, (long long)pt->l_pac, (long long)pt->n_seqs);
		if (i == 0) g->seed = b->seed;
		for (j = 0; j < b->n_seqs; ++j) {
			bntann1_t *a = g->anns + pt->first_rid + j;
			khint_t x;
			*a = b->anns[j];
			a->offset += pt->base_offset;
			free(a->anno); // not used by samse
			a->anno = 0;
			x = kh_put(mp_name, h, a->name, &absent);
			if (!absent)
				mp_die("the reference name %s is used twice (records %lld and %lld of the index): BAM needs unique names", a->name,
				       (long long)kh_val(h, x), (long long)(pt->first_rid + j));
			kh_val(h, x) = pt->first_rid + j;
		}
		if (n_holes + b->n_holes > INT32_MAX) mp_die("the index has more than 2^31-1 runs of ambiguous bases");
		if (b->n_holes) {
			g->ambs = (bntamb1_t*)realloc(g->ambs, (n_holes + b->n_holes) * sizeof(bntamb1_t));
			if (!g->ambs) mp_die("out of memory");
			for (j = 0; j < b->n_holes; ++j) {
				g->ambs[n_holes + j] = b->ambs[j];
				g->ambs[n_holes + j].offset += pt->base_offset;
			}
			n_holes += b->n_holes;
		}
		b->n_seqs = 0; // the names now belong to g
		bns_destroy(b);
	}
	g->n_holes = (int32_t)n_holes;
	kh_destroy(mp_name, h);
	return g;
}

/* the global .pac: base g of the whole database at pac[g>>2] >> ((~g&3)<<1) & 3, as load_pac() gives it for one
 * index; part i's bases start at base_offset_i, which need not be a multiple of 4 */
ubyte_t *mp_global_pac(const mp_t *m)
{
	const galn_plan_t *plan = m->plan;
	ubyte_t *g = (ubyte_t*)calloc(plan->l_pac / 4 + 2, 1), *buf = (ubyte_t*)malloc(MP_PAC_CHUNK);
	int i;
	if (!g || !buf) mp_die("out of memory: %lld bytes for the .pac of the whole database", (long long)(plan->l_pac / 4 + 2));
	for (i = 0; i < m->P; ++i) {
		const galn_part_t *pt = plan->part + i;
		int64_t l = pt->l_pac, nb = (l + 3) / 4, q = pt->base_offset >> 2, j0;
		int s = (int)(pt->base_offset & 3);
		ubyte_t prev = 0;
		kstring_t fn = {0, 0, 0};
		FILE *fp;
		ksprintf(&fn, "%s.pac", m->pp[i]);
		fp = xopen(fn.s, "rb");
		for (j0 = 0; j0 < nb; j0 += MP_PAC_CHUNK) {
			int64_t j, n = nb - j0 < MP_PAC_CHUNK? nb - j0 : MP_PAC_CHUNK;
			err_fread_noeof(buf, 1, n, fp);
			if (j0 + n == nb && (l & 3)) buf[n - 1] &= (ubyte_t)(0xff << (8 - 2 * (l & 3))); // bits after the last base
			if (s == 0) memcpy(g + q + j0, buf, n);
			else {
				#pragma omp parallel for schedule(static)
				for (j = 0; j < n; ++j) { // global byte q+j: the last s bases of local byte j-1, the first 4-s of byte j
					ubyte_t pv = j? buf[j - 1] : prev;
					g[q + j0 + j] |= (ubyte_t)((buf[j] >> 2 * s) | (j0 + j? (ubyte_t)(pv << (8 - 2 * s)) : 0));
				}
				prev = buf[n - 1];
			}
		}
		if (s && nb) g[q + nb] |= (ubyte_t)(prev << (8 - 2 * s)); // the last s bases; the next part fills the rest of this byte
		err_fclose(fp);
		free(fn.s);
	}
	free(buf);
	return g;
}

/* ---- one pass over the reads ---- */

typedef struct {
	const bntseq_t *bns;
	ubyte_t *pac;
	bam_out_t *B;
	const samse_args_t *a;
	long long n_sec;
	double t_wait, t_proc, t_write;
} mp_out_t;

/* pass 1 (O == NULL): merge, draw and spool; pass 3: merge, draw, positions and output */
static void mp_pass(mp_t *m, int pass, const char *fn_reads, mp_out_t *O)
{
	mp_reader_t R;
	inflate_t I;
	pthread_t tid;
	kstring_t *out = 0, *rec = 0;
	int i, bad = 0;
	memset(&R, 0, sizeof(R));
	R.m = m;
	R.pass = pass;
	m->n_reads = 0;
	mp_open_sections(m);
	R.ks = open_reads_threaded(m->opt.mode, fn_reads, &I);
	pthread_mutex_init(&R.mu, 0);
	pthread_cond_init(&R.c, 0);
	pthread_create(&tid, 0, mp_reader_main, &R);
	if (O) {
		out = (kstring_t*)calloc(MP_BATCH, sizeof(kstring_t));
		rec = O->B? (kstring_t*)calloc(MP_BATCH, sizeof(kstring_t)) : 0;
	}
	for (;;) {
		double t = omp_get_wtime();
		mp_batch_t *b = mp_next_batch(&R);
		int n = b->n;
		long long n_sec = 0;
		if (O) O->t_wait += omp_get_wtime() - t;
		if (n == 0) { free(b); break; }
		if (O) { // as the main loop of galn_samse.c
			const samse_args_t *a = O->a;
			t = omp_get_wtime();
			#pragma omp parallel
			{
				kstring_t md = {0, 0, 0}, sec = {0, 0, 0};
				int r;
				#pragma omp for schedule(dynamic, 256) reduction(+:bad,n_sec)
				for (r = 0; r < n; ++r) {
					n_sec += mp_process_read(O->bns, O->pac, &m->opt, a->k, a->no_unal, b->seqs + r, &md, &sec, &out[r]);
					if (rec) { // one record per line
						const char *p = out[r].s, *e = out[r].s + out[r].l;
						rec[r].l = 0;
						while (p < e) {
							const char *nl = (const char*)memchr(p, '\n', e - p);
							int l = nl? (int)(nl - p + 1) : (int)(e - p);
							if (bam_out_encode(O->B, p, l, &rec[r]) < 0) ++bad;
							p += l;
						}
					}
				}
				free(md.s); free(sec.s);
			}
			if (bad) mp_die("internal error: could not encode %d SAM lines as BAM", bad);
			O->n_sec += n_sec;
			O->t_proc += omp_get_wtime() - t; t = omp_get_wtime();
			if (rec) bam_out_write(O->B, n, rec);
			else for (i = 0; i < n; ++i) err_fwrite(out[i].s, 1, out[i].l, stdout);
			O->t_write += omp_get_wtime() - t;
		}
		mp_batch_done(&R, b);
	}
	pthread_join(tid, 0);
	mp_free_done(&R);
	bwa_seq_close(R.ks); // closes the pipe's read end, so the decompression thread always finishes
	inflate_join(&I);
	if (out) {
		for (i = 0; i < MP_BATCH; ++i) { free(out[i].s); if (rec) free(rec[i].s); }
		free(out); free(rec);
	}
	mp_close_sections(m);
	if (m->n_reads != m->ctr.n_reads)
		mp_die("%s holds %llu reads, the FASTQ %s %llu: the .sai was made from other reads", m->fn_sai, (unsigned long long)m->ctr.n_reads,
		       fn_reads, (unsigned long long)m->n_reads);
}

int galn_samse_multi(const samse_args_t *a, const galn_plan_t *plan)
{
	mp_t M, *m = &M;
	char err[GALN_ERRLEN], *dir;
	double t0 = omp_get_wtime(), t1, t2, t3;
	struct stat st;
	kstring_t pg = {0, 0, 0}, hdr = {0, 0, 0};
	bntseq_t *bns;
	ubyte_t *pac;
	mp_out_t O;
	mp_spool_t *sps[1];
	uint64_t n_rows = 0;
	const char *fn_dump = getenv("GALN_SAMSE_MERGE_DUMP");
	int i;

	mp_set_tool("samse");
	memset(m, 0, sizeof(M));
	m->n_occ = a->n_occ;
	m->k = a->k;

	// checks first: the container belongs to this plan, its sections have the same options, the reads are a file
	if (!a->fn_out && !a->sam_out && isatty(fileno(stdout))) {
		fprintf(stderr, "[galn samse] BAM output: use -f out.bam or redirect stdout (or --sam for SAM)\n");
		return 1;
	}
	if (galn_ctr_read(a->fn_sai, plan, &m->ctr, err) < 0 || galn_ctr_same_opts(&m->ctr, err) < 0) {
		fprintf(stderr, "[galn samse] %s\n", err);
		return 1;
	}
	if (stat(a->fn_reads, &st) != 0) {
		fprintf(stderr, "[galn samse] cannot open %s: %s\n", a->fn_reads, strerror(errno));
		return 1;
	}
	if (!S_ISREG(st.st_mode)) {
		fprintf(stderr, "[galn samse] %s: with a multi-part index the reads are read twice, so they must be a file (not a pipe)\n", a->fn_reads);
		return 1;
	}
	memcpy(&m->opt, &m->ctr.opt[0], sizeof(gap_opt_t));
	if (mp_init(m, plan, a->prefix, a->fn_sai) < 0) {
		fprintf(stderr, "[galn samse] out of memory\n");
		return 1;
	}

	// @PG as 0.2.7, plus the split; the header lists every record of every part, in input order (M10)
	ksprintf(&pg, "@PG\tID:galn\tPN:galn\tVN:%s\tCL:galn samse", GALN_VERSION);
	for (i = 0; i < a->argc; ++i) ksprintf(&pg, " %s", a->argv[i]);
	ksprintf(&pg, "\tDS:multi-part index of %d parts, part size %lld", m->P, (long long)plan->part_size);
	bwa_pg = pg.s;
	bwase_initialize();
	bns = mp_global_bns(m);
	sam_header(&hdr, bns, a->rg_line);
	if (!a->sam_out && hdr.l > INT32_MAX) {
		fprintf(stderr, "[galn samse] the SAM header of this index has %zu bytes, more than BAM allows (2^31-1): use --sam\n", hdr.l);
		return 1;
	}

	// temporary files: a directory in --tmp-dir, else in the first place where it can be made (see the top)
	if (!(dir = mp_tmpdir(a->fn_out, a->tmp_dir))) return 1;
	mp_register(dir, &m->sp, 0);
	mp_spool_create(&m->sp, m->P, dir, "rows");
	mp_remove_dir();
	if (fn_dump && !(m->dump = fopen(fn_dump, "w"))) mp_die("cannot write %s: %s", fn_dump, strerror(errno));
	if (a->fn_out) xreopen(a->fn_out, "w", stdout);
	fprintf(stderr, "[galn samse] multi-part index %s: %d parts, %lld sequences, %lld bases; temporary files in %s (deleted at once, "
	        "used while open)\n", a->prefix, m->P, (long long)plan->n_seqs, (long long)plan->l_pac, dir);

	// pass 1: merge and draw, spool the SA rows
	srand48(bns->seed); // once for the whole run, as bwa_sai2sam_se_core (M6)
	mp_spool_write(&m->sp);
	mp_pass(m, 1, a->fn_reads, 0);
	n_rows = mp_spool_end_write(&m->sp);
	if (m->dump) { if (fclose(m->dump) != 0) mp_die("cannot write %s", fn_dump); m->dump = 0; }
	t1 = omp_get_wtime();
	fprintf(stderr, "[galn samse] pass 1: %llu reads merged in %.1f s; %llu SA rows (%.1f MB spooled)\n", (unsigned long long)m->n_reads,
	        t1 - t0, (unsigned long long)n_rows, n_rows * sizeof(mp_row_t) / 1e6);

	// pass 2: positions, one part index at a time
	sps[0] = &m->sp;
	mp_pass2(m, sps, 1, 0, a->verbose);
	t2 = omp_get_wtime();
	fprintf(stderr, "[galn samse] pass 2: positions of %llu SA rows in %.1f s\n", (unsigned long long)n_rows, t2 - t1);

	// pass 3: the reads again with the same draws, the positions, and the output on the global bns and .pac
	pac = mp_global_pac(m);
	memset(&O, 0, sizeof(O));
	O.bns = bns; O.pac = pac; O.a = a;
	if (a->sam_out) err_fwrite(hdr.s, 1, hdr.l, stdout);
	else O.B = bam_out_open(stdout, a->level, hdr.s, bns);
	mp_spool_read(&m->sp);
	t3 = omp_get_wtime();
	srand48(bns->seed);
	mp_pass(m, 3, a->fn_reads, &O);
	mp_spool_close(&m->sp);
	if (O.B) bam_out_close(O.B);
	err_fflush(stdout);
	mp_cleanup();
	if (a->k) fprintf(stderr, "[galn samse] %llu reads in %.1f s; %lld secondary records\n", (unsigned long long)m->n_reads, omp_get_wtime() - t0, O.n_sec);
	else fprintf(stderr, "[galn samse] %llu reads in %.1f s\n", (unsigned long long)m->n_reads, omp_get_wtime() - t0);
	if (a->verbose)
		fprintf(stderr, "[galn samse] pass 1 %.2f s, pass 2 %.2f s, global .pac %.2f s, pass 3 %.2f s (waiting for reads %.2f s, per-read work %.2f s, "
		        "writing %s %.2f s); %d threads\n", t1 - t0, t2 - t1, t3 - t2, omp_get_wtime() - t3, O.t_wait, O.t_proc,
		        a->sam_out? "SAM" : "BAM", O.t_write, omp_get_max_threads());

	free(pac);
	bns_destroy(bns);
	free(hdr.s); free(pg.s);
	bwa_pg = 0;
	mp_spool_free(&m->sp);
	mp_free(m);
	free(dir);
	return 0;
}
