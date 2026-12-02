/* galn_sampe.c — `galn sampe`: `bwa sampe` (BWA 0.7.19) with the index loaded once and the per-pair work
 * spread over all CPU cores, writing BAM (default) or SAM.
 *
 *   galn sampe [options] <prefix> <in1.sai> <in2.sai> <in1.fq> <in2.fq>
 *
 * Each batch of 262,144 pairs goes through the steps of bwa_sai2sam_pe_core / bwa_cal_pac_pos_pe in bwa's
 * order:
 *   reader thread  both ends and their .sai records; each read's hit among equally good ones
 *                  (bwa_aln2seq: the only use of drand48, called in bwa's order, so every read gets the same
 *                  hit as with bwa sampe). The reader prepares the next batch meanwhile and frees old ones.
 *   all cores      single-end positions and mapping qualities
 *   one thread     insert-size estimate from the whole batch (infer_isize)
 *   all cores      per pair: pairing (pairing), alternative hits, mate rescue by Smith-Waterman (the body
 *                  of bwa_paired_sw), gapped CIGAR/MD (refine_read) and both SAM lines (sam_line)
 *   main thread    BAM (or SAM) in input order
 * bwape.c is included unchanged, so infer_isize, pairing and bwa_sw_core are BWA's own functions (static
 * there). The alignments are the same as bwa sampe's; only the @PG header line differs.
 *
 * -k INT (as galn samse -k): up to INT records per read, the alternative hits as secondary records of their own
 * instead of the XA tag. After pairing, each mapped end lists the first INT rows of its .sai records (list_hits, best
 * first; no random numbers, so every main record is bwa's without XA), also when an end has more than -o hits (bwa
 * then skips pairing and XA). sam_secondary() writes them after the read's main record with the read's pair flags
 * and its mate's strand/unmapped bit, RNEXT/PNEXT/TLEN to the mate's main record, never flag 2. --no-unal leaves out
 * a pair only when neither read aligned (one read is never left out alone: an unaligned mate stays, placed at its
 * mate's position).
 *
 * A multi-part index (<prefix>.plan, G-ALN 0.2.8) with one .sai container per read file (galn_sampe_multi, below):
 * each read of a pair is merged over the parts as in galn samse (merge.c, M1-M5, with the options of its own
 * container), and drawn with one random-number stream for the whole run (bwa_aln2seq: read 1, then read 2 of each
 * pair, in input order). Three passes, as galn samse, so that one part's .bwt and .sa are in memory at a time:
 *   1. merge and draw; the SA rows whose positions can be needed go to two spools: the main hit of each mapped read,
 *      and the first R_j rows of each read's merged records (sampe_need: all rows when the pair can be paired, the
 *      XA rows, or the -k rows)
 *   2. per part: pos_f = bwt_sa() of every spooled row (a "raw" row; the rest of bwa_sa2pos is arithmetic on pos_f,
 *      the part's l_pac and the length, mp_pf2pos, done when the row is used, for whatever length bwa uses it with)
 *   3. merge and draw again (the same draws), then bwa's steps above on whole-database positions, the global .pac and
 *      L = the total l_pac (infer_isize, pairing, mate rescue), the rows of each pair from the spool: whole pairs are
 *      added to a row arena until it holds at least GALN_SAMPE_ROWS rows (default 2^24, 24 bytes each: 384 MiB), so
 *      it holds fewer than GALN_SAMPE_ROWS plus the rows of one pair (at most 2 x the largest of -o, max(-n,-N)+1
 *      and -k, see sampe_need), and its allocation never exceeds that either (sampe_rows).
 * Temporary disk: 24 bytes per spooled row. A pair that can be paired (both reads mapped, neither above -o) spools
 * every row of both reads, as bwa sampe computes every one of their positions (bwt_sa) in memory. Mostly unique pairs
 * spool a few rows, but repetitive genomes spool far more: 755,768 real aDNA pairs on mEleMax1 (default -o 100000)
 * spooled 420M rows = 10 GB, 556 rows or 13 KB per pair, i.e. about 1.3 TB per 100M such pairs. A lower -o or a
 * --tmp-dir with room lowers or holds it; the rows and MB are printed after pass 1.
 * Both read files must be files (they are read twice). GALN_SAMPE_MERGE_DUMP=FILE: the merged records and the draw of
 * every read in pass 1 (mp_dump, read number 2i for read 1 of pair i, 2i+1 for read 2).
 */
#include "bwape.c"

#include <unistd.h>
#include <errno.h>
#include <sys/stat.h>
#include <pthread.h>
#include <omp.h>
#include "sam_common.h"
#include "version.h"
#include "bam_out.h"
#include "multipart.h"
#include "merge.h"   /* list_hits (galn_samse.c) */

#define SAMPE_BATCH 0x40000   /* pairs per batch, as bwa sampe */
#define SAMPE_QUEUE 2         /* batches the reader may prepare ahead */

/* ---- positions: suffix-array rows of a read's .sai records as genome positions ----
 * Every position sampe uses goes through pe_row_pos: the main hit of end j (idx -1), the rows of pairing (idx: the
 * row's number over the records and their rows, in record order) and the alternative hits (idx: the place in
 * p->multi, which lists rows in record order from the first one). On one index this is bwa_sa2pos itself, called as
 * bwa calls it. On a multi-part index (bwt NULL) the rows are virtual (merge.c) and their pos_f come from pass 2: the
 * main hit's in mpf[j], the others as the first n[j] rows of end j's merged records in record order (rows[j]; every
 * row set sampe uses is such a prefix). */
typedef struct {
	const bntseq_t *bns;
	const bwt_t *bwt;             /* NULL: a multi-part index */
	const mp_t *g;                /* multi-part: the parts (virtual SA space) */
	const mp_row_t *rows[2];      /* multi-part: per end, rows (raw: pos = pos_f) of the merged records in order */
	int n[2];
	uint64_t mpf[2];              /* multi-part: per end, the main hit's pos_f */
} pe_pos_t;

static inline bwtint_t pe_row_pos(const pe_pos_t *ps, int j, int64_t idx, bwtint_t row, int ref_len, int *strand)
{
	uint64_t pf;
	if (ps->bwt) return bwa_sa2pos(ps->bns, ps->bwt, row, ref_len, strand);
	if (idx < 0) pf = ps->mpf[j];
	else {
		if (idx >= ps->n[j] || ps->rows[j][idx].sa != row)
			mp_die("internal error: read %d of a pair: SA row %llu (number %lld) is not among the %d rows of pass 1", j + 1,
			       (unsigned long long)row, (long long)idx, ps->n[j]);
		pf = ps->rows[j][idx].pos;
	}
	return mp_pf2pos(ps->g, mp_part(ps->g, row), pf, ref_len, strand);
}

/* the single-end part of bwa_cal_pac_pos_pe's first loop that follows bwa_aln2seq (no random numbers); j: the end */
static void se_pos(const pe_pos_t *ps, const gap_opt_t *gopt, bwa_seq_t *p, int j)
{
	if (p->type == BWA_TYPE_UNIQUE || p->type == BWA_TYPE_REPEAT) {
		int strand;
		int max_diff = gopt->fnr > 0.0? bwa_cal_maxdiff(p->len, BWA_AVG_ERR, gopt->fnr) : gopt->max_diff;
		p->seQ = p->mapQ = bwa_approx_mapQ(p, max_diff);
		p->pos = pe_row_pos(ps, j, -1, p->sa, p->len + p->ref_shift, &strand);
		p->strand = strand;
		if (p->pos == (bwtint_t)-1) p->type = BWA_TYPE_NO_MATCH;
	}
}

/* the alternative hits p->multi[] (rows) of end j as positions, without the main hit's position and junction hits */
static void multi_pos(const pe_pos_t *ps, bwa_seq_t *p, int j)
{
	int k, n_multi;
	for (k = 0, n_multi = 0; k < p->n_multi; ++k) {
		int strand;
		bwt_multi1_t *q = p->multi + k;
		q->pos = pe_row_pos(ps, j, k, q->pos, p->len + q->ref_shift, &strand);
		q->strand = strand;
		if (q->pos != p->pos && q->pos != (bwtint_t)-1)
			p->multi[n_multi++] = *q;
	}
	p->n_multi = n_multi;
}

/* one pair of bwa_cal_pac_pos_pe's second loop (pairing and alternative hits); d is per thread. kmax > 0 (-k): the
 * alternative hits are the first kmax rows of each mapped end's records (list_hits, no random numbers), listed after
 * pairing, also for an end with more than -o hits (bwa then skips pairing and the XA hits of the pair). */
static int pe_pair(const pe_pos_t *ps, bwa_seq_t *p[2], aln_buf_t *buf[2], int i, pe_data_t *d,
                   const pe_opt_t *opt, const gap_opt_t *gopt, const isize_info_t *ii, int kmax)
{
	int j, cnt_chg = 0;
	for (j = 0; j < 2; ++j) kv_copy(bwt_aln1_t, d->aln[j], buf[j][i].aln);
	if ((p[0]->type == BWA_TYPE_UNIQUE || p[0]->type == BWA_TYPE_REPEAT)
		&& (p[1]->type == BWA_TYPE_UNIQUE || p[1]->type == BWA_TYPE_REPEAT))
	{ // only when both ends mapped
		pair64_t x;
		int k;
		long long n_occ[2];
		for (j = 0; j < 2; ++j) {
			n_occ[j] = 0;
			for (k = 0; k < d->aln[j].n; ++k)
				n_occ[j] += d->aln[j].a[k].l - d->aln[j].a[k].k + 1;
		}
		if (n_occ[0] > opt->max_occ || n_occ[1] > opt->max_occ) {
			if (!kmax) return 0; // bwa: `continue`, skipping the hits below; -k: no pairing, the hits below all the same
		} else {
			d->arr.n = 0;
			for (j = 0; j < 2; ++j) {
				int64_t idx = 0; // the row's number in record order
				for (k = 0; k < d->aln[j].n; ++k) {
					bwt_aln1_t *r = d->aln[j].a + k;
					bwtint_t l;
					for (l = r->k; l <= r->l; ++l, ++idx) { // bwa's "calculate on the fly" branch (its hash branch is disabled)
						int strand;
						x.x = pe_row_pos(ps, j, idx, l, p[j]->len + p[j]->ref_shift, &strand);
						x.y = k<<2 | strand<<1 | j;
						kv_push(pair64_t, d->arr, x);
					}
				}
			}
			cnt_chg += pairing(p, d, opt, gopt->s_mm, ii);
		}
	}
	if (kmax) { // -k: instead of the XA hits; after pairing, so a main hit that pairing moved is one of them
		for (j = 0; j < 2; ++j) {
			if (p[j]->type != BWA_TYPE_NO_MATCH) {
				list_hits(d->aln[j].n, d->aln[j].a, p[j], kmax);
				multi_pos(ps, p[j], j);
			}
		}
	} else if (opt->N_multi || opt->n_multi) {
		for (j = 0; j < 2; ++j) {
			if (p[j]->type != BWA_TYPE_NO_MATCH) {
				// set_main = 0: bwa_aln2seq_core draws no random numbers here (all hits fit in n_multi)
				if (!(p[j]->extra_flag&SAM_FPP) && p[1-j]->type != BWA_TYPE_NO_MATCH) {
					bwa_aln2seq_core(d->aln[j].n, d->aln[j].a, p[j], 0, p[j]->c1+p[j]->c2-1 > opt->N_multi? opt->n_multi : opt->N_multi);
				} else bwa_aln2seq_core(d->aln[j].n, d->aln[j].a, p[j], 0, opt->n_multi);
				multi_pos(ps, p[j], j);
			}
		}
	}
	return cnt_chg;
}

/* one pair of bwa_paired_sw's loop: Smith-Waterman rescue of a mate; n_tot/n_mapped count as in bwa */
static void mate_sw(const bntseq_t *bns, const ubyte_t *pacseq, bwa_seq_t *p[2], const pe_opt_t *popt,
                    const isize_info_t *ii, uint64_t n_tot[2], uint64_t n_mapped[2])
{
	if ((p[0]->mapQ >= SW_MIN_MAPQ || p[1]->mapQ >= SW_MIN_MAPQ) && (p[0]->extra_flag&SAM_FPP) == 0) { // unpaired and one read has high mapQ
		int k, n_cigar[2], is_singleton, mapQ = 0, mq_adjust[2];
		int64_t beg[2], end[2];
		bwa_cigar_t *cigar[2];
		uint32_t cnt[2];

		mq_adjust[0] = mq_adjust[1] = 255; // not effective
		is_singleton = (p[0]->type == BWA_TYPE_NO_MATCH || p[1]->type == BWA_TYPE_NO_MATCH)? 1 : 0;

		++n_tot[is_singleton];
		cigar[0] = cigar[1] = 0;
		n_cigar[0] = n_cigar[1] = 0;
		if (popt->type != BWA_PET_STD) return; // other types of pairing is not considered
		for (k = 0; k < 2; ++k) { // p[1-k] is the reference read and p[k] is the read considered to be modified
			ubyte_t *seq;
			if (p[1-k]->type == BWA_TYPE_NO_MATCH) continue; // if p[1-k] is unmapped, skip
			{
				if (p[1-k]->strand == 0) { // then the mate is on the reverse strand and has larger coordinate
					__set_rght_coor(beg[k], end[k], p[1-k], p[k]);
					seq = p[k]->rseq;
				} else { // then the mate is on forward stand and has smaller coordinate
					__set_left_coor(beg[k], end[k], p[1-k], p[k]);
					seq = p[k]->seq;
					seq_reverse(p[k]->len, seq, 0); // because ->seq is reversed; this will reversed back shortly
				}
			}
			// perform SW alignment
			cigar[k] = bwa_sw_core(bns->l_pac, pacseq, p[k]->len, seq, &beg[k], end[k] - beg[k], &n_cigar[k], &cnt[k]);
			if (cigar[k] && p[k]->type != BWA_TYPE_NO_MATCH) { // re-evaluate cigar[k]
				int s_old, clip = 0, s_new;
				if (__cigar_op(cigar[k][0]) == 3) clip += __cigar_len(cigar[k][0]);
				if (__cigar_op(cigar[k][n_cigar[k]-1]) == 3) clip += __cigar_len(cigar[k][n_cigar[k]-1]);
				s_old = (int)((p[k]->n_mm * 9 + p[k]->n_gapo * 13 + p[k]->n_gape * 2) / 3. * 8. + .499);
				s_new = (int)(((cnt[k]>>16) * 9 + (cnt[k]>>8&0xff) * 13 + (cnt[k]&0xff) * 2 + clip * 3) / 3. * 8. + .499);
				s_old += -4.343 * log(ii->ap_prior / bns->l_pac);
				s_new += (int)(-4.343 * log(.5 * erfc(M_SQRT1_2 * 1.5) + .499)); // assume the mapped isize is 1.5\sigma
				if (s_old < s_new) { // reject SW alignment
					mq_adjust[k] = s_new - s_old;
					free(cigar[k]); cigar[k] = 0; n_cigar[k] = 0;
				} else mq_adjust[k] = s_old - s_new;
			}
			// now revserse sequence back such that p[*]->seq looks untouched
			if (popt->type == BWA_PET_STD) {
				if (p[1-k]->strand == 1) seq_reverse(p[k]->len, seq, 0);
			} else {
				if (p[1-k]->strand == 0) seq_reverse(p[k]->len, seq, 0);
			}
		}
		k = -1; // no read to be changed
		if (cigar[0] && cigar[1]) {
			k = p[0]->mapQ < p[1]->mapQ? 0 : 1; // p[k] to be fixed
			mapQ = abs(p[1]->mapQ - p[0]->mapQ);
		} else if (cigar[0]) k = 0, mapQ = p[1]->mapQ;
		else if (cigar[1]) k = 1, mapQ = p[0]->mapQ;
		if (k >= 0 && p[k]->pos != beg[k]) {
			++n_mapped[is_singleton];
			{ // recalculate mapping quality
				int tmp = (int)p[1-k]->mapQ - p[k]->mapQ/2 - 8;
				if (tmp <= 0) tmp = 1;
				if (mapQ > tmp) mapQ = tmp;
				p[k]->mapQ = p[1-k]->mapQ = mapQ;
				p[k]->seQ = p[1-k]->seQ = p[1-k]->seQ < mapQ? p[1-k]->seQ : mapQ;
				if (p[k]->mapQ > mq_adjust[k]) p[k]->mapQ = mq_adjust[k];
				if (p[k]->seQ > mq_adjust[k]) p[k]->seQ = mq_adjust[k];
			}
			// update CIGAR
			free(p[k]->cigar); p[k]->cigar = cigar[k]; cigar[k] = 0;
			p[k]->n_cigar = n_cigar[k];
			// update the rest of information
			__set_fixed(p[1-k], p[k], beg[k], cnt[k]);
		}
		free(cigar[0]); free(cigar[1]);
	}
}

/* ---- reader thread: batches of pairs with their .sai records and chosen hits, in input order ---- */
typedef struct pbatch_s {
	int n;                      /* pairs; 0 marks the end of the input */
	bwa_seq_t *seqs[2];
	aln_buf_t *buf[2];          /* each read's .sai records (bwa keeps them for pairing); multi-part: merged */
	uint64_t *mpf[2];           /* multi-part, pass 3: each mapped read's main hit (pos_f, from the main spool) */
	int *R[2];                  /* multi-part, pass 3: each read's rows in the rest spool (sampe_need) */
	struct pbatch_s *next;
} pbatch_t;

/* galn sampe on a multi-part index: one mp_t per read file (its container, sections, options and merge) and the two
 * spools of SA rows in one temporary directory */
typedef struct {
	mp_t M[2];
	mp_spool_t main, rest;      /* the main hits; the rows of sampe_need */
	int pass;                   /* 1 or 3 */
	int k;                      /* -k */
	const pe_opt_t *popt;
	FILE *dump;                 /* GALN_SAMPE_MERGE_DUMP */
} pe_multi_t;

typedef struct {
	bwa_seqio_t *ks[2];
	FILE *fp_sa[2];
	const gap_opt_t *opt0, *opt;   /* the .sai headers of end 1 and end 2, used as bwa does */
	pe_multi_t *X;              /* NULL: one index */
	pthread_mutex_t m;
	pthread_cond_t c;
	pbatch_t *head, *tail, *done;
	int n_queued;
} preader_t;

static void free_pbatch(pbatch_t *b)
{
	int i, j;
	for (j = 0; j < 2; ++j) {
		if (b->buf[j]) for (i = 0; i < b->n; ++i) kv_destroy(b->buf[j][i].aln);
		free(b->buf[j]); free(b->mpf[j]); free(b->R[j]);
		if (b->seqs[j]) bwa_free_read_seq(b->n, b->seqs[j]);
	}
	free(b);
}

/* multi-part: the rows of read j of a pair that sampe can ask for, a prefix of all its rows in record order
 * (pass 1 spools them, pass 3 reads them back). From the merge and the draw only, so both passes agree:
 *   pairing (both reads mapped, neither above -o): all rows of both reads;
 *   bwa's XA (no -k): all rows, when they fit the larger of -n and -N (bwa_aln2seq_core lists them all or none);
 *   -k: the first k rows (list_hits).
 * All rows also when the pair can be paired: a main hit across a part's own forward/reverse junction (-1, pass 3)
 * then leaves the other read unpaired, and its XA or -k rows are a prefix of them. */
static int sampe_need(const pe_multi_t *X, const int mapped[2], const int64_t occ[2], int j)
{
	const pe_opt_t *o = X->popt;
	int pair = mapped[0] && mapped[1] && occ[0] <= o->max_occ && occ[1] <= o->max_occ;
	int64_t lim = (o->n_multi > o->N_multi? o->n_multi : o->N_multi) + 1;
	if (!mapped[j]) return 0;
	if (pair || (!X->k && (o->n_multi || o->N_multi) && occ[j] <= lim)) return (int)occ[j];
	return X->k? (int)(occ[j] < X->k? occ[j] : X->k) : 0;
}

/* multi-part reader: merge and draw each read of the pairs of batch b (M1-M6 per read: read 1, then read 2), and the
 * rows: pass 1 spools them, pass 3 takes the main hits' pos_f and keeps the merged records and R_j for the main
 * thread */
static void pread_multi(preader_t *R, pbatch_t *b)
{
	pe_multi_t *X = R->X;
	int i, j, n = b->n;
	if (X->pass == 3)
		for (j = 0; j < 2; ++j) {
			b->buf[j] = (aln_buf_t*)calloc(n, sizeof(aln_buf_t));
			b->mpf[j] = (uint64_t*)calloc(n, sizeof(uint64_t));
			b->R[j] = (int*)calloc(n, sizeof(int));
			if (!b->buf[j] || !b->mpf[j] || !b->R[j]) mp_die("out of memory");
		}
	for (i = 0; i != n; ++i) {
		int mapped[2], need[2];
		int64_t occ[2];
		if (X->pass == 1 && strcmp(b->seqs[0][i].name, b->seqs[1][i].name) != 0)
			mp_die("paired reads have different names: \"%s\", \"%s\"", b->seqs[0][i].name, b->seqs[1][i].name);
		for (j = 0; j < 2; ++j) { // as the first loop of bwa_cal_pac_pos_pe, up to bwa_aln2seq, on the merged records
			mp_t *m = X->M + j;
			bwa_seq_t *p = b->seqs[j] + i;
			int k, n_aln;
			p->n_multi = 0;
			p->extra_flag |= SAM_FPD | (j == 0? SAM_FR1 : SAM_FR2);
			n_aln = mp_merge(m, p);
			bwa_aln2seq(n_aln, m->aln, p); // the only use of drand48 (M6)
			if (X->dump) mp_dump(m, X->dump, 2 * m->n_reads + j, p, n_aln);
			for (k = 0, occ[j] = 0; k < n_aln; ++k) occ[j] += m->aln[k].l - m->aln[k].k + 1;
			mapped[j] = p->type == BWA_TYPE_UNIQUE || p->type == BWA_TYPE_REPEAT;
			if (X->pass == 3 && n_aln) { // the merged records (virtual rows), for pairing and the alternative hits
				aln_buf_t *ab = b->buf[j] + i;
				kv_resize(bwt_aln1_t, ab->aln, n_aln);
				memcpy(ab->aln.a, m->aln, n_aln * sizeof(bwt_aln1_t));
				ab->aln.n = n_aln;
			}
		}
		for (j = 0; j < 2; ++j) need[j] = sampe_need(X, mapped, occ, j);
		for (j = 0; j < 2; ++j) { // the main hits
			bwa_seq_t *p = b->seqs[j] + i;
			mp_row_t r;
			if (!mapped[j]) continue;
			if (X->pass == 1) mp_put_row(X->M + j, &X->main, p->sa, 0);
			else {
				mp_get_row(X->M + j, &X->main, p->sa, 0, &r);
				b->mpf[j][i] = r.pos;
			}
		}
		for (j = 0; j < 2; ++j) { // the rows of sampe_need: pass 1 spools them, the main thread reads them in pass 3
			if (X->pass == 1) {
				const mp_t *m = X->M + j;
				int k, z = 0;
				for (k = 0; z < need[j]; ++k) {
					bwtint_t l;
					for (l = m->aln[k].k; l <= m->aln[k].l && z < need[j]; ++l, ++z) mp_put_row(m, &X->rest, l, 0);
				}
			} else b->R[j][i] = need[j];
		}
		++X->M[0].n_reads; ++X->M[1].n_reads;
	}
}

static void pfree_done(preader_t *R)
{
	pbatch_t *b, *next;
	pthread_mutex_lock(&R->m);
	b = R->done; R->done = 0;
	pthread_mutex_unlock(&R->m);
	for (; b; b = next) { next = b->next; free_pbatch(b); }
}

static void *preader_main(void *arg)
{
	preader_t *R = (preader_t*)arg;
	kvec_t(bwt_aln1_t) aln = {0, 0, 0};
	for (;;) {
		int i, j, n0 = 0, n1 = 0;
		pbatch_t *b = (pbatch_t*)calloc(1, sizeof(pbatch_t));
		pfree_done(R);
		b->seqs[0] = bwa_read_seq(R->ks[0], SAMPE_BATCH, &n0, R->opt0->mode, R->opt0->trim_qual);
		if (!b->seqs[0] && R->X) { // multi-part: read 2 has no more reads either
			bwa_seq_t *s = bwa_read_seq(R->ks[1], 1, &n1, R->opt->mode, R->opt->trim_qual);
			if (s) mp_die("the two read files have different numbers of reads");
		}
		if (b->seqs[0]) {
			b->seqs[1] = bwa_read_seq(R->ks[1], SAMPE_BATCH, &n1, R->opt->mode, R->opt->trim_qual);
			if (n1 != n0) {
				if (R->X) mp_die("the two read files have different numbers of reads"); // the temporary files go too
				fprintf(stderr, "[galn sampe] the two read files have different numbers of reads\n");
				exit(1);
			}
			b->n = n0;
			if (R->X) pread_multi(R, b);
			else {
				b->buf[0] = (aln_buf_t*)calloc(n0, sizeof(aln_buf_t));
				b->buf[1] = (aln_buf_t*)calloc(n0, sizeof(aln_buf_t));
				for (i = 0; i != n0; ++i) { // as the first loop of bwa_cal_pac_pos_pe, up to bwa_aln2seq
					for (j = 0; j < 2; ++j) {
						int n_aln;
						bwa_seq_t *p = b->seqs[j] + i;
						p->n_multi = 0;
						p->extra_flag |= SAM_FPD | (j == 0? SAM_FR1 : SAM_FR2);
						err_fread_noeof(&n_aln, 4, 1, R->fp_sa[j]);
						if (n_aln > kv_max(aln)) kv_resize(bwt_aln1_t, aln, n_aln);
						aln.n = n_aln;
						err_fread_noeof(aln.a, sizeof(bwt_aln1_t), n_aln, R->fp_sa[j]);
						kv_copy(bwt_aln1_t, b->buf[j][i].aln, aln); // backup
						bwa_aln2seq(n_aln, aln.a, p);
					}
				}
			}
		}
		pthread_mutex_lock(&R->m);
		while (R->n_queued >= SAMPE_QUEUE) {
			if (R->done) {
				pthread_mutex_unlock(&R->m);
				pfree_done(R);
				pthread_mutex_lock(&R->m);
				continue;
			}
			pthread_cond_wait(&R->c, &R->m);
		}
		if (R->tail) R->tail->next = b; else R->head = b;
		R->tail = b;
		++R->n_queued;
		pthread_cond_broadcast(&R->c);
		pthread_mutex_unlock(&R->m);
		if (b->n == 0) break;
	}
	kv_destroy(aln);
	return 0;
}

static pbatch_t *pnext_batch(preader_t *R)
{
	pbatch_t *b;
	pthread_mutex_lock(&R->m);
	while (!R->head) pthread_cond_wait(&R->c, &R->m);
	b = R->head;
	R->head = b->next;
	if (!R->head) R->tail = 0;
	--R->n_queued;
	pthread_cond_broadcast(&R->c);
	pthread_mutex_unlock(&R->m);
	b->next = 0;
	return b;
}

static void pbatch_done(preader_t *R, pbatch_t *b)
{
	pthread_mutex_lock(&R->m);
	b->next = R->done; R->done = b;
	pthread_cond_broadcast(&R->c);
	pthread_mutex_unlock(&R->m);
}

/* ---- the work on one batch: single-end positions, insert size, then per pair ---- */
typedef struct {
	const bntseq_t *bns;
	ubyte_t *pac;
	pe_pos_t ps;                /* where positions come from */
	const pe_opt_t *popt;
	const gap_opt_t *opt;       /* end 2's .sai header: used for both ends, as bwa does */
	bwtint_t l_pac;             /* for infer_isize: bwt->seq_len/2, as bwa */
	int k, no_unal;             /* -k (0: XA tags, as bwa), --no-unal */
	bam_out_t *B;               /* NULL: SAM */
	kstring_t *out, *rec;       /* per pair r: out[2r] end 1, out[2r+1] end 2 (SAM text: the main record, then the
	                               secondary ones); rec: their BAM records */
	isize_info_t last_ii;       /* the previous batch's estimate (bwa's fallback) */
	long long n_pairs, cnt_chg, n_sec, n_drop;
	uint64_t n_tot[2], n_mapped[2];
	pe_multi_t *X;              /* NULL: one index */
	mp_row_t *arena;            /* multi-part: the rows of pairs [r0, r1) of the batch (sampe_rows) */
	int64_t m_arena, max_rows;  /* its size; GALN_SAMPE_ROWS */
	int64_t *off;               /* off[r - r0]: the first row of pair r in the arena */
	int r0;
} sampe_t;

/* the position source of pair r of batch b: one index, C->ps; multi-part, with the pair's main hits and (with_rows)
 * its rows in the arena */
static inline void pair_pos(const sampe_t *C, const pbatch_t *b, int r, int with_rows, pe_pos_t *ps)
{
	*ps = C->ps;
	if (!C->X) return;
	ps->mpf[0] = b->mpf[0][r]; ps->mpf[1] = b->mpf[1][r];
	if (with_rows) {
		ps->rows[0] = C->arena + C->off[r - C->r0];
		ps->rows[1] = ps->rows[0] + b->R[0][r];
		ps->n[0] = b->R[0][r]; ps->n[1] = b->R[1][r];
	}
}

/* multi-part, pass 3: the rows of pairs r0, r0+1, ... (read 1, then read 2: the first R_j rows of each read's merged
 * records, in record order, as pass 1 spooled them) from the rest spool into the arena, until it holds at least
 * max_rows rows (always one whole pair; so fewer than max_rows plus the last pair's rows). The arena grows by
 * doubling up to max_rows, beyond that only to the rows filled, so it is never larger than the rows it held at most.
 * Returns r1: the pairs [r0, r1) whose rows are in the arena. */
static int sampe_rows(sampe_t *C, const pbatch_t *b, int r0)
{
	pe_multi_t *X = C->X;
	int64_t na = 0;
	int r, j;
	C->r0 = r0;
	for (r = r0; r < b->n && (r == r0 || na < C->max_rows); ++r) {
		int64_t need = (int64_t)b->R[0][r] + b->R[1][r];
		C->off[r - r0] = na;
		if (na + need > C->m_arena) {
			int64_t m = 2 * C->m_arena < C->max_rows? 2 * C->m_arena : C->max_rows;   /* doubling, capped at max_rows */
			C->m_arena = na + need > m? na + need : m;
			if (!(C->arena = (mp_row_t*)realloc(C->arena, C->m_arena * sizeof(mp_row_t)))) mp_die("out of memory: %lld rows", (long long)C->m_arena);
		}
		for (j = 0; j < 2; ++j) {
			const bwt_aln1_t *a = b->buf[j][r].aln.a;
			int k, z = 0, nr = b->R[j][r];
			for (k = 0; z < nr; ++k) {
				bwtint_t l;
				for (l = a[k].k; l <= a[k].l && z < nr; ++l, ++z) mp_get_row(X->M + j, &X->rest, l, 0, C->arena + na++);
			}
		}
	}
	return r;
}

/* the BAM records of SAM text, one per line (an empty string gives none); returns the lines that failed */
static int encode_lines(bam_out_t *B, const kstring_t *s, kstring_t *rec)
{
	const char *p = s->s, *e = s->s + s->l;
	int bad = 0;
	rec->l = 0;
	while (p < e) {
		const char *nl = (const char*)memchr(p, '\n', e - p);
		int l = nl? (int)(nl - p + 1) : (int)(e - p);
		if (bam_out_encode(B, p, l, rec) < 0) ++bad;
		p += l;
	}
	return bad;
}

/* -k: drop the alternative hits at p's main position (mate rescue can move a mapped end onto one of them) */
static void drop_multi_at_main(bwa_seq_t *p)
{
	int k, n_multi;
	for (k = n_multi = 0; k < p->n_multi; ++k)
		if (p->multi[k].pos != p->pos) p->multi[n_multi++] = p->multi[k];
	p->n_multi = n_multi;
}

/* one pair, in bwa's order: pairing and alternative hits (pe_pair), mate rescue (mate_sw), CIGAR/MD (refine_read),
 * the SAM lines of both ends (and their BAM records). -k: each end's secondary records follow its main record
 * (sam_secondary, before sam_line, which reverses qual and moves an unmapped read onto its mate); --no-unal: the pair
 * is left out when neither read has an aligned record. d, md, sec[2]: per thread. Returns the alignments moved by
 * pairing; adds to *n_sec, *n_drop, *bad (lines that could not be encoded as BAM). */
static int sampe_pair(const sampe_t *C, const pe_pos_t *ps, pbatch_t *b, int r, const isize_info_t *ii, pe_data_t *d,
                      kstring_t *md, kstring_t sec[2], uint64_t tot[2], uint64_t mapped[2], long long *n_sec,
                      long long *n_drop, int *bad)
{
	const bntseq_t *bns = C->bns;
	bwa_seq_t *p[2];
	int j, z, cnt_chg, len[2], ns[2] = {0, 0};
	kstring_t *out = C->out + 2*r;
	p[0] = b->seqs[0] + r; p[1] = b->seqs[1] + r;
	cnt_chg = pe_pair(ps, p, b->buf, r, d, C->popt, C->opt, ii, C->k);
	if (C->popt->is_sw && ii->avg >= 0.0) mate_sw(bns, C->pac, p, C->popt, ii, tot, mapped);
	if (C->k) { drop_multi_at_main(p[0]); drop_multi_at_main(p[1]); }
	len[0] = p[0]->len; len[1] = p[1]->len; // the aligned length: refine_read sets len = full_len (trimmed reads)
	refine_read(bns, C->pac, p[0], md);
	refine_read(bns, C->pac, p[1], md);
	if (p[0]->bc[0] || p[1]->bc[0]) {
		strcat(p[0]->bc, p[1]->bc);
		strcpy(p[1]->bc, p[0]->bc);
	}
	if (C->k) { // secondary records, after refine_read of both ends (the mate's position and length are final)
		for (j = 0; j < 2; ++j) {
			sec[j].l = 0;
			if (p[j]->type != BWA_TYPE_NO_MATCH)
				ns[j] = sam_secondary(&sec[j], bns, C->pac, p[j], p[1-j], len[j], C->k - 1, C->opt->mode, md);
			for (z = 0; z < p[j]->n_multi; ++z) free(p[j]->multi[z].cigar);
			p[j]->n_multi = 0; // no XA tag
		}
	}
	out[0].l = out[1].l = 0;
	sam_line(&out[0], bns, p[0], p[1], C->opt->mode, C->opt->max_top2);
	sam_line(&out[1], bns, p[1], p[0], C->opt->mode, C->opt->max_top2);
	if (C->no_unal && ns[0] + ns[1] == 0 && (atoi(strchr(out[0].s, '\t') + 1) & SAM_FSU)
		&& (atoi(strchr(out[1].s, '\t') + 1) & SAM_FSU))
	{ // neither read aligned (a hit that bridges two reference sequences counts as unaligned, as in samse)
		out[0].l = out[1].l = 0;
		++*n_drop;
	} else {
		for (j = 0; j < 2; ++j) if (ns[j]) kputsn(sec[j].s, sec[j].l, &out[j]);
		*n_sec += ns[0] + ns[1];
	}
	if (C->rec) {
		*bad += encode_lines(C->B, &out[0], &C->rec[2*r]);
		*bad += encode_lines(C->B, &out[1], &C->rec[2*r+1]);
	}
	return cnt_chg;
}

/* pairs [r0, r1) of batch b on all cores. Returns 0, or -1 after a message. */
static int sampe_pairs(sampe_t *C, pbatch_t *b, int r0, int r1, const isize_info_t *ii)
{
	int bad = 0, bad_name = -1, cnt_chg = 0;
	uint64_t nt0 = 0, nt1 = 0, nm0 = 0, nm1 = 0;
	long long n_sec = 0, n_drop = 0;
	#pragma omp parallel reduction(+:cnt_chg, nt0, nt1, nm0, nm1, bad, n_sec, n_drop)
	{
		pe_data_t *d = (pe_data_t*)calloc(1, sizeof(pe_data_t));
		kstring_t md = {0, 0, 0}, sec[2] = {{0, 0, 0}, {0, 0, 0}};
		uint64_t tot[2] = {0, 0}, mapped[2] = {0, 0};
		int r;
		#pragma omp for schedule(dynamic, 64)
		for (r = r0; r < r1; ++r) {
			pe_pos_t ps;
			pair_pos(C, b, r, 1, &ps);
			cnt_chg += sampe_pair(C, &ps, b, r, ii, d, &md, sec, tot, mapped, &n_sec, &n_drop, &bad);
			if (strcmp(b->seqs[0][r].name, b->seqs[1][r].name) != 0) {
				#pragma omp critical
				if (bad_name < 0 || r < bad_name) bad_name = r;
			}
		}
		nt0 += tot[0]; nt1 += tot[1]; nm0 += mapped[0]; nm1 += mapped[1];
		kv_destroy(d->arr);
		kv_destroy(d->pos[0]); kv_destroy(d->pos[1]);
		kv_destroy(d->aln[0]); kv_destroy(d->aln[1]);
		free(d); free(md.s); free(sec[0].s); free(sec[1].s);
	}
	if (bad_name >= 0)
		err_fatal(__func__, "paired reads have different names: \"%s\", \"%s\"\n",
		          b->seqs[0][bad_name].name, b->seqs[1][bad_name].name);
	if (bad) {
		fprintf(stderr, "[galn sampe] internal error: could not encode %d SAM lines as BAM\n", bad);
		return -1;
	}
	C->cnt_chg += cnt_chg; C->n_sec += n_sec; C->n_drop += n_drop;
	C->n_tot[0] += nt0; C->n_tot[1] += nt1; C->n_mapped[0] += nm0; C->n_mapped[1] += nm1;
	return 0;
}

/* one batch, as bwa_cal_pac_pos_pe + bwa_paired_sw + the output of bwa_sai2sam_pe_core: single-end positions and
 * mapping qualities, the insert size from the whole batch (with bwa's fallback to the previous batch), the pairs
 * (multi-part: in chunks of pairs whose rows fit the arena), then the records in input order. Returns 0, or -1 after
 * a message. */
static int sampe_batch(sampe_t *C, pbatch_t *b)
{
	int i, n = b->n, r0, r1;
	isize_info_t ii;
	// single-end positions (rest of bwa_cal_pac_pos_pe's first loop)
	#pragma omp parallel for schedule(dynamic, 256)
	for (i = 0; i < n; ++i) {
		pe_pos_t ps;
		pair_pos(C, b, i, 0, &ps);
		se_pos(&ps, C->opt, b->seqs[0] + i, 0);
		se_pos(&ps, C->opt, b->seqs[1] + i, 1);
	}
	// insert size from the batch
	infer_isize(n, b->seqs, &ii, C->popt->ap_prior, C->l_pac);
	if (ii.avg < 0.0 && C->last_ii.avg > 0.0) ii = C->last_ii;
	if (C->popt->force_isize) {
		ii.low = ii.high = 0; ii.avg = ii.std = -1.0;
	}
	// per pair: pairing, alternative hits, mate rescue, CIGAR/MD, SAM lines (and BAM records)
	if (!C->X) {
		if (sampe_pairs(C, b, 0, n, &ii) < 0) return -1;
	} else {
		for (r0 = 0; r0 < n; r0 = r1) {
			r1 = sampe_rows(C, b, r0);
			if (sampe_pairs(C, b, r0, r1, &ii) < 0) return -1;
		}
	}
	if (C->rec) bam_out_write(C->B, 2 * n, C->rec);
	else for (i = 0; i < 2 * n; ++i) err_fwrite(C->out[i].s, 1, C->out[i].l, stdout);
	C->last_ii = ii;
	C->n_pairs += n;
	return 0;
}

static int sampe_usage(const pe_opt_t *popt)
{
	fprintf(stderr, "\nUsage:   galn sampe [options] <prefix> <in1.sai> <in2.sai> <in1.fq> <in2.fq> > out.bam\n\n");
	fprintf(stderr, "Options: -a INT   maximum insert size [%d]\n", popt->max_isize);
	fprintf(stderr, "         -o INT   maximum occurrences for one end [%d]\n", popt->max_occ);
	fprintf(stderr, "         -n INT   maximum hits to output for paired reads [%d]\n", popt->n_multi);
	fprintf(stderr, "         -N INT   maximum hits to output for discordant pairs [%d]\n", popt->N_multi);
	fprintf(stderr, "         -k INT   up to INT records per read, best first: the main alignment and INT-1 more as\n"
	        "                  secondary alignments (flag 256, MAPQ 0, NM and MD tags), instead of the XA tag;\n"
	        "                  they carry the pair flags and point to the mate's main alignment (never flag 2)\n");
	fprintf(stderr, "         --no-unal  leave out pairs in which neither read aligned\n");
	fprintf(stderr, "         -c FLOAT prior of chimeric rate (lower bound) [%.1le]\n", popt->ap_prior);
	fprintf(stderr, "         -f FILE  file to write output to instead of stdout\n");
	fprintf(stderr, "         -r STR   read group header line such as '@RG\\tID:foo\\tSM:bar' [null]\n");
	fprintf(stderr, "         -s       disable Smith-Waterman for the unmapped mate\n");
	fprintf(stderr, "         -A       disable insert size estimate (force -s)\n");
	fprintf(stderr, "         -P       accepted for compatibility (the index is always loaded once)\n");
	fprintf(stderr, "         -l INT   BAM compression level, 0-9 [6]\n");
	fprintf(stderr, "         --sam    write SAM instead of BAM\n");
	fprintf(stderr, "         -v       print timing details to stderr\n");
	fprintf(stderr, "         --tmp-dir DIR  multi-part index only: directory for the temporary files [the directory of -f,\n"
	        "                  else $TMPDIR, the current directory or /tmp]; 24 bytes per SA row needed, all rows\n"
	        "                  of both reads of a pair within -o (repetitive genomes: often over 10 KB per pair)\n\n");
	fprintf(stderr, "Writes unsorted BAM with the same alignments as `bwa sampe` (BWA 0.7.19); with --sam (and without\n"
	        "-k and --no-unal) the output is identical to bwa sampe's apart from the @PG header line.\n"
	        "Uses all CPU cores of the job (or OMP_NUM_THREADS).\n"
	        "With a multi-part index (<prefix>.plan) and the .sai containers of both read files, the hits of all parts\n"
	        "are merged per read and the pairs are written as one BAM in coordinates of the whole database; <in1.fq>\n"
	        "and <in2.fq> must then be files (they are read twice).\n\n");
	return 1;
}

/* ---- galn sampe on a multi-part index (the three passes at the top) ---- */

typedef struct {
	const char *prefix, *fn_sai[2], *fn_reads[2];   /* the five positional arguments */
	const char *fn_out, *tmp_dir, *rg_line;         /* -f, --tmp-dir, -r (NULL if not given) */
	const pe_opt_t *popt;
	int k, no_unal, sam_out, level, verbose;
	int argc;
	char **argv;                                    /* the arguments after `galn sampe`, for @PG */
} sampe_args_t;

/* one pass over the pairs: pass 1 merges, draws and spools (C NULL); pass 3 also writes the output (C) */
static void sampe_multi_pass(pe_multi_t *X, int pass, const sampe_args_t *a, sampe_t *C)
{
	preader_t R;
	inflate_t I[2];
	pthread_t tid;
	int j;
	memset(&R, 0, sizeof(R));
	X->pass = pass;
	for (j = 0; j < 2; ++j) {
		X->M[j].n_reads = 0;
		mp_open_sections(X->M + j);
	}
	R.ks[0] = open_reads_threaded(X->M[0].opt.mode, a->fn_reads[0], &I[0]);
	R.ks[1] = open_reads_threaded(X->M[1].opt.mode, a->fn_reads[1], &I[1]);
	R.opt0 = &X->M[0].opt; R.opt = &X->M[1].opt;
	R.X = X;
	pthread_mutex_init(&R.m, 0);
	pthread_cond_init(&R.c, 0);
	pthread_create(&tid, 0, preader_main, &R);
	for (;;) {
		pbatch_t *b = pnext_batch(&R);
		if (b->n == 0) { free(b); break; }
		if (C && sampe_batch(C, b) < 0) { mp_cleanup(); exit(1); }
		pbatch_done(&R, b);
	}
	pthread_join(tid, 0);
	pfree_done(&R);
	for (j = 0; j < 2; ++j) { bwa_seq_close(R.ks[j]); inflate_join(&I[j]); }
	for (j = 0; j < 2; ++j) {
		mp_t *m = X->M + j;
		mp_close_sections(m);
		if (m->n_reads != m->ctr.n_reads)
			mp_die("%s holds %llu reads, the FASTQ %s %llu: the .sai was made from other reads", m->fn_sai,
			       (unsigned long long)m->ctr.n_reads, a->fn_reads[j], (unsigned long long)m->n_reads);
	}
}

/* galn sampe on the multi-part index whose plan galn_index_kind() read. Returns the exit code; plan is not freed. */
static int galn_sampe_multi(const sampe_args_t *a, const galn_plan_t *plan)
{
	pe_multi_t X;
	sampe_t C;
	char err[GALN_ERRLEN], *dir;
	double t0 = omp_get_wtime(), t1, t2, t3;
	kstring_t pg = {0, 0, 0}, hdr = {0, 0, 0};
	bntseq_t *bns;
	ubyte_t *pac;
	mp_spool_t *sps[2];
	uint64_t n_main, n_rest;
	const char *fn_dump = getenv("GALN_SAMPE_MERGE_DUMP"), *e = getenv("GALN_SAMPE_ROWS");
	int i, j;

	mp_set_tool("sampe");
	memset(&X, 0, sizeof(X));
	X.k = a->k;
	X.popt = a->popt;

	// checks first: each container belongs to this plan and its sections have the same options (the two containers
	// may differ, as bwa allows), both hold the same number of reads, the reads are files
	if (!a->fn_out && !a->sam_out && isatty(fileno(stdout))) {
		fprintf(stderr, "[galn sampe] BAM output: use -f out.bam or redirect stdout (or --sam for SAM)\n");
		return 1;
	}
	for (j = 0; j < 2; ++j) {
		if (galn_ctr_read(a->fn_sai[j], plan, &X.M[j].ctr, err) < 0 || galn_ctr_same_opts(&X.M[j].ctr, err) < 0) {
			fprintf(stderr, "[galn sampe] %s\n", err);
			return 1;
		}
	}
	if (X.M[0].ctr.n_reads != X.M[1].ctr.n_reads) {
		fprintf(stderr, "[galn sampe] %s holds %llu reads, %s %llu: the two .sai must be of the two read files of the same pairs\n",
		        a->fn_sai[0], (unsigned long long)X.M[0].ctr.n_reads, a->fn_sai[1], (unsigned long long)X.M[1].ctr.n_reads);
		return 1;
	}
	for (j = 0; j < 2; ++j) {
		struct stat st;
		if (stat(a->fn_reads[j], &st) != 0) {
			fprintf(stderr, "[galn sampe] cannot open %s: %s\n", a->fn_reads[j], strerror(errno));
			return 1;
		}
		if (!S_ISREG(st.st_mode)) {
			fprintf(stderr, "[galn sampe] %s: with a multi-part index the reads are read twice, so they must be files (not pipes)\n", a->fn_reads[j]);
			return 1;
		}
	}
	for (j = 0; j < 2; ++j) { // read 1: its own options; read 2: its own, and the options bwa sampe takes from end 2's header
		memcpy(&X.M[j].opt, &X.M[j].ctr.opt[0], sizeof(gap_opt_t));
		if (mp_init(X.M + j, plan, a->prefix, a->fn_sai[j]) < 0) {
			fprintf(stderr, "[galn sampe] out of memory\n");
			return 1;
		}
	}

	// @PG as one index, plus the split; the header lists every record of every part, in input order
	ksprintf(&pg, "@PG\tID:galn\tPN:galn\tVN:%s\tCL:galn sampe", GALN_VERSION);
	for (i = 0; i < a->argc; ++i) ksprintf(&pg, " %s", a->argv[i]);
	ksprintf(&pg, "\tDS:multi-part index of %d parts, part size %lld", X.M[0].P, (long long)plan->part_size);
	bwa_pg = pg.s;
	bwase_initialize();
	bns = mp_global_bns(X.M);
	sam_header(&hdr, bns, a->rg_line);
	if (!a->sam_out && hdr.l > INT32_MAX) {
		fprintf(stderr, "[galn sampe] the SAM header of this index has %zu bytes, more than BAM allows (2^31-1): use --sam\n", hdr.l);
		return 1;
	}

	// temporary files: two spools (main hits, other rows) in one directory, placed as galn samse's
	if (!(dir = mp_tmpdir(a->fn_out, a->tmp_dir))) return 1;
	mp_register(dir, &X.main, &X.rest);
	mp_spool_create(&X.main, X.M[0].P, dir, "main");
	mp_spool_create(&X.rest, X.M[0].P, dir, "rest");
	mp_remove_dir();
	if (fn_dump && !(X.dump = fopen(fn_dump, "w"))) mp_die("cannot write %s: %s", fn_dump, strerror(errno));
	if (a->fn_out) xreopen(a->fn_out, "w", stdout);
	fprintf(stderr, "[galn sampe] multi-part index %s: %d parts, %lld sequences, %lld bases; temporary files in %s (deleted at once, "
	        "used while open)\n", a->prefix, X.M[0].P, (long long)plan->n_seqs, (long long)plan->l_pac, dir);

	// pass 1: merge and draw, spool the SA rows
	srand48(bns->seed); // once for the whole run, as bwa_sai2sam_pe_core
	mp_spool_write(&X.main);
	mp_spool_write(&X.rest);
	sampe_multi_pass(&X, 1, a, 0);
	n_main = mp_spool_end_write(&X.main);
	n_rest = mp_spool_end_write(&X.rest);
	if (X.dump) { if (fclose(X.dump) != 0) mp_die("cannot write %s", fn_dump); X.dump = 0; }
	t1 = omp_get_wtime();
	fprintf(stderr, "[galn sampe] pass 1: %llu pairs merged in %.1f s; %llu SA rows of main hits, %llu other SA rows (%.1f MB spooled)\n",
	        (unsigned long long)X.M[0].n_reads, t1 - t0, (unsigned long long)n_main, (unsigned long long)n_rest,
	        (n_main + n_rest) * sizeof(mp_row_t) / 1e6);

	// pass 2: pos_f of the rows, one part index at a time
	sps[0] = &X.main; sps[1] = &X.rest;
	mp_pass2(X.M, sps, 2, 1, a->verbose);
	t2 = omp_get_wtime();
	fprintf(stderr, "[galn sampe] pass 2: positions of %llu SA rows in %.1f s\n", (unsigned long long)(n_main + n_rest), t2 - t1);

	// pass 3: the pairs again with the same draws; bwa sampe's steps on whole-database positions and the global .pac
	pac = mp_global_pac(X.M);
	memset(&C, 0, sizeof(C));
	C.bns = bns; C.pac = pac;
	C.ps.bns = bns; C.ps.bwt = 0; C.ps.g = X.M;
	C.popt = a->popt; C.opt = &X.M[1].opt; C.l_pac = plan->l_pac;
	C.k = a->k; C.no_unal = a->no_unal;
	C.X = &X;
	C.max_rows = e && atoll(e) > 0? atoll(e) : 1LL << 24;
	C.off = (int64_t*)malloc(SAMPE_BATCH * sizeof(int64_t));
	C.out = (kstring_t*)calloc(2 * SAMPE_BATCH, sizeof(kstring_t));
	C.rec = a->sam_out? 0 : (kstring_t*)calloc(2 * SAMPE_BATCH, sizeof(kstring_t));
	if (!C.off || !C.out || (!a->sam_out && !C.rec)) mp_die("out of memory");
	C.last_ii.avg = -1.0;
	if (a->sam_out) err_fwrite(hdr.s, 1, hdr.l, stdout);
	else C.B = bam_out_open(stdout, a->level, hdr.s, bns);
	if (a->popt->force_isize) fprintf(stderr, "[galn sampe] discard insert size estimate as user's request.\n");
	mp_spool_read(&X.main);
	mp_spool_read(&X.rest);
	t3 = omp_get_wtime();
	srand48(bns->seed);
	sampe_multi_pass(&X, 3, a, &C);
	mp_spool_close(&X.main);
	mp_spool_close(&X.rest);
	if (C.B) bam_out_close(C.B);
	err_fflush(stdout);
	mp_cleanup();
	fprintf(stderr, "[galn sampe] %lld pairs in %.1f s", C.n_pairs, omp_get_wtime() - t0);
	if (a->k) fprintf(stderr, "; %lld secondary records", C.n_sec);
	if (a->no_unal) fprintf(stderr, "; %lld pairs left out", C.n_drop);
	fputc('\n', stderr);
	if (a->verbose) {
		fprintf(stderr, "[galn sampe] pass 1 %.2f s, pass 2 %.2f s, global .pac %.2f s, pass 3 %.2f s; %d threads; %lld alignments moved by "
		        "pairing; %llu of %llu Q%d singletons mated, %llu of %llu Q%d discordant pairs fixed\n",
		        t1 - t0, t2 - t1, t3 - t2, omp_get_wtime() - t3, omp_get_max_threads(), C.cnt_chg,
		        (unsigned long long)C.n_mapped[1], (unsigned long long)C.n_tot[1], SW_MIN_MAPQ,
		        (unsigned long long)C.n_mapped[0], (unsigned long long)C.n_tot[0], SW_MIN_MAPQ);
	}

	for (i = 0; i < 2 * SAMPE_BATCH; ++i) { free(C.out[i].s); if (C.rec) free(C.rec[i].s); }
	free(C.out); free(C.rec); free(C.off); free(C.arena);
	free(pac);
	bns_destroy(bns);
	free(hdr.s); free(pg.s);
	bwa_pg = 0;
	mp_spool_free(&X.main); mp_spool_free(&X.rest);
	mp_free(X.M); mp_free(X.M + 1);
	free(dir);
	return 0;
}

/* argv: the arguments after `galn sampe` */
int galn_sampe(int argc, char *argv[])
{
	int i, j, n_pos = 0, sam_out = 0, level = 6, verbose = 0, k = 0, no_unal = 0;
	char *pos[5], *rg_line = 0, *prefix;
	const char *fn_out = 0, *tmp_dir = 0;
	double t0 = omp_get_wtime(), t_idx;
	pe_opt_t *popt = bwa_init_pe_opt();
	kstring_t pg = {0, 0, 0};
	for (i = 0; i < argc; ++i) {
		const char *a = argv[i];
		if (!strcmp(a, "--sam")) { sam_out = 1; continue; }
		if (!strcmp(a, "--no-unal")) { no_unal = 1; continue; }
		if (!strcmp(a, "--tmp-dir")) { if (i + 1 >= argc) return sampe_usage(popt); tmp_dir = argv[++i]; continue; }
		if (a[0] == '-' && a[1] && !a[2]) {
			if (a[1] == 's') { popt->is_sw = 0; continue; }
			if (a[1] == 'P') { popt->is_preload = 1; continue; }
			if (a[1] == 'A') { popt->force_isize = 1; continue; }
			if (a[1] == 'v') { verbose = 1; continue; }
			if (i + 1 >= argc) return sampe_usage(popt);
			if (a[1] == 'a') popt->max_isize = atoi(argv[++i]);
			else if (a[1] == 'o') popt->max_occ = atoi(argv[++i]);
			else if (a[1] == 'n') popt->n_multi = atoi(argv[++i]);
			else if (a[1] == 'N') popt->N_multi = atoi(argv[++i]);
			else if (a[1] == 'k') { if ((k = atoi(argv[++i])) < 1) return sampe_usage(popt); }
			else if (a[1] == 'c') popt->ap_prior = atof(argv[++i]);
			else if (a[1] == 'f') fn_out = argv[++i];
			else if (a[1] == 'l') level = atoi(argv[++i]);
			else if (a[1] == 'r') { if ((rg_line = bwa_set_rg(argv[++i])) == 0) return 1; }
			else return sampe_usage(popt);
		} else if (n_pos < 5) pos[n_pos++] = argv[i];
		else return sampe_usage(popt);
	}
	if (n_pos != 5) return sampe_usage(popt);
	{ // a multi-part index (<prefix>.plan, 0.2.8), before any other work; without a plan: the one-index path below
		char err[GALN_ERRLEN];
		galn_plan_t plan;
		int kind = galn_index_kind(pos[0], &plan, err), ret;
		if (kind < 0) {
			fprintf(stderr, "[galn sampe] %s\n", err);
			return 1;
		}
		if (kind == 1) {
			sampe_args_t sa = { .prefix = pos[0], .fn_sai = {pos[1], pos[2]}, .fn_reads = {pos[3], pos[4]}, .fn_out = fn_out,
			                    .tmp_dir = tmp_dir, .rg_line = rg_line, .popt = popt, .k = k, .no_unal = no_unal,
			                    .sam_out = sam_out, .level = level, .verbose = verbose, .argc = argc, .argv = argv };
			ret = galn_sampe_multi(&sa, &plan);
			galn_plan_free(&plan);
			free(rg_line); free(popt);
			return ret;
		}
	}
	if ((prefix = bwa_idx_infer_prefix(pos[0])) == 0) {
		fprintf(stderr, "[galn sampe] fail to locate the index %s\n", pos[0]);
		return 1;
	}
	if (fn_out) xreopen(fn_out, "w", stdout);
	else if (!sam_out && isatty(fileno(stdout))) {
		fprintf(stderr, "[galn sampe] BAM output: use -f out.bam or redirect stdout (or --sam for SAM)\n");
		return 1;
	}
	ksprintf(&pg, "@PG\tID:galn\tPN:galn\tVN:%s\tCL:galn sampe", GALN_VERSION);
	for (i = 0; i < argc; ++i) ksprintf(&pg, " %s", argv[i]);
	bwa_pg = pg.s;

	// as bwa_sai2sam_pe_core: annotations, random seed, .sai headers (end 2's header is the one used later)
	bwase_initialize();
	bntseq_t *bns = bns_restore(prefix);
	srand48(bns->seed);
	FILE *fp_sa[2];
	char magic[2][4];
	gap_opt_t opt, opt0;
	fp_sa[0] = xopen(pos[1], "r");
	fp_sa[1] = xopen(pos[2], "r");
	err_fread_noeof(magic[0], 1, 4, fp_sa[0]);
	err_fread_noeof(magic[1], 1, 4, fp_sa[1]);
	if (strncmp(magic[0], SAI_MAGIC, 4) != 0 || strncmp(magic[1], SAI_MAGIC, 4) != 0) {
		fprintf(stderr, "[galn sampe] %s or %s is not a .sai file of this BWA version\n", pos[1], pos[2]);
		return 1;
	}
	err_fread_noeof(&opt, sizeof(gap_opt_t), 1, fp_sa[0]);
	opt0 = opt;
	err_fread_noeof(&opt, sizeof(gap_opt_t), 1, fp_sa[1]); // overwritten, as in bwa
	kstring_t hdr = {0, 0, 0};
	sam_header(&hdr, bns, rg_line);

	// the reader starts on the first batches while the index loads
	preader_t R;
	inflate_t I[2];
	memset(&R, 0, sizeof(R));
	R.ks[0] = open_reads_threaded(opt0.mode, pos[3], &I[0]);
	R.ks[1] = open_reads_threaded(opt.mode, pos[4], &I[1]);
	R.fp_sa[0] = fp_sa[0]; R.fp_sa[1] = fp_sa[1];
	R.opt0 = &opt0; R.opt = &opt;
	pthread_mutex_init(&R.m, 0);
	pthread_cond_init(&R.c, 0);
	pthread_t tid;
	pthread_create(&tid, 0, preader_main, &R);

	bwt_t *bwt = load_bwt_sa(prefix);
	ubyte_t *pac = load_pac(bns);
	t_idx = omp_get_wtime() - t0;

	sampe_t C;
	memset(&C, 0, sizeof(C));
	C.bns = bns; C.pac = pac; C.ps.bns = bns; C.ps.bwt = bwt;
	C.popt = popt; C.opt = &opt; C.l_pac = bwt->seq_len/2;
	C.k = k; C.no_unal = no_unal;
	if (sam_out) err_fwrite(hdr.s, 1, hdr.l, stdout);
	else C.B = bam_out_open(stdout, level, hdr.s, bns);
	C.out = (kstring_t*)calloc(2 * SAMPE_BATCH, sizeof(kstring_t));
	C.rec = sam_out? 0 : (kstring_t*)calloc(2 * SAMPE_BATCH, sizeof(kstring_t));
	C.last_ii.avg = -1.0;
	if (popt->force_isize) fprintf(stderr, "[galn sampe] discard insert size estimate as user's request.\n");
	for (;;) {
		pbatch_t *b = pnext_batch(&R);
		if (b->n == 0) { free(b); break; }
		if (sampe_batch(&C, b) < 0) return 1;
		pbatch_done(&R, b);
	}
	pthread_join(tid, 0);
	pfree_done(&R);
	if (C.B) bam_out_close(C.B);
	for (j = 0; j < 2; ++j) { bwa_seq_close(R.ks[j]); inflate_join(&I[j]); err_fclose(fp_sa[j]); }
	err_fflush(stdout);
	fprintf(stderr, "[galn sampe] %lld pairs in %.1f s", C.n_pairs, omp_get_wtime() - t0);
	if (k) fprintf(stderr, "; %lld secondary records", C.n_sec);
	if (no_unal) fprintf(stderr, "; %lld pairs left out", C.n_drop);
	fputc('\n', stderr);
	if (verbose) {
		fprintf(stderr, "[galn sampe] index %.2f s, %d threads; %lld alignments moved by "
		        "pairing; %llu of %llu Q%d singletons mated, %llu of %llu Q%d discordant pairs fixed\n",
		        t_idx, omp_get_max_threads(), C.cnt_chg,
		        (unsigned long long)C.n_mapped[1], (unsigned long long)C.n_tot[1], SW_MIN_MAPQ,
		        (unsigned long long)C.n_mapped[0], (unsigned long long)C.n_tot[0], SW_MIN_MAPQ);
	}
	for (i = 0; i < 2 * SAMPE_BATCH; ++i) { free(C.out[i].s); if (C.rec) free(C.rec[i].s); }
	free(C.out); free(C.rec); free(hdr.s);
	free(pac);
	bwt_destroy(bwt);
	bns_destroy(bns);
	free(prefix); free(rg_line); free(pg.s); free(popt);
	return 0;
}
