/* parts.c: galn index of a reference of more bases than the part size T, as a multi-part index
 * (formats and rules in src/multipart.h).
 *
 * galn_index_run() decides before any other work. The part size T is --part-size, else from the GPU memory
 * (default_part_size: the smallest total memory of the GPUs galn index can see, galn_auto_part_size), or, when a
 * <prefix>.plan exists (and no --force), the plan's T, so a plan made on another node resumes with its own split.
 *   --part-size none, or a plain file of at most T bytes  -> one index, exactly as 0.2.7 (galn_index_build)
 *   a plain file of more than T bytes                     -> scan it (galn_scan_fasta): at most T bases, or one
 *                                                            record, gives one index; otherwise a multi-part index
 *                                                            (FASTQ: one index if it has at most T bases, else refused)
 *   gzip or a pipe                                        -> read into memory as 0.2.7 does, but at most T bytes:
 *                                                            if it ends there, one index from that memory (0.2.7);
 *                                                            if not, it all goes to <prefix>.input.fa (scanned while
 *                                                            written), indexed as a plain file, deleted at the end
 * A multi-part build writes <prefix>.plan first, then builds each part in a child process (this galn again, with
 * --part-range START:END and the same -a/-t/-v), so an exit() in a builder or an OOM kill names the part, and
 * writes <prefix>.pNN.done after the part's 5 files are closed and checked against the plan.
 * Running the same command again resumes: with a <prefix>.plan for the same input (path, size, mtime) and part
 * size, parts whose .done matches the files on disk are kept and the others built. A plan made from a gzip or pipe
 * input names the copy <prefix>.input.fa as its input; <prefix>.input.src, written before the plan, records where
 * the copy came from (a gzip file's absolute path, size and mtime, or a pipe). A gzip file with that identity resumes
 * from the copy an earlier run left without reading the input again, or is complete; a pipe (or a plan without
 * .input.src) is compared byte for byte with the copy, and with the copy gone it cannot be checked and is refused.
 * A plan for anything else is an error. The single-index path likewise refuses a prefix with a plan, and the
 * multi-part path a prefix with a single index (<prefix>.bwt). --force removes the index of the prefix first (the
 * plan and the part files it names, with its .input.fa copy and .input.src unless the copy is this run's input; or
 * a single index) and builds anew; it never removes other files.
 *
 * A part that fails is named with the reason and the other parts are still built; a rerun builds the failed ones.
 * The copy <prefix>.input.fa is kept only while a plan refers to it.
 *
 * Exit codes: 0 done; 1 refused (options, a plan or index of the other kind, FASTQ); 2 I/O error; failed parts: the
 * first failed builder's exit code, or 128 + the signal that killed it.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <inttypes.h>
#include <signal.h>
#include <spawn.h>
#include <dirent.h>
#include <dlfcn.h>
#include <libgen.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <zlib.h>
#include <omp.h>
#include "idxcommon.h"
#include "multipart.h"
#include "parts.h"
#include "bwa_upstream/kseq.h"
KSEQ_DECLARE(gzFile)

extern char **environ;

static const char *PART_EXT[] = { "pac", "ann", "amb", "bwt", "sa", "done" };

/* Without --part-size: the part size from this node's GPUs (else 0), and the line that says so (printed when the
 * reference is split, and with -v always) */
static int64_t g_node_part_size;
static char g_part_line[512];
static char g_plan_line[512];   /* "<prefix>.plan was made with part size X ...": printed only when that plan is used */

static void plan_part_size_line(void)
{
	if (g_plan_line[0]) fprintf(stderr, "[galn index] %s\n", g_plan_line);
}

static char *cat2(const char *a, const char *b)
{
	char *s = (char*)malloc(strlen(a) + strlen(b) + 1);
	if (!s) { fprintf(stderr, "[galn index] out of memory\n"); exit(2); }
	strcpy(s, a);
	strcat(s, b);
	return s;
}

static int exists(const char *prefix, const char *suffix)
{
	struct stat st;
	char *fn = cat2(prefix, suffix);
	int r = stat(fn, &st) == 0;
	free(fn);
	return r;
}

/* The absolute path of fn, also when fn does not exist (its directory must) */
static char *abs_path(const char *fn)
{
	char *r = realpath(fn, NULL), *d, *b, *dr;
	if (r) return r;
	d = strdup(fn); b = strdup(fn);
	if ((dr = realpath(dirname(d), NULL))) {
		r = (char*)malloc(strlen(dr) + strlen(b) + 2);
		sprintf(r, "%s/%s", dr, basename(b));
		free(dr);
	}
	free(d); free(b);
	return r;
}

static int same_file(const char *a, const char *b)
{
	struct stat x, y;
	return a && b && stat(a, &x) == 0 && stat(b, &y) == 0 && x.st_dev == y.st_dev && x.st_ino == y.st_ino;
}

#define SRC_EXT ".input.src"

/* ---- removing an index with --force (only the files galn index writes, and it says which) ---- */

/* <prefix>.plan and the part files it names (<prefix>.pNN.{pac,ann,amb,bwt,sa,done} of its parts, in its name
 * width); for a plan made from a gzip or pipe input also <prefix>.input.src and the copy <prefix>.input.fa, unless
 * that copy is fa, the input of this run. A plan that cannot be read is removed alone: other files are not guessed
 * from their names (an unrelated index such as <prefix>.p14 must survive). */
static void remove_multi(const char *prefix, const char *fa)
{
	char err[GALN_ERRLEN], *plan_fn = cat2(prefix, ".plan"), *spill = cat2(prefix, ".input.fa"), *sabs = abs_path(spill);
	galn_plan_t p;
	int n = 0, rd = galn_plan_read(plan_fn, &p, err) == 0;
	if (rd) {
		for (int j = 0; j < p.n_parts; ++j) {
			char *pp = galn_part_prefix(prefix, j, p.n_parts);
			for (int k = 0; k < 6; ++k) {
				char *fn = (char*)malloc(strlen(pp) + 8);
				sprintf(fn, "%s.%s", pp, PART_EXT[k]);
				if (unlink(fn) == 0) ++n;
				free(fn);
			}
			free(pp);
		}
		if (sabs && !strcmp(p.input, sabs)) {   /* made from a gzip file or a pipe */
			char *src = cat2(prefix, SRC_EXT);
			unlink(src);
			free(src);
			if (same_file(spill, fa)) fprintf(stderr, "[galn index] --force: %s is the input of this run: kept\n", spill);
			else if (unlink(spill) == 0) fprintf(stderr, "[galn index] --force: removed %s (the copy of the input an earlier run made)\n", spill);
		}
	}
	unlink(plan_fn);
	if (rd) {
		char *p0 = galn_part_prefix(prefix, 0, p.n_parts), *p1 = galn_part_prefix(prefix, p.n_parts - 1, p.n_parts);
		fprintf(stderr, "[galn index] --force: removed the multi-part index %s and its %d part files (%d parts: %s to %s.{pac,ann,amb,bwt,sa,done})\n",
				plan_fn, n, p.n_parts, p0, p1);
		free(p0); free(p1);
		galn_plan_free(&p);
	} else
		fprintf(stderr, "[galn index] --force: removed %s, which cannot be read (%s); the part files it named, if any, are left (remove "
				"%s.pNN.* by hand)\n", plan_fn, err, prefix);
	free(plan_fn); free(spill); free(sabs);
}

/* The single path: <prefix>.plan must not exist (aln/samse would take the prefix as multi-part) */
static int stale_plan(const galn_index_opt_t *o)
{
	if (!o->force) {
		fprintf(stderr, "[galn index] %s.plan exists: %s is a multi-part index, and a single index there would leave both kinds. "
				"Use another -p prefix, or --force to remove the multi-part index first\n", o->prefix, o->prefix);
		return 1;
	}
	remove_multi(o->prefix, o->fa);
	return 0;
}

/* The multi-part path: <prefix>.bwt (or bwa's <prefix>.64.bwt) must not exist */
static int stale_single(const galn_index_opt_t *o)
{
	static const char *ext[] = { "pac", "ann", "amb", "bwt", "sa" };
	char fn[16];
	int n = 0;
	if (!exists(o->prefix, ".bwt") && !exists(o->prefix, ".64.bwt")) return 0;
	if (!o->force) {
		fprintf(stderr, "[galn index] %s.bwt exists: %s is a single index, and a multi-part index there would leave both kinds. "
				"Use another -p prefix, or --force to remove the single index first\n", o->prefix, o->prefix);
		return 1;
	}
	for (int v = 0; v < 2; ++v)
		for (int k = 0; k < 5; ++k) {
			char *p;
			sprintf(fn, "%s.%s", v ? ".64" : "", ext[k]);
			p = cat2(o->prefix, fn);
			if (unlink(p) == 0) ++n;
			free(p);
		}
	fprintf(stderr, "[galn index] --force: removed the single index %s.{pac,ann,amb,bwt,sa} (%d files)\n", o->prefix, n);
	return 0;
}

/* ---- the source of a gzip or pipe input: <prefix>.input.src, next to a plan made from the copy <prefix>.input.fa ---- */

typedef struct {
	int pipe;              /* a pipe, a FIFO, or a path that cannot be recorded: no identity */
	char *path;            /* the absolute path of a regular file; for a pipe, as given (for messages) */
	int64_t bytes, mtime;
} src_t;

/* the input of this run: a regular (gzip) file with its identity, or a pipe */
static int src_of(const char *fa, src_t *s, char *err)
{
	struct stat st;
	memset(s, 0, sizeof(*s));
	if (strcmp(fa, "-") && stat(fa, &st) == 0 && S_ISREG(st.st_mode)) {
		if (galn_file_identity(fa, &s->path, &s->bytes, &s->mtime, err) < 0) return -1;
		if (!strpbrk(s->path, "\t\n\r")) return 0;
		free(s->path);   /* a path the file cannot hold: compared byte for byte, as a pipe */
	}
	s->pipe = 1;
	s->path = strdup(fa);
	return 0;
}

static void src_free(src_t *s) { free(s->path); s->path = NULL; }

/* "@source\tfile\t<absolute path>\t<bytes>\t<mtime>\n" or "@source\tpipe\t<path>\n", written atomically */
static int src_write(const char *prefix, const src_t *s, char *err)
{
	char *fn = cat2(prefix, SRC_EXT), *tmp = cat2(fn, ".tmp");
	FILE *fp = fopen(tmp, "w");
	int ok = fp != NULL;
	if (ok) {
		if (s->pipe) fprintf(fp, "@source\tpipe\t%s\n", strpbrk(s->path, "\t\n\r") ? "-" : s->path);
		else fprintf(fp, "@source\tfile\t%s\t%" PRId64 "\t%" PRId64 "\n", s->path, s->bytes, s->mtime);
		ok = fflush(fp) == 0 && fsync(fileno(fp)) == 0;
		ok = fclose(fp) == 0 && ok;
	}
	if (ok) ok = rename(tmp, fn) == 0;
	if (!ok) { snprintf(err, GALN_ERRLEN, "cannot write %s: %s", fn, strerror(errno)); unlink(tmp); }
	free(fn); free(tmp);
	return ok ? 0 : -1;
}

/* 0, or -1 if <prefix>.input.src is missing or not in the format above (err) */
static int src_read(const char *prefix, src_t *s, char *err)
{
	char *fn = cat2(prefix, SRC_EXT), *line = NULL, *f[6], *q;
	size_t m = 0;
	ssize_t l = -1;
	int n = 0, ok = 0;
	FILE *fp = fopen(fn, "r");
	const int found = fp != NULL;
	memset(s, 0, sizeof(*s));
	if (fp) { l = getline(&line, &m, fp); fclose(fp); }
	if (l > 1 && line[l - 1] == '\n') {
		line[l - 1] = 0;
		for (q = line; n < 6; ++n) {
			f[n] = q;
			if (!(q = strchr(q, '\t'))) { ++n; break; }
			*q++ = 0;
		}
		if (n == 3 && !strcmp(f[0], "@source") && !strcmp(f[1], "pipe")) { s->pipe = 1; ok = 1; }
		else if (n == 5 && !strcmp(f[0], "@source") && !strcmp(f[1], "file") && f[2][0] == '/') {
			char *e1, *e2;
			s->bytes = strtoll(f[3], &e1, 10);
			s->mtime = strtoll(f[4], &e2, 10);
			ok = *f[3] && *f[4] && !*e1 && !*e2;
		}
		if (ok) s->path = strdup(f[2]);
	}
	if (!ok) snprintf(err, GALN_ERRLEN, found ? "%s is not in the format of galn index" : "%s is missing", fn);
	free(line); free(fn);
	return ok ? 0 : -1;
}

/* both regular files with the same identity: 0; else 1 with err naming what differs */
static int src_differs(const src_t *old, const src_t *now, char *err)
{
	if (strcmp(old->path, now->path)) snprintf(err, GALN_ERRLEN, "it was made from the input %s, not %s", old->path, now->path);
	else if (old->bytes != now->bytes) snprintf(err, GALN_ERRLEN, "it was made from %s of %" PRId64 " bytes, now %" PRId64, now->path, old->bytes, now->bytes);
	else if (old->mtime != now->mtime)
		snprintf(err, GALN_ERRLEN, "%s was modified after the plan was made (mtime %" PRId64 ", now %" PRId64 ")", now->path, old->mtime, now->mtime);
	else return 0;
	return 1;
}

/* Read the gzip or pipe input fa to its end and compare it with the plain file fn (the copy an earlier run made of
 * it). 0: the same bytes; 1: different (err says where); -1: an error (err). */
static int stream_equals(const char *fa, const char *fn, char *err)
{
	const unsigned B = 1u << 26;
	int fd = open(fa, O_RDONLY), e = errno, fc = fd < 0 ? -1 : open(fn, O_RDONLY), rc = 0;
	uint8_t *a = NULL, *c = NULL;
	int64_t off = 0;
	struct stat st, sf;
	gzFile g = NULL;
	if (fd >= 0) e = errno;
	if (fd < 0 || fc < 0 || fstat(fc, &st) != 0) {
		snprintf(err, GALN_ERRLEN, "cannot open %s: %s", fd < 0 ? fa : fn, strerror(fc < 0 ? e : errno));
		rc = -1;
	} else if (!(a = (uint8_t*)malloc(B)) || !(c = (uint8_t*)malloc(B))) {
		snprintf(err, GALN_ERRLEN, "out of memory");
		rc = -1;
	} else {
		if (fstat(fd, &sf) == 0 && S_ISFIFO(sf.st_mode)) fcntl(fd, F_SETPIPE_SZ, 1 << 20);
		if (!(g = gzdopen(fd, "r"))) { snprintf(err, GALN_ERRLEN, "out of memory"); rc = -1; }
		else { fd = -1; gzbuffer(g, 1 << 22); }
	}
	while (rc == 0) {
		int r = gzread(g, a, B);
		int64_t d = 0;
		if (r < 0) {
			const char *msg = gzerror(g, &e);
			snprintf(err, GALN_ERRLEN, "cannot read %s: %s", fa, e == Z_ERRNO ? strerror(errno) : msg);
			rc = -1;
			break;
		}
		if (r == 0) break;
		const int64_t n = off + r > (int64_t)st.st_size ? (int64_t)st.st_size - off : r;   /* the bytes both have */
		while (d < n) {
			ssize_t x = pread(fc, c + d, n - d, off + d);
			if (x < 0 && errno == EINTR) continue;
			if (x <= 0) { snprintf(err, GALN_ERRLEN, "cannot read %s: %s", fn, x < 0 ? strerror(errno) : "end of file"); rc = -1; break; }
			d += x;
		}
		if (rc == 0 && memcmp(a, c, n)) {
			for (d = 0; a[d] == c[d]; ++d);
			snprintf(err, GALN_ERRLEN, "%s differs from %s at byte %" PRId64, fa, fn, off + d);
			rc = 1;
		} else if (rc == 0 && n < r) {
			snprintf(err, GALN_ERRLEN, "%s has more bytes than the %" PRId64 " of %s", fa, (int64_t)st.st_size, fn);
			rc = 1;
		}
		off += r;
	}
	if (g) {
		e = gzclose(g);
		if (rc == 0 && e != Z_OK) {
			snprintf(err, GALN_ERRLEN, "cannot read %s: %s", fa, e == Z_BUF_ERROR ? "unexpected end of file (a truncated gzip file?)" : "read error");
			rc = -1;
		}
	}
	if (rc == 0 && off != (int64_t)st.st_size) {
		snprintf(err, GALN_ERRLEN, "%s has %" PRId64 " bytes, %s %" PRId64, fa, off, fn, (int64_t)st.st_size);
		rc = 1;
	}
	if (fd >= 0) close(fd);
	if (fc >= 0) close(fc);
	free(a); free(c);
	return rc;
}

/* The bases of a FASTQ (or mixed) file as the FASTA step's upstream code counts them (bns_fasta2bntseq: kseq_read) */
static int64_t fastq_bases(const char *fn)
{
	gzFile fp = gzopen(fn, "r");
	kseq_t *ks;
	int64_t l = 0;
	if (!fp) return -1;
	ks = kseq_init(fp);
	while (kseq_read(ks) >= 0) l += (int64_t)ks->seq.l;
	kseq_destroy(ks);
	gzclose(fp);
	return l;
}

/* ---- the parts ---- */

/* The first line of <part>.ann ("l_pac n_seqs seed") against the plan: the FASTA step and the scan must agree */
static int check_ann(const char *pp, const galn_part_t *q, char *err)
{
	char *fn = cat2(pp, ".ann");
	FILE *fp = fopen(fn, "r");
	int64_t l_pac = -1, n_seqs = -1;
	int ok = fp && fscanf(fp, "%" SCNd64 " %" SCNd64, &l_pac, &n_seqs) == 2;
	if (fp) fclose(fp);
	if (!ok) snprintf(err, GALN_ERRLEN, "cannot read %s", fn);
	else if (l_pac != q->l_pac || n_seqs != q->n_seqs) {
		snprintf(err, GALN_ERRLEN, "%s has %" PRId64 " bases in %" PRId64 " sequences, the plan %" PRId64 " in %" PRId64,
				fn, l_pac, n_seqs, q->l_pac, q->n_seqs);
		ok = 0;
	}
	free(fn);
	return ok ? 0 : -1;
}

/* Build one part in a child: this galn, `index --part-range START:END --part-parent PID [-t] [-v] [-a] -p PART FASTA` */
static int run_part(const galn_index_opt_t *o, const char *fa, const char *pp, const char *range)
{
	char *av[18], parent[24];
	int ac = 0, st, e;
	pid_t pid;
	snprintf(parent, sizeof(parent), "%ld", (long)getpid());   /* the child stops if it is not ours any more */
	av[ac++] = (char*)"galn"; av[ac++] = (char*)"index"; av[ac++] = (char*)"--part-range"; av[ac++] = (char*)range;
	av[ac++] = (char*)"--part-parent"; av[ac++] = parent;
	if (o->threads) { av[ac++] = (char*)"-t"; av[ac++] = (char*)o->threads; }
	if (o->verbose) av[ac++] = (char*)"-v";
	if (o->cpu) { av[ac++] = (char*)"-a"; av[ac++] = (char*)"cpu"; }
	else if (o->algo) { av[ac++] = (char*)"-a"; av[ac++] = (char*)o->algo; }
	av[ac++] = (char*)"-p"; av[ac++] = (char*)pp;
	av[ac++] = (char*)fa;
	av[ac] = NULL;
	fflush(stdout); fflush(stderr);
	if ((e = posix_spawn(&pid, "/proc/self/exe", NULL, NULL, av, environ)) != 0) {
		fprintf(stderr, "[galn index] %s: cannot start the builder: %s\n", pp, strerror(e));
		return 2;
	}
	while (waitpid(pid, &st, 0) < 0)
		if (errno != EINTR) { fprintf(stderr, "[galn index] %s: waitpid: %s\n", pp, strerror(errno)); return 2; }
	if (WIFEXITED(st)) {
		if (WEXITSTATUS(st) != 0) fprintf(stderr, "[galn index] %s: the builder failed with exit code %d\n", pp, WEXITSTATUS(st));
		return WEXITSTATUS(st);
	}
	e = WIFSIGNALED(st) ? WTERMSIG(st) : 0;
	fprintf(stderr, "[galn index] %s: the builder was killed by signal %d (%s)%s\n", pp, e, strsignal(e),
			e == SIGKILL ? ", e.g. for lack of memory" : "");
	return 128 + e;
}

/* Every part of plan p (of input fa) that is not done; spill: delete this file when all are. A part that fails is
 * reported and the other parts are still built (a rerun builds only the failed ones); returns the first failure's code. */
static int build_parts(const galn_index_opt_t *o, const char *fa, const galn_plan_t *p, const char *spill)
{
	char err[GALN_ERRLEN], range[64];
	int built = 0, kept = 0, failed = 0, rc, rc0 = 0;
	double t0 = galn_realtime();
	for (int j = 0; j < p->n_parts; ++j) {
		const galn_part_t *q = &p->part[j];
		char *pp = galn_part_prefix(o->prefix, j, p->n_parts), *done = cat2(pp, ".done");
		double t = galn_realtime();
		if (galn_done_verify(pp, q->l_pac, NULL) == 0 && check_ann(pp, q, err) == 0) {
			fprintf(stderr, "[galn index] part %d of %d: %s is done, kept\n", j + 1, p->n_parts, pp);
			++kept;
			free(pp); free(done);
			continue;
		}
		unlink(done);
		fprintf(stderr, "[galn index] part %d of %d: %s, bytes %" PRId64 "-%" PRId64 " of %s, %" PRId64 " sequences, %.2f Gbp\n",
				j + 1, p->n_parts, pp, q->byte_start, q->byte_end, fa, q->n_seqs, q->l_pac / 1e9);
		snprintf(range, sizeof(range), "%" PRId64 ":%" PRId64, q->byte_start, q->byte_end);
		if ((rc = run_part(o, fa, pp, range)) != 0) {
			fprintf(stderr, "[galn index] part %d of %d (%s) failed%s\n", j + 1, p->n_parts, pp,
					j + 1 < p->n_parts ? "; going on with the next part" : "");
		} else if (check_ann(pp, q, err) < 0 || galn_done_write(pp, err) < 0 || galn_done_verify(pp, q->l_pac, err) < 0) {
			unlink(done);
			fprintf(stderr, "[galn index] part %d of %d (%s): its files do not match the plan: %s\n", j + 1, p->n_parts, pp, err);
			rc = 2;
		} else {
			fprintf(stderr, "[galn index] part %d of %d: %s done in %.1f s\n", j + 1, p->n_parts, pp, galn_realtime() - t);
			++built;
		}
		if (rc != 0 && ++failed == 1) rc0 = rc;
		free(pp); free(done);
	}
	if (failed) {
		fprintf(stderr, "[galn index] %d of %d parts failed (see above); the %d finished parts are kept%s: run the same command "
				"again to build the rest\n", failed, p->n_parts, built + kept, spill ? ", and so is the copy of the input" : "");
		return rc0;
	}
	if (spill && unlink(spill) == 0) fprintf(stderr, "[galn index] removed %s\n", spill);
	{
		char *p0 = galn_part_prefix(o->prefix, 0, p->n_parts), *p1 = galn_part_prefix(o->prefix, p->n_parts - 1, p->n_parts);
		fprintf(stderr, "[galn index] done in %.1f s: %s.plan and %d parts, %s to %s.{pac,ann,amb,bwt,sa,done} (%d built, %d kept)\n",
				galn_realtime() - t0, o->prefix, p->n_parts, p0, p1, built, kept);
		free(p0); free(p1);
	}
	return 0;
}

/* The copy of a gzip or pipe input that no plan refers to, while one index is built from it in this process: deleted
 * also when the builder ends the process with exit() (e.g. upstream err_fatal) */
static const char *volatile g_spill_tmp;
static void spill_atexit(void) { if (g_spill_tmp) unlink(g_spill_tmp); }

/* One index of fa, exactly as 0.2.7; spill: fa is the copy of a gzip or pipe input, deleted afterwards */
static int build_single(const galn_index_opt_t *o, const char *fa, const char *spill)
{
	static int registered;
	int rc;
	if (spill) {
		if (!registered) registered = atexit(spill_atexit) == 0;
		g_spill_tmp = spill;
	}
	rc = galn_index_build(o, fa, o->prefix, NULL);
	if (spill) {
		g_spill_tmp = NULL;
		if (unlink(spill) == 0) fprintf(stderr, "[galn index] removed %s\n", spill);
	}
	return rc;
}

/* After the scan s of the plain file fa (abs, mtime): one index, or write the plan and build the parts. spill: fa is
 * the copy of a gzip or pipe input src (deleted when no plan refers to it), else NULL. */
static int split_and_build(const galn_index_opt_t *o, const char *fa, char *abs, int64_t bytes, int64_t mtime, galn_scan_t *s,
		const char *spill, const src_t *src)
{
	char err[GALN_ERRLEN];
	galn_plan_t p;
	int rc;
	if (s->fastq) {   /* the scan counts quality lines as bases: count as the FASTA step does */
		int64_t nb = fastq_bases(fa);
		galn_scan_free(s); free(abs);
		if (nb >= 0 && nb <= o->part_size) {   /* one index, as 0.2.7 */
			fprintf(stderr, "[galn index] %s: FASTQ input of %" PRId64 " bases, at most the part size %" PRId64 ": one index\n", fa, nb, o->part_size);
			return build_single(o, fa, spill);
		}
		if (nb < 0) fprintf(stderr, "[galn index] cannot open %s: %s\n", fa, strerror(errno));
		else fprintf(stderr, "[galn index] %s: FASTQ input (a line starts with '+') of %" PRId64 " bases, more than the part size %" PRId64
				": a multi-part index needs a FASTA file\n", fa, nb, o->part_size);
		if (spill) unlink(spill);
		return nb < 0 ? 2 : 1;
	}
	if (galn_plan_split(s, o->part_size, &p, err) < 0) {
		fprintf(stderr, "[galn index] %s: %s\n", fa, err);
		galn_scan_free(s); free(abs);
		if (spill) unlink(spill);
		return 1;
	}
	galn_scan_free(s);
	if (p.input_bytes != bytes) {
		fprintf(stderr, "[galn index] %s changed while it was read (%" PRId64 " bytes, now %" PRId64 ")\n", fa, p.input_bytes, bytes);
		galn_plan_free(&p); free(abs);
		if (spill) unlink(spill);
		return 2;
	}
	if (p.n_parts == 1) {   /* at most T bases, or one sequence: one index, as 0.2.7 */
		if (p.l_pac > o->part_size)
			fprintf(stderr, "[galn index] %s: %.2f Gbp in %" PRId64 " sequence(s) cannot be cut at a sequence boundary: one index\n",
					fa, p.l_pac / 1e9, p.n_seqs);
		galn_plan_free(&p); free(abs);
		return build_single(o, fa, spill);   /* (no plan refers to a copy: it is deleted) */
	}
	p.input = abs;
	p.input_mtime = mtime;
	if (stale_single(o) != 0) {
		galn_plan_free(&p);
		if (spill) unlink(spill);
		return 1;
	}
	for (int j = 0; j < p.n_parts; ++j) {   /* .done markers of an older plan with the same part names */
		char *pp = galn_part_prefix(o->prefix, j, p.n_parts), *done = cat2(pp, ".done");
		unlink(done);
		free(pp); free(done);
	}
	if (spill && src_write(o->prefix, src, err) < 0) {   /* where the copy came from, before the plan that names the copy */
		fprintf(stderr, "[galn index] %s\n", err);
		galn_plan_free(&p);
		unlink(spill);
		return 2;
	}
	if (galn_plan_write(o->prefix, &p, err) < 0) {
		fprintf(stderr, "[galn index] %s.plan: %s\n", o->prefix, err);
		galn_plan_free(&p);
		if (spill) {
			char *sf = cat2(o->prefix, SRC_EXT);
			unlink(sf); free(sf);
			unlink(spill);
		}
		return 2;
	}
	if (g_node_part_size && !o->verbose) fprintf(stderr, "[galn index] %s\n", g_part_line);   /* (-v: printed at the start) */
	fprintf(stderr, "[galn index] %s: %.2f Gbp in %" PRId64 " sequences, more than the part size %" PRId64 ": a multi-part index of "
			"%d parts, plan in %s.plan\n", fa, p.l_pac / 1e9, p.n_seqs, o->part_size, p.n_parts, o->prefix);
	rc = build_parts(o, fa, &p, spill);
	galn_plan_free(&p);
	return rc;
}

/* An existing <prefix>.plan before a multi-part build of plain file fa (abs, bytes, mtime): resume it if it is for this
 * input and part size; else an error, or with --force remove it. Returns -1 to go on with a new plan, else the exit code. */
static int existing_plan(const galn_index_opt_t *o, const char *fa, const char *abs, int64_t bytes, int64_t mtime, const char *spill)
{
	char err[GALN_ERRLEN], *plan_fn = cat2(o->prefix, ".plan");
	galn_plan_t p;
	int r = galn_plan_read(plan_fn, &p, err), rc;
	if (r == 0 && !o->force && galn_plan_matches(&p, abs, bytes, mtime, o->part_size, err) == 1) {
		plan_part_size_line();
		fprintf(stderr, "[galn index] %s: resuming the multi-part index of %s (%d parts); parts with a matching .done are kept\n",
				plan_fn, fa, p.n_parts);
		rc = stale_single(o) != 0 ? 1 : build_parts(o, fa, &p, spill);
		galn_plan_free(&p); free(plan_fn);
		return rc;
	}
	if (r == 0) galn_plan_free(&p);
	if (!o->force) {
		fprintf(stderr, "[galn index] %s exists and is not for this run: %s. Use another -p prefix, or --force to remove that "
				"multi-part index and build a new one\n", plan_fn, err);
		free(plan_fn);
		return 1;
	}
	free(plan_fn);
	remove_multi(o->prefix, fa);
	return -1;
}

/* A plain file of more than T bytes */
static int index_plain(const galn_index_opt_t *o)
{
	char err[GALN_ERRLEN], *abs;
	int64_t bytes, mtime;
	galn_scan_t s;
	double t;
	int rc;
	if (galn_file_identity(o->fa, &abs, &bytes, &mtime, err) < 0) { fprintf(stderr, "[galn index] %s\n", err); return 2; }
	if (exists(o->prefix, ".plan") && (rc = existing_plan(o, o->fa, abs, bytes, mtime, NULL)) >= 0) { free(abs); return rc; }
	t = galn_realtime();
	if (galn_scan_fasta(o->fa, &s, err) < 0) { fprintf(stderr, "[galn index] %s\n", err); free(abs); return 2; }
	fprintf(stderr, "[galn index] %s: %" PRId64 " bytes, scanned in %.1f s on %d threads\n", o->fa, s.bytes, galn_realtime() - t,
			omp_get_max_threads());
	return split_and_build(o, o->fa, abs, bytes, mtime, &s, NULL, NULL);
}

static int write_all(int fd, const uint8_t *b, int64_t n)
{
	while (n > 0) {
		ssize_t r = write(fd, b, n < (1 << 30) ? n : (1 << 30));
		if (r < 0 && errno == EINTR) continue;
		if (r <= 0) return -1;
		b += r; n -= r;
	}
	return 0;
}

/* An existing <prefix>.plan before reading the gzip or pipe input src. Only a plan made from the copy <prefix>.input.fa
 * (an earlier run from a gzip file or a pipe) is for such an input, and only for the input it was made from
 * (<prefix>.input.src): a gzip file with the same path, size and mtime resumes from the copy without being read
 * again, or is complete; a pipe (or a plan without .input.src) is compared byte for byte with the copy, and refused
 * when the copy is gone. With --force the plan is removed. Returns -1 to go on (read the input), else the exit code. */
static int existing_plan_stream(const galn_index_opt_t *o, const char *spill, const src_t *src)
{
	char err[GALN_ERRLEN] = "", e2[GALN_ERRLEN] = "", *plan_fn = cat2(o->prefix, ".plan"), *sabs = abs_path(spill), *abs = NULL;
	int64_t bytes, mtime;
	galn_plan_t p;
	src_t old;
	int rd = galn_plan_read(plan_fn, &p, err) == 0, ours = rd && sabs && !strcmp(p.input, sabs), rc = -1;
	memset(&old, 0, sizeof(old));
	if (!o->force && rd && !ours) snprintf(err, GALN_ERRLEN, "it was made for the input %s", p.input);
	else if (!o->force && ours && p.part_size != o->part_size)
		snprintf(err, GALN_ERRLEN, "it was made with part size %" PRId64 ", not %" PRId64, p.part_size, o->part_size);
	else if (!o->force && ours) {
		const int recorded = src_read(o->prefix, &old, e2) == 0;
		const int known = recorded && !old.pipe && !src->pipe;   /* two gzip files: their identities are compared */
		const int copy = galn_file_identity(spill, &abs, &bytes, &mtime, NULL) == 0;
		if (known && src_differs(&old, src, err)) {
			/* another gzip file, or this one was changed: refused */
		} else if (copy) {
			int same = 1;
			if (galn_plan_matches(&p, abs, bytes, mtime, o->part_size, e2) != 1) {
				snprintf(err, GALN_ERRLEN, "%s, the copy of the input it was made from, does not match it: %s", spill, e2);
				same = 0;
			} else if (!known) {   /* nothing to go by but the bytes */
				fprintf(stderr, "[galn index] %s: comparing %s with %s, the copy of the input an earlier run made (%s)\n", plan_fn, o->fa,
						spill, !recorded ? e2 : old.pipe ? "that input was a pipe" : "this input is a pipe");
				same = stream_equals(o->fa, spill, err);
				if (same < 0) { fprintf(stderr, "[galn index] %s\n", err); rc = 2; }
				else if (same == 0 && !src->pipe && src_write(o->prefix, src, e2) < 0) fprintf(stderr, "[galn index] %s\n", e2);   /* checkable from now on */
				same = same == 0;
			}
			if (same) {
				plan_part_size_line();
				fprintf(stderr, "[galn index] %s: resuming from %s, the input as an earlier run read it (%s %s)\n", plan_fn, spill, o->fa,
						known ? "has the same path, size and mtime and is not read again" : "has the same bytes");
				rc = stale_single(o) != 0 ? 1 : build_parts(o, spill, &p, spill);
			}
		} else {   /* the copy is removed once every part is done */
			int all = 1;
			for (int j = 0; all && j < p.n_parts; ++j) {
				char *pp = galn_part_prefix(o->prefix, j, p.n_parts);
				all = galn_done_verify(pp, p.part[j].l_pac, NULL) == 0;
				free(pp);
			}
			if (!all) snprintf(err, GALN_ERRLEN, "its parts are not all done and %s, the copy of the input it was made from, is gone", spill);
			else if (exists(o->prefix, ".bwt")) snprintf(err, GALN_ERRLEN, "%s.bwt exists too", o->prefix);
			else if (!recorded)
				snprintf(err, GALN_ERRLEN, "it was made from a gzip file or a pipe it did not record (%s), and %s, the copy of that input, is "
						"gone, so galn index cannot check that %s is that input. The index is complete: use it as it is", e2, spill, o->fa);
			else if (!known)
				snprintf(err, GALN_ERRLEN, "it was made from %s%s, and %s, the copy of that input, is gone, so galn index cannot check that %s%s is "
						"that input (a pipe has no path, size or mtime). The index is complete: use it as it is", old.pipe ? "a pipe " : "",
						old.path, spill, src->pipe ? "the pipe " : "", o->fa);
			else {
				plan_part_size_line();
				fprintf(stderr, "[galn index] %s: the multi-part index is complete, nothing to do (%s has the path, size and mtime of the input "
						"it was made from and was not read again; use --force to build it anew)\n", plan_fn, o->fa);
				rc = 0;
			}
		}
	}
	if (rc < 0 && !o->force) {
		fprintf(stderr, "[galn index] %s exists and is not for this run: %s. Use another -p prefix, or --force to remove that multi-part "
				"index and build a new one\n", plan_fn, err[0] ? err : "another index");
		rc = 1;
	}
	if (rd) galn_plan_free(&p);
	src_free(&old);
	free(abs); free(sabs); free(plan_fn);
	if (rc < 0) remove_multi(o->prefix, o->fa);
	return rc;
}

/* gzip or a pipe */
static int index_stream(const galn_index_opt_t *o)
{
	const int64_t T = o->part_size;
	char err[GALN_ERRLEN], *spill = cat2(o->prefix, ".input.fa"), *abs;
	const char *why = NULL;
	int64_t len, bytes, mtime;
	int rereadable, fd, rc, ze, rd_fail = 0;
	void *rest;
	uint8_t *b, *buf = NULL;
	galn_scan_t s;
	src_t src;
	gzFile g;
	double t = galn_realtime();

	if (same_file(spill, o->fa)) {
		fprintf(stderr, "[galn index] the input %s is %s, where galn index would copy it: use another -p prefix\n", o->fa, spill);
		free(spill);
		return 1;
	}
	if (src_of(o->fa, &src, err) < 0) { fprintf(stderr, "[galn index] %s\n", err); free(spill); return 2; }
	if (exists(o->prefix, ".plan") && (rc = existing_plan_stream(o, spill, &src)) >= 0) { src_free(&src); free(spill); return rc; }
	b = galn_fasta_read_stream(o->fa, T, &len, &rereadable, &rest);
	if (!rest) {   /* at most T bytes: one index from these bytes, exactly as 0.2.7 */
		src_free(&src);
		free(spill);
		galn_fasta_preload(o->fa, b, len, rereadable);
		return galn_index_build(o, o->fa, o->prefix, NULL);
	}

	/* more than T bytes: all of it to <prefix>.input.fa, scanned on the way */
	g = (gzFile)rest;
	fprintf(stderr, "[galn index] %s: more than %" PRId64 " bytes: copying it to %s for a multi-part index\n", o->fa, T, spill);
	if ((fd = open(spill, O_WRONLY | O_CREAT | O_TRUNC, 0666)) < 0) {
		fprintf(stderr, "[galn index] cannot write %s: %s\n", spill, strerror(errno));
		src_free(&src); free(spill); free(b); gzclose(g);
		return 2;
	}
	galn_scan_init(&s);
	if (write_all(fd, b, len) < 0) why = strerror(errno);
	else if (galn_scan_feed(&s, b, len) < 0) why = "out of memory";
	free(b);
	if (!why && !(buf = (uint8_t*)malloc(1 << 26))) why = "out of memory";
	while (!why) {
		int r = gzread(g, buf, 1 << 26), e;
		if (r < 0) {
			const char *msg = gzerror(g, &e);
			fprintf(stderr, "[galn index] %s: %s\n", o->fa, e == Z_ERRNO ? strerror(errno) : msg);
			why = "the input could not be read to the end";
			rd_fail = 1;
		} else if (r == 0) break;
		else if (write_all(fd, buf, r) < 0) why = strerror(errno);
		else if (galn_scan_feed(&s, buf, r) < 0) why = "out of memory";
	}
	free(buf);
	ze = gzclose(g);
	if (!why && ze != Z_OK) {   /* gzread() ends a truncated gzip file without an error: gzclose() reports it */
		fprintf(stderr, "[galn index] %s: %s\n", o->fa, ze == Z_BUF_ERROR ? "unexpected end of file (a truncated gzip file?)" : "read error");
		why = "the input could not be read to the end";
		rd_fail = 1;
	}
	if (!why && fsync(fd) != 0) why = strerror(errno);
	if (close(fd) != 0 && !why) why = strerror(errno);
	if (why) {
		if (rd_fail) fprintf(stderr, "[galn index] %s could not be read to the end: %s is removed, nothing is built\n", o->fa, spill);
		else fprintf(stderr, "[galn index] cannot write %s: %s\n", spill, why);
		unlink(spill);
		galn_scan_free(&s);
		src_free(&src);
		free(spill);
		return 2;
	}
	galn_scan_end(&s);
	if (galn_file_identity(spill, &abs, &bytes, &mtime, err) < 0) {
		fprintf(stderr, "[galn index] %s\n", err);
		unlink(spill);
		galn_scan_free(&s); src_free(&src); free(spill);
		return 2;
	}
	fprintf(stderr, "[galn index] %s: %" PRId64 " bytes written and scanned in %.1f s\n", spill, bytes, galn_realtime() - t);
	rc = split_and_build(o, spill, abs, bytes, mtime, &s, spill, &src);
	src_free(&src);
	free(spill);
	return rc;
}

/* The smallest total memory of the GPUs this process can see (CUDA_VISIBLE_DEVICES applies) and that GPU's name; returns
 * the number of GPUs (0: none, or no CUDA driver). The driver API is loaded at run time, so galn needs no driver to
 * start, and cuInit/cuDeviceTotalMem make no CUDA context: the part builders (child processes) get all GPU memory. */
static int gpu_min_memory(double *bytes, char *name, int len)
{
	typedef int (*init_f)(unsigned);
	typedef int (*count_f)(int *);
	typedef int (*get_f)(int *, int);
	typedef int (*mem_f)(size_t *, int);
	typedef int (*name_f)(char *, int, int);
	void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);   /* kept open: the GPU builders use the driver too */
	init_f init; count_f count; get_f get; mem_f mem; name_f nm;
	int n = 0, k = 0;
	if (!h) return 0;
	init = (init_f)dlsym(h, "cuInit");
	count = (count_f)dlsym(h, "cuDeviceGetCount");
	get = (get_f)dlsym(h, "cuDeviceGet");
	mem = (mem_f)dlsym(h, "cuDeviceTotalMem_v2");
	nm = (name_f)dlsym(h, "cuDeviceGetName");
	if (!init || !count || !get || !mem || !nm || init(0) != 0 || count(&n) != 0) return 0;
	for (int i = 0; i < n; ++i) {
		int dev;
		size_t b;
		if (get(&dev, i) != 0 || mem(&b, dev) != 0) continue;
		if (k++ == 0 || (double)b < *bytes) {
			*bytes = (double)b;
			if (nm(name, len, dev) != 0) snprintf(name, len, "GPU %d", i);
		}
	}
	return k;
}

/* The part size without --part-size : from the smallest GPU's memory (env GALN_GPU_MEM_BYTES, a
 * test hook, replaces it: one GPU of that many bytes); -a cpu or no GPU: GALN_PART_BASES. Sets g_part_line; -1 (after a
 * message) when GALN_GPU_MEM_BYTES is not a number of bytes. */
static int64_t default_part_size(const galn_index_opt_t *o)
{
	const char *env = getenv("GALN_GPU_MEM_BYTES");
	char name[256] = "";
	double m = 0;
	int n = 0;
	int64_t T;
	if (o->cpu) {
		T = galn_auto_part_size(0, 0);
		snprintf(g_part_line, sizeof(g_part_line), "part size %" PRId64 " Gbp (-a cpu: not from the GPU memory); --part-size to change",
				T / 1000000000);
		return T;
	}
	if (env && *env) {   /* a number of bytes, 0 to 1e15 (0: the floor, 16 Gbp); anything else is an error */
		char *end;
		m = strtod(env, &end);
		while (*end == ' ' || *end == '\t' || *end == '\n') ++end;
		if (end == env || *end || !(m >= 0 && m <= 1e15)) {
			fprintf(stderr, "[galn index] GALN_GPU_MEM_BYTES=%s: not a number of bytes from 0 to 1e15 (a test hook: the smallest GPU's "
					"memory)\n", env);
			return -1;
		}
		n = 1;
		snprintf(name, sizeof(name), "GALN_GPU_MEM_BYTES");
	} else n = gpu_min_memory(&m, name, sizeof(name));
	T = galn_auto_part_size(m, n);
	if (n > 0)
		snprintf(g_part_line, sizeof(g_part_line), "part size %" PRId64 " Gbp, from the smallest GPU's memory (%s, %.1f GiB); --part-size "
				"to change", T / 1000000000, name, m / (1 << 30));
	else snprintf(g_part_line, sizeof(g_part_line), "part size %" PRId64 " Gbp (no GPU visible); --part-size to change", T / 1000000000);
	return T;
}

int galn_index_run(const galn_index_opt_t *o0)
{
	galn_index_opt_t oo = *o0;
	const galn_index_opt_t *o = &oo;
	struct stat st;
	int stream = 0, large = 0;
	if (!oo.part_size_given) {   /* before the choice between one index and a multi-part index */
		char err[GALN_ERRLEN], *plan_fn = cat2(oo.prefix, ".plan");
		galn_plan_t p;
		oo.part_size = g_node_part_size = default_part_size(o);
		if (oo.part_size < 0) { free(plan_fn); return 1; }
		if (oo.verbose) fprintf(stderr, "[galn index] %s\n", g_part_line);
		/* a plan of this prefix: its T, so a build made on another node (or with --part-size) resumes with its split */
		if (!oo.force && exists(oo.prefix, ".plan") && galn_plan_read(plan_fn, &p, err) == 0) {
			if (p.part_size > 0 && p.part_size != oo.part_size) {   /* said only if the plan is resumed (it may be for another input) */
				snprintf(g_plan_line, sizeof(g_plan_line), "%s was made with part size %" PRId64 ": without --part-size, galn index goes "
						"on with it (this node would choose %" PRId64 ")", plan_fn, p.part_size, oo.part_size);
				oo.part_size = p.part_size;
			}
			galn_plan_free(&p);
		}
		free(plan_fn);
	}
	const int64_t T = o->part_size;
	if (T > 0 && stat(o->fa, &st) == 0) {   /* stat, not open: opening a FIFO here could lose its data */
		if (!S_ISREG(st.st_mode)) stream = 1;
		else {
			int fd = open(o->fa, O_RDONLY);
			uint8_t m[2];
			if (fd >= 0) {
				if (st.st_size >= 2 && pread(fd, m, 2, 0) == 2 && m[0] == 0x1f && m[1] == 0x8b) stream = 1;
				else if (st.st_size > T) large = 1;
				close(fd);
			}
		}
	}
	if (!stream && !large) {   /* one index, exactly as 0.2.7 */
		if (exists(o->prefix, ".plan") && stale_plan(o) != 0) return 1;
		return galn_index_build(o, o->fa, o->prefix, NULL);
	}
	if (o->threads && atoi(o->threads) > 0) omp_set_num_threads(atoi(o->threads));
	/* the parts are built by child processes: a SIGCHLD ignored by whatever started galn (inherited across exec) would
	 * make the kernel reap them, and waitpid() fail although every part was built */
	signal(SIGCHLD, SIG_DFL);
	return large ? index_plain(o) : index_stream(o);
}
