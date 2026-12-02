/* multipart.c: the multi-part index of G-ALN 0.2.8 (formats and rules in multipart.h). */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <inttypes.h>
#include <sys/stat.h>
#include "multipart.h"
#include "version.h"
#ifdef _OPENMP
#include <omp.h>
static int omp_threads(void) { return omp_get_max_threads(); }
#else
static int omp_threads(void) { return 1; }
#endif

static int fail(char *err, const char *fmt, ...)
{
	if (err) {
		va_list ap;
		va_start(ap, fmt);
		vsnprintf(err, GALN_ERRLEN, fmt, ap);
		va_end(ap);
	}
	return -1;
}

static char *cat2(const char *a, const char *b)
{
	size_t la = strlen(a), lb = strlen(b);
	char *s = (char*)malloc(la + lb + 1);
	if (!s) return NULL;
	memcpy(s, a, la);
	memcpy(s + la, b, lb + 1);
	return s;
}

static int file_exists(const char *prefix, const char *suffix)
{
	struct stat st;
	char *fn = cat2(prefix, suffix);
	int r = fn && stat(fn, &st) == 0;
	free(fn);
	return r;
}

/* The whole file into memory (+1 byte for a NUL); for the small text files (plan, .done) */
static char *slurp(const char *fn, size_t *len, char *err)
{
	FILE *fp = fopen(fn, "rb");
	char *b = NULL;
	size_t n = 0, m = 0;
	if (!fp) { fail(err, "cannot open %s: %s", fn, strerror(errno)); return NULL; }
	for (;;) {
		size_t r;
		if (m - n < 4096) {
			char *t;
			m = m ? m * 2 : 65536;
			if (!(t = (char*)realloc(b, m))) { free(b); fclose(fp); fail(err, "out of memory"); return NULL; }
			b = t;
		}
		r = fread(b + n, 1, m - n - 1, fp);
		n += r;
		if (r == 0) break;
	}
	if (ferror(fp)) { free(b); fclose(fp); fail(err, "cannot read %s: %s", fn, strerror(errno)); return NULL; }
	fclose(fp);
	b[n] = 0;
	*len = n;
	return b;
}

/* Write buf to fn through fn.tmp<pid> + fsync + rename */
static int write_atomic(const char *fn, const void *buf, size_t len, char *err)
{
	char *tmp = (char*)malloc(strlen(fn) + 32);
	FILE *fp;
	int ok;
	if (!tmp) return fail(err, "out of memory");
	sprintf(tmp, "%s.tmp%ld", fn, (long)getpid());
	if (!(fp = fopen(tmp, "wb"))) { fail(err, "cannot write %s: %s", tmp, strerror(errno)); free(tmp); return -1; }
	ok = fwrite(buf, 1, len, fp) == len && fflush(fp) == 0 && fsync(fileno(fp)) == 0;
	ok = (fclose(fp) == 0) && ok;
	if (!ok || rename(tmp, fn) != 0) {
		fail(err, "cannot write %s: %s", fn, strerror(errno));
		unlink(tmp);
		free(tmp);
		return -1;
	}
	free(tmp);
	return 0;
}

/* ---- sizes and names ---- */

int64_t galn_auto_part_size(double min_gpu_bytes, int n_gpus)
{
	double g;
	if (n_gpus <= 0) return GALN_PART_BASES;
	g = (min_gpu_bytes - 12.0 * (1 << 30)) / 1e9;   /* Gbp; for g >= 0 the cast below rounds down */
	if (!(g >= GALN_PART_MIN_BASES / 1e9)) return GALN_PART_MIN_BASES;   /* (also NaN) */
	if (g >= GALN_PART_BASES / 1e9) return GALN_PART_BASES;
	return (int64_t)g * 1000000000LL;
}

int galn_parse_size(const char *s, int64_t *size)
{
	uint64_t ip = 0, fr = 0, den = 1, mult = 1, v, f;
	int ni = 0, nd = 0;
	const char *p = s;
	if (!s) return -1;
	if (!strcmp(s, "none")) { *size = 0; return 0; }
	for (; *p >= '0' && *p <= '9'; ++p, ++ni) {
		if (ip > (uint64_t)INT64_MAX / 10) return -1;
		ip = ip * 10 + (uint64_t)(*p - '0');
	}
	if (ni == 0) return -1;
	if (*p == '.') {
		for (++p; *p >= '0' && *p <= '9'; ++p, ++nd) {
			if (nd == 18) return -1;
			fr = fr * 10 + (uint64_t)(*p - '0');
			den *= 10;
		}
		if (nd == 0) return -1;
	}
	switch (*p) {
	case 'K': case 'k': mult = 1000ULL; ++p; break;
	case 'M': case 'm': mult = 1000000ULL; ++p; break;
	case 'G': case 'g': mult = 1000000000ULL; ++p; break;
	case 'T': case 't': mult = 1000000000000ULL; ++p; break;
	}
	if (*p) return -1;
	if (ip > (uint64_t)INT64_MAX / mult) return -1;
	v = ip * mult;
	if (den <= mult) f = fr * (mult / den);        /* fr < den, so f < mult */
	else {
		if (fr % (den / mult)) return -1;          /* not a whole number of bases */
		f = fr / (den / mult);
	}
	if (f > (uint64_t)INT64_MAX - v) return -1;
	v += f;
	if (v < 1) return -1;
	*size = (int64_t)v;
	return 0;
}

int galn_part_width(int n_parts)
{
	int w = 1;
	for (int x = n_parts - 1; x >= 10; x /= 10) ++w;
	return w < 2 ? 2 : w;
}

char *galn_part_prefix(const char *prefix, int j, int n_parts)
{
	char *s = (char*)malloc(strlen(prefix) + 16);
	if (s) sprintf(s, "%s.p%0*d", prefix, galn_part_width(n_parts), j);
	return s;
}

/* ---- FNV-1a 64 ---- */

uint64_t galn_fnv1a64(uint64_t h, const void *buf, size_t n)
{
	const uint8_t *b = (const uint8_t*)buf;
	for (size_t i = 0; i < n; ++i) {
		h ^= b[i];
		h *= 0x100000001b3ULL;
	}
	return h;
}

int galn_fnv1a64_file(const char *fn, uint64_t *fp, char *err)
{
	FILE *f = fopen(fn, "rb");
	uint8_t buf[1 << 16];
	uint64_t h = GALN_FNV_INIT;
	size_t r;
	if (!f) return fail(err, "cannot open %s: %s", fn, strerror(errno));
	while ((r = fread(buf, 1, sizeof(buf), f)) > 0) h = galn_fnv1a64(h, buf, r);
	if (ferror(f)) { fclose(f); return fail(err, "cannot read %s", fn); }
	fclose(f);
	*fp = h;
	return 0;
}

/* ---- the scan ---- */

enum { SC_PRE, SC_HDR, SC_BOL, SC_LINE };   /* before the first record; in a header; at a line start; in a line */

void galn_scan_init(galn_scan_t *s)
{
	memset(s, 0, sizeof(*s));
	s->st = SC_PRE;
}

void galn_scan_free(galn_scan_t *s)
{
	free(s->start);
	free(s->bases);
	galn_scan_init(s);
}

static int sc_open(galn_scan_t *s, int64_t at)
{
	if (s->n == s->m) {
		int64_t m = s->m ? s->m * 2 : 1024, *a, *b;
		if (!(a = (int64_t*)realloc(s->start, m * sizeof(int64_t)))) return -1;
		s->start = a;
		if (!(b = (int64_t*)realloc(s->bases, m * sizeof(int64_t)))) return -1;
		s->bases = b;
		s->m = m;
	}
	s->start[s->n] = at;
	s->bases[s->n] = 0;
	++s->n;
	s->st = SC_HDR;
	s->hdr_len = 0;
	s->any = 0;
	return 0;
}

/* the end of a sequence line of line_len >= 1 bytes, at a '\n' or at the end of the input (cr_dropped(), fasta_pac.c) */
static void sc_line_end(galn_scan_t *s, int eof)
{
	int64_t b = s->line_len;
	if (s->last_cr && (b >= 2 || (!eof && s->any))) --b;
	s->bases[s->n - 1] += b;
	s->any = 1;
}

int galn_scan_feed(galn_scan_t *s, const void *buf, size_t len)
{
	const uint8_t *b = (const uint8_t*)buf;
	size_t i = 0;
	while (i < len) {
		switch (s->st) {
		case SC_PRE: {
			size_t j = i;
			while (j < len && b[j] != '>' && b[j] != '@') ++j;
			if (j == len) { i = len; break; }
			if (sc_open(s, s->bytes + (int64_t)j) < 0) return -1;
			i = j + 1;
			break;
		}
		case SC_HDR: {
			const uint8_t *nl = (const uint8_t*)memchr(b + i, '\n', len - i);
			if (!nl) { s->hdr_len += (int64_t)(len - i); i = len; }
			else { s->hdr_len += (int64_t)(nl - (b + i)) + 1; i = (size_t)(nl - b) + 1; s->st = SC_BOL; }
			break;
		}
		case SC_BOL:
			if (b[i] == '>' || b[i] == '@') {
				if (sc_open(s, s->bytes + (int64_t)i) < 0) return -1;
				++i;
			} else if (b[i] == '\n') ++i;
			else {
				if (b[i] == '+') s->fastq = 1;
				s->st = SC_LINE; s->line_len = 0; s->last_cr = 0;
			}
			break;
		case SC_LINE: {
			const uint8_t *nl = (const uint8_t*)memchr(b + i, '\n', len - i);
			size_t e = nl ? (size_t)(nl - b) : len;
			if (e > i) { s->line_len += (int64_t)(e - i); s->last_cr = b[e - 1] == '\r'; }
			if (nl) { sc_line_end(s, 0); s->st = SC_BOL; i = e + 1; }
			else i = len;
			break;
		}
		}
	}
	s->bytes += (int64_t)len;
	return 0;
}

void galn_scan_end(galn_scan_t *s)
{
	if (s->st == SC_HDR && s->hdr_len == 0) --s->n;   /* the input ends at the '>': no record */
	else if (s->st == SC_LINE) sc_line_end(s, 1);
	s->st = SC_PRE;
}

/* ---- galn_scan_fasta(): the same scan on all threads ----
 * The file is read in windows with parallel pread (as fasta_pac.c reads it). In each window galn_scan_feed() takes
 * the bytes up to the first line start inside a record (normally the rest of the line the last window ended in)
 * and the bytes after the last '\n'. The whole lines between are cut into pieces at line starts, scanned on all
 * threads (sc_piece) and merged in order into the state of galn_scan_feed() (sc_merge). */

typedef struct {
	int64_t a, e;           /* bytes [a, e) of the window: whole lines, the first starting at a */
	int64_t cont;           /* bases of the lines before the first record start (the record open before the piece) */
	int cont_any, cont_cr;  /* there is such a line; the first of them is "\r" (one base, or none if the record has a line already) */
	int any, fastq;         /* the last record of the piece has a sequence line; a line starts with '+' */
	int64_t n, m, *start, *bases;   /* the records that start in the piece (start: offset in the window) */
} sc_piece_t;

static int sc_piece(const uint8_t *b, sc_piece_t *P)
{
	int64_t p = P->a;
	int any = 0;
	while (p < P->e) {
		const uint8_t *nl = (const uint8_t*)memchr(b + p, '\n', P->e - p);   /* never NULL: b[e - 1] is '\n' */
		const int64_t e = nl - b, len = e - p;
		if (len > 0 && (b[p] == '>' || b[p] == '@')) {   /* a record start; its header is the rest of the line */
			if (P->n == P->m) {
				int64_t m = P->m ? P->m * 2 : 256, *x, *y;
				if (!(x = (int64_t*)realloc(P->start, m * sizeof(int64_t)))) return -1;
				P->start = x;
				if (!(y = (int64_t*)realloc(P->bases, m * sizeof(int64_t)))) return -1;
				P->bases = y;
				P->m = m;
			}
			P->start[P->n] = p;
			P->bases[P->n++] = 0;
			any = 0;
		} else if (len > 0) {                            /* a sequence line, as sc_line_end() */
			int64_t nb = len;
			if (b[p] == '+') P->fastq = 1;
			if (b[e - 1] == '\r') {
				if (len >= 2 || any) --nb;
				else if (P->n == 0) P->cont_cr = 1;      /* "\r": depends on the lines before the piece */
			}
			if (P->n == 0) { P->cont += nb; P->cont_any = 1; }
			else P->bases[P->n - 1] += nb;
			any = 1;
		}
		p = e + 1;
	}
	P->any = any;
	return 0;
}

/* Piece P after the bytes already fed to s (s is at a line start inside a record, SC_BOL); off: file offset of the window */
static int sc_merge(galn_scan_t *s, const sc_piece_t *P, int64_t off)
{
	if (P->cont_any) {
		s->bases[s->n - 1] += P->cont - (P->cont_cr && s->any ? 1 : 0);
		s->any = 1;
	}
	for (int64_t i = 0; i < P->n; ++i) {
		if (sc_open(s, off + P->start[i]) < 0) return -1;
		s->bases[s->n - 1] = P->bases[i];
	}
	if (P->n > 0) s->any = P->any;
	s->fastq |= P->fastq;
	s->st = SC_BOL;
	return 0;
}

/* Bytes [a, e) of window b (whole lines; s at SC_BOL at a) on all threads */
static int sc_lines(galn_scan_t *s, const uint8_t *b, int64_t a, int64_t e, int64_t off, sc_piece_t *P, int np)
{
	int bad = 0;
	for (int t = 0; t < np; ++t) {
		int64_t x = a + (e - a) * t / np;
		free(P[t].start); free(P[t].bases);
		memset(&P[t], 0, sizeof(P[t]));
		if (t > 0 && x > a) x = (const uint8_t*)memchr(b + x - 1, '\n', e - (x - 1)) - b + 1;   /* the next line start */
		P[t].a = t == 0 ? a : (x > P[t - 1].a ? x : P[t - 1].a);
		if (t > 0) P[t - 1].e = P[t].a;
	}
	P[np - 1].e = e;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
#endif
	for (int t = 0; t < np; ++t)
		if (sc_piece(b, &P[t]) < 0) bad = 1;
	if (bad) return -1;
	for (int t = 0; t < np; ++t)
		if (sc_merge(s, &P[t], off) < 0) return -1;
	s->bytes += e - a;
	return 0;
}

/* bytes [off, off + len) of fd into b, in parallel; 0 or -1 */
static int sc_pread(int fd, uint8_t *b, int64_t off, int64_t len)
{
	const int64_t chunk = 16 << 20;
	int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
#endif
	for (int64_t o = 0; o < len; o += chunk) {
		int64_t p = o, e = o + chunk < len ? o + chunk : len;
		while (p < e) {
			ssize_t r = pread(fd, b + p, e - p, off + p);
			if (r < 0 && errno == EINTR) continue;
			if (r <= 0) { bad = 1; break; }
			p += r;
		}
	}
	return bad ? -1 : 0;
}

int galn_scan_fasta(const char *fn, galn_scan_t *s, char *err)
{
	const int nt = omp_threads();
	int fd = open(fn, O_RDONLY), np = 4 * nt;
	uint8_t *buf, m[2];
	int64_t size, W, off, len;
	struct stat st;
	sc_piece_t *P;
	galn_scan_init(s);
	if (fd < 0) return fail(err, "cannot open %s: %s", fn, strerror(errno));
	if (fstat(fd, &st) != 0) { fail(err, "cannot stat %s: %s", fn, strerror(errno)); close(fd); return -1; }
	if (S_ISREG(st.st_mode) && st.st_size >= 2 && pread(fd, m, 2, 0) == 2 && m[0] == 0x1f && m[1] == 0x8b) {
		close(fd);
		return fail(err, "%s is gzip-compressed: the scan needs the plain FASTA", fn);
	}
#ifdef POSIX_FADV_SEQUENTIAL
	posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
	if (!S_ISREG(st.st_mode) || getenv("GALN_SCAN_SERIAL")) {   /* one thread, read() */
		const size_t bs = (size_t)64 << 20;
		if (!(buf = (uint8_t*)malloc(bs))) { close(fd); return fail(err, "out of memory"); }
		for (;;) {
			ssize_t r = read(fd, buf, bs);
			if (r < 0 && errno == EINTR) continue;
			if (r < 0) { fail(err, "cannot read %s: %s", fn, strerror(errno)); free(buf); close(fd); galn_scan_free(s); return -1; }
			if (r == 0) break;
			if (galn_scan_feed(s, buf, (size_t)r) < 0) { fail(err, "out of memory"); free(buf); close(fd); galn_scan_free(s); return -1; }
		}
		free(buf);
		close(fd);
		galn_scan_end(s);
		return 0;
	}
	size = st.st_size;
	W = (int64_t)nt << 26;   /* 64 MiB per thread, 64 MiB to 4 GiB */
	if (W > (int64_t)4 << 30) W = (int64_t)4 << 30;
	if (getenv("GALN_SCAN_WINDOW") && atoll(getenv("GALN_SCAN_WINDOW")) > 0) W = atoll(getenv("GALN_SCAN_WINDOW"));   /* testing */
	if (W > size) W = size > 0 ? size : 1;
	buf = (uint8_t*)malloc(W);
	P = (sc_piece_t*)calloc(np, sizeof(sc_piece_t));
	if (!buf || !P) { free(buf); free(P); close(fd); return fail(err, "out of memory"); }
	for (off = 0; off < size; off += len) {
		int64_t a = 0, e;
		const uint8_t *nl;
		len = size - off < W ? size - off : W;
		if (sc_pread(fd, buf, off, len) < 0) { fail(err, "cannot read %s: %s", fn, errno ? strerror(errno) : "short read"); goto fail; }
		while (a < len && s->st != SC_BOL) {   /* to the first line start inside a record */
			int64_t j = (nl = (const uint8_t*)memchr(buf + a, '\n', len - a)) ? nl - buf + 1 : len;
			if (galn_scan_feed(s, buf + a, j - a) < 0) goto oom;
			a = j;
		}
		e = a < len && (nl = (const uint8_t*)memrchr(buf + a, '\n', len - a)) ? nl - buf + 1 : a;
		if (e > a && sc_lines(s, buf, a, e, off, P, np) < 0) goto oom;
		if (e < len && galn_scan_feed(s, buf + e, len - e) < 0) goto oom;   /* the line the window ends in */
	}
	galn_scan_end(s);
	for (int t = 0; t < np; ++t) { free(P[t].start); free(P[t].bases); }
	free(P); free(buf);
	close(fd);
	return 0;
oom:
	fail(err, "out of memory");
fail:
	for (int t = 0; t < np; ++t) { free(P[t].start); free(P[t].bases); }
	free(P); free(buf);
	close(fd);
	galn_scan_free(s);
	return -1;
}

/* ---- the split ---- */

/* the first r in [lo, hi) with cum[r] >= x, or hi */
static int64_t lower_bound(const int64_t *cum, int64_t lo, int64_t hi, int64_t x)
{
	while (lo < hi) {
		int64_t mid = lo + (hi - lo) / 2;
		if (cum[mid] < x) lo = mid + 1; else hi = mid;
	}
	return lo;
}

int galn_plan_split(const galn_scan_t *s, int64_t part_size, galn_plan_t *p, char *err)
{
	const int64_t n = s->n;
	int64_t *cum, *cut, L, k, nc = 0, last = 0;
	memset(p, 0, sizeof(*p));
	if (part_size < 1) return fail(err, "the part size must be at least 1 base");
	if (s->fastq) return fail(err, "FASTQ input (a line starts with '+'): a multi-part index needs a FASTA file");
	if (n <= 0) return fail(err, "no sequences in the input");
	if (!(cum = (int64_t*)malloc((n + 1) * sizeof(int64_t)))) return fail(err, "out of memory");
	cum[0] = 0;
	for (int64_t i = 0; i < n; ++i) cum[i + 1] = cum[i] + s->bases[i];
	L = cum[n];
	if (L <= 0) { free(cum); return fail(err, "the input has no bases"); }
	k = L / part_size + (L % part_size != 0);
	if (k > GALN_MAX_PARTS) { free(cum); return fail(err, "%" PRId64 " parts of %" PRId64 " bases: more than %d; use a larger part size", k, part_size, GALN_MAX_PARTS); }
	if (!(cut = (int64_t*)malloc((k + 1) * sizeof(int64_t)))) { free(cum); return fail(err, "out of memory"); }
	for (int64_t j = 1; j < k; ++j) {
		/* the record start r in [1, n-1] whose cum[r] is nearest to j * L / k; the smaller r on a tie */
		const __int128 t = (__int128)j * L;
		const int64_t x = (int64_t)((t + k - 1) / k);   /* cum[r] * k >= t  <=>  cum[r] >= ceil(t / k) */
		int64_t hi = lower_bound(cum, 1, n, x), best = -1;
		__int128 db = 0;
		if (hi <= n - 1) { best = hi; db = (__int128)cum[hi] * k - t; }
		if (hi - 1 >= 1) {
			int64_t lo = lower_bound(cum, 1, n, cum[hi - 1]);
			__int128 dl = t - (__int128)cum[lo] * k;
			if (best < 0 || dl <= db) best = lo;
		}
		if (best < 0 || cum[best] == 0 || cum[best] == L || best <= last) continue;
		cut[nc++] = best;
		last = best;
	}
	p->format = GALN_PLAN_FORMAT;
	snprintf(p->version, sizeof(p->version), "%s", GALN_VERSION);
	p->part_size = part_size;
	p->input_bytes = s->bytes;
	p->l_pac = L;
	p->n_seqs = n;
	p->n_parts = (int)(nc + 1);
	if (!(p->part = (galn_part_t*)calloc(p->n_parts, sizeof(galn_part_t)))) { free(cum); free(cut); return fail(err, "out of memory"); }
	for (int64_t j = 0; j <= nc; ++j) {
		galn_part_t *q = &p->part[j];
		int64_t r0 = j == 0 ? 0 : cut[j - 1], r1 = j == nc ? n : cut[j];
		q->byte_start = j == 0 ? 0 : s->start[r0];
		q->byte_end = j == nc ? s->bytes : s->start[r1];
		q->first_rid = r0;
		q->n_seqs = r1 - r0;
		q->l_pac = cum[r1] - cum[r0];
		q->base_offset = cum[r0];
	}
	free(cum);
	free(cut);
	return 0;
}

int galn_file_identity(const char *fn, char **abs, int64_t *bytes, int64_t *mtime, char *err)
{
	struct stat st;
	*abs = NULL;
	if (stat(fn, &st) != 0) return fail(err, "cannot stat %s: %s", fn, strerror(errno));
	if (!(*abs = realpath(fn, NULL))) return fail(err, "cannot resolve the path of %s: %s", fn, strerror(errno));
	*bytes = (int64_t)st.st_size;
	*mtime = (int64_t)st.st_mtime;
	return 0;
}

/* ---- plan text ---- */

static const char *PART_HEADER = "#part\tbyte_start\tbyte_end\tfirst_rid\tn_seqs\tl_pac\tbase_offset";

static int bad_field(const char *s) { return !s || !*s || strpbrk(s, "\t\n\r") != NULL; }

char *galn_plan_format(const galn_plan_t *p, size_t *len)
{
	char *buf = NULL;
	size_t n = 0;
	FILE *f;
	if (bad_field(p->input) || bad_field(p->version) || p->n_parts < 1 || !p->part) return NULL;
	if (!(f = open_memstream(&buf, &n))) return NULL;
	fprintf(f, "@galn_plan\t%d\n@version\t%s\n@part_size\t%" PRId64 "\n@input\t%s\t%" PRId64 "\t%" PRId64 "\n"
			"@total\t%" PRId64 "\t%" PRId64 "\t%d\n%s\n",
			p->format, p->version, p->part_size, p->input, p->input_bytes, p->input_mtime,
			p->l_pac, p->n_seqs, p->n_parts, PART_HEADER);
	for (int j = 0; j < p->n_parts; ++j) {
		const galn_part_t *q = &p->part[j];
		fprintf(f, "%d\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\n",
				j, q->byte_start, q->byte_end, q->first_rid, q->n_seqs, q->l_pac, q->base_offset);
	}
	if (fclose(f) != 0) { free(buf); return NULL; }
	*len = n;
	return buf;
}

/* A decimal number of the whole field [s, e); a '-' only with neg */
static int num(const char *s, const char *e, int neg, int64_t *v)
{
	int minus = 0;
	uint64_t x = 0;
	if (neg && s < e && *s == '-') { minus = 1; ++s; }
	if (s == e) return -1;
	for (; s < e; ++s) {
		if (*s < '0' || *s > '9' || x > ((uint64_t)INT64_MAX - (uint64_t)(*s - '0')) / 10) return -1;
		x = x * 10 + (uint64_t)(*s - '0');
	}
	*v = minus ? -(int64_t)x : (int64_t)x;
	return 0;
}

/* Split line [s, e) at tabs into at most 8 fields; returns the number of fields */
static int fields(const char *s, const char *e, const char **f, const char **fe)
{
	int n = 0;
	for (;;) {
		const char *t = (const char*)memchr(s, '\t', e - s);
		if (n == 8) return 9;
		f[n] = s; fe[n] = t ? t : e; ++n;
		if (!t) return n;
		s = t + 1;
	}
}

static int is_word(const char *s, const char *e, const char *w)
{
	size_t l = strlen(w);
	return (size_t)(e - s) == l && !memcmp(s, w, l);
}

/* the checks of a plan read or about to be written */
static int plan_check(const galn_plan_t *p, char *err)
{
	int64_t rid = 0, off = 0;
	if (p->format != GALN_PLAN_FORMAT) return fail(err, "plan format %d (this galn reads format %d)", p->format, GALN_PLAN_FORMAT);
	if (p->part_size < 1) return fail(err, "part size %" PRId64 " is not positive", p->part_size);
	if (bad_field(p->input) || p->input[0] != '/') return fail(err, "the input path is not absolute");
	if (bad_field(p->version)) return fail(err, "bad @version");
	if (p->input_bytes < 0) return fail(err, "bad input size");
	if (p->n_parts < 1 || p->n_parts > GALN_MAX_PARTS) return fail(err, "bad number of parts %d", p->n_parts);
	for (int j = 0; j < p->n_parts; ++j) {
		const galn_part_t *q = &p->part[j];
		if (q->byte_start != (j == 0 ? 0 : p->part[j - 1].byte_end)) return fail(err, "part %d does not start where part %d ends", j, j - 1);
		if (q->byte_end <= q->byte_start) return fail(err, "part %d has no bytes", j);
		if (q->first_rid != rid) return fail(err, "part %d: first_rid %" PRId64 " is not %" PRId64, j, q->first_rid, rid);
		if (q->base_offset != off) return fail(err, "part %d: base_offset %" PRId64 " is not %" PRId64, j, q->base_offset, off);
		if (q->n_seqs < 1 || q->l_pac < 1) return fail(err, "part %d has no sequences or no bases", j);
		rid += q->n_seqs;
		off += q->l_pac;
	}
	if (p->part[p->n_parts - 1].byte_end != p->input_bytes) return fail(err, "the last part does not end at the input size");
	if (rid != p->n_seqs || off != p->l_pac) return fail(err, "the parts do not add up to @total");
	return 0;
}

int galn_plan_parse(const char *buf, size_t len, galn_plan_t *p, char *err)
{
	const char *s = buf, *e = buf + len, *f[9], *fe[9];
	int line = 0, nf, j = 0;
	int64_t v[7];
	memset(p, 0, sizeof(*p));
	if (len == 0 || buf[len - 1] != '\n') return fail(err, "the plan does not end with a newline (truncated?)");
	while (s < e) {
		const char *t = (const char*)memchr(s, '\n', e - s);   /* never NULL: buf ends with '\n' */
		++line;
		nf = fields(s, t, f, fe);
		if (line == 1) {
			if (nf != 2 || !is_word(f[0], fe[0], "@galn_plan") || num(f[1], fe[1], 0, &v[0]) || v[0] > 1000000) goto bad;
			p->format = (int)v[0];
			if (p->format != GALN_PLAN_FORMAT) { galn_plan_free(p); return fail(err, "plan format %d (this galn reads format %d)", (int)v[0], GALN_PLAN_FORMAT); }
		} else if (line == 2) {
			if (nf != 2 || !is_word(f[0], fe[0], "@version") || fe[1] == f[1] || (size_t)(fe[1] - f[1]) >= sizeof(p->version)) goto bad;
			memcpy(p->version, f[1], fe[1] - f[1]);
			p->version[fe[1] - f[1]] = 0;
		} else if (line == 3) {
			if (nf != 2 || !is_word(f[0], fe[0], "@part_size") || num(f[1], fe[1], 0, &p->part_size)) goto bad;
		} else if (line == 4) {
			if (nf != 4 || !is_word(f[0], fe[0], "@input") || fe[1] == f[1] || num(f[2], fe[2], 0, &p->input_bytes) || num(f[3], fe[3], 1, &p->input_mtime)) goto bad;
			if (!(p->input = (char*)malloc(fe[1] - f[1] + 1))) { galn_plan_free(p); return fail(err, "out of memory"); }
			memcpy(p->input, f[1], fe[1] - f[1]);
			p->input[fe[1] - f[1]] = 0;
		} else if (line == 5) {
			if (nf != 4 || !is_word(f[0], fe[0], "@total") || num(f[1], fe[1], 0, &p->l_pac) || num(f[2], fe[2], 0, &p->n_seqs) || num(f[3], fe[3], 0, &v[0])) goto bad;
			if (v[0] < 1 || v[0] > GALN_MAX_PARTS) goto bad;
			p->n_parts = (int)v[0];
			if (!(p->part = (galn_part_t*)calloc(p->n_parts, sizeof(galn_part_t)))) { galn_plan_free(p); return fail(err, "out of memory"); }
		} else if (line == 6) {
			if (!is_word(s, t, PART_HEADER)) goto bad;
		} else {
			if (j >= p->n_parts) { galn_plan_free(p); return fail(err, "line %d: more part lines than @total says (%d)", line, p->n_parts); }
			if (nf != 7) goto bad;
			for (int i = 0; i < 7; ++i) if (num(f[i], fe[i], 0, &v[i])) goto bad;
			if (v[0] != j) { galn_plan_free(p); return fail(err, "line %d: part %" PRId64 " where part %d was expected", line, v[0], j); }
			p->part[j].byte_start = v[1]; p->part[j].byte_end = v[2];
			p->part[j].first_rid = v[3]; p->part[j].n_seqs = v[4];
			p->part[j].l_pac = v[5]; p->part[j].base_offset = v[6];
			++j;
		}
		s = t + 1;
	}
	if (line < 6 || j != p->n_parts) { galn_plan_free(p); return fail(err, "the plan has %d of %d part lines (truncated?)", j, line < 5 ? 0 : p->n_parts); }
	if (plan_check(p, err) < 0) { galn_plan_free(p); return -1; }
	p->fp = galn_fnv1a64(GALN_FNV_INIT, buf, len);
	return 0;
bad:
	galn_plan_free(p);
	return fail(err, "line %d is not in the plan format", line);
}

int galn_plan_write(const char *prefix, galn_plan_t *p, char *err)
{
	size_t len;
	char *buf, *fn;
	galn_plan_t q;
	if (plan_check(p, err) < 0) return -1;
	if (!(buf = galn_plan_format(p, &len))) return fail(err, "the plan cannot be written (a tab or newline in the input path?)");
	if (galn_plan_parse(buf, len, &q, err) < 0) { free(buf); return -1; }   /* what is written must read back */
	galn_plan_free(&q);
	if (!(fn = cat2(prefix, ".plan"))) { free(buf); return fail(err, "out of memory"); }
	if (write_atomic(fn, buf, len, err) < 0) { free(buf); free(fn); return -1; }
	p->fp = galn_fnv1a64(GALN_FNV_INIT, buf, len);
	free(buf);
	free(fn);
	return 0;
}

int galn_plan_read(const char *fn, galn_plan_t *p, char *err)
{
	size_t len;
	char e2[GALN_ERRLEN];
	char *buf = slurp(fn, &len, err);
	memset(p, 0, sizeof(*p));
	if (!buf) return -1;
	if (galn_plan_parse(buf, len, p, e2) < 0) { free(buf); return fail(err, "%s: %s", fn, e2); }
	free(buf);
	return 0;
}

int galn_plan_matches(const galn_plan_t *p, const char *input_abs, int64_t bytes, int64_t mtime, int64_t part_size, char *err)
{
	if (p->format != GALN_PLAN_FORMAT) { fail(err, "plan format %d, not %d", p->format, GALN_PLAN_FORMAT); return 0; }
	if (strcmp(p->input, input_abs)) { fail(err, "it was made for the input %s, not %s", p->input, input_abs); return 0; }
	if (p->input_bytes != bytes) { fail(err, "the input had %" PRId64 " bytes, now %" PRId64, p->input_bytes, bytes); return 0; }
	if (p->input_mtime != mtime) { fail(err, "the input was modified after the plan was made (mtime %" PRId64 ", now %" PRId64 ")", p->input_mtime, mtime); return 0; }
	if (p->part_size != part_size) { fail(err, "it was made with part size %" PRId64 ", not %" PRId64, p->part_size, part_size); return 0; }
	return 1;
}

void galn_plan_free(galn_plan_t *p)
{
	free(p->input);
	free(p->part);
	p->input = NULL;
	p->part = NULL;
	p->n_parts = 0;
}

/* ---- .done markers ---- */

static const char *const part_ext[5] = { "pac", "ann", "amb", "bwt", "sa" };

void galn_part_file_sizes(int64_t l_pac, int64_t *pac, int64_t *bwt, int64_t *sa)
{
	const int64_t n = 2 * l_pac;
	*pac = l_pac / 4 + 2;
	*bwt = 40 + 4 * (8 * ((n + 127) / 128 + 1) + (n + 15) / 16);
	*sa = 56 + 8 * (n / 32);
}

static const char *base_name(const char *s)
{
	const char *b = strrchr(s, '/');
	return b ? b + 1 : s;
}

int galn_done_write(const char *part_prefix, char *err)
{
	char *buf = NULL, *fn;
	size_t n = 0;
	FILE *f = open_memstream(&buf, &n);
	int r;
	if (!f) return fail(err, "out of memory");
	for (int i = 0; i < 5; ++i) {
		struct stat st;
		char *x = (char*)malloc(strlen(part_prefix) + 8);
		sprintf(x, "%s.%s", part_prefix, part_ext[i]);
		if (stat(x, &st) != 0) { fail(err, "cannot stat %s: %s", x, strerror(errno)); free(x); fclose(f); free(buf); return -1; }
		fprintf(f, "%s\t%" PRId64 "\n", base_name(x), (int64_t)st.st_size);
		free(x);
	}
	fclose(f);
	fn = cat2(part_prefix, ".done");
	r = write_atomic(fn, buf, n, err);
	free(fn);
	free(buf);
	return r;
}

int galn_done_verify(const char *part_prefix, int64_t l_pac, char *err)
{
	char *fn = cat2(part_prefix, ".done"), *buf, *s, *e;
	size_t len;
	int64_t want[5] = { -1, -1, -1, -1, -1 };
	struct stat st;
	if (stat(fn, &st) != 0) { fail(err, "%s is missing (the part was not finished)", fn); free(fn); return -1; }
	if (!(buf = slurp(fn, &len, err))) { free(fn); return -1; }
	if (l_pac >= 0) galn_part_file_sizes(l_pac, &want[0], &want[3], &want[4]);
	s = buf; e = buf + len;
	for (int i = 0; i < 5; ++i) {
		char *t = s < e ? (char*)memchr(s, '\n', e - s) : NULL, *tab, *dot, *x;
		int64_t size;
		if (!t) goto bad;
		*t = 0;
		if (!(tab = strchr(s, '\t')) || num(tab + 1, t, 0, &size)) goto bad;
		*tab = 0;
		if (!(dot = strrchr(s, '.')) || strcmp(dot + 1, part_ext[i])) goto bad;
		x = (char*)malloc(strlen(part_prefix) + 8);
		sprintf(x, "%s.%s", part_prefix, part_ext[i]);
		if (stat(x, &st) != 0) { fail(err, "%s is missing", x); free(x); goto out; }
		if ((int64_t)st.st_size != size) { fail(err, "%s has %" PRId64 " bytes, %s says %" PRId64, x, (int64_t)st.st_size, fn, size); free(x); goto out; }
		if (want[i] >= 0 && size != want[i]) { fail(err, "%s has %" PRId64 " bytes, but %" PRId64 " bases need %" PRId64, x, size, l_pac, want[i]); free(x); goto out; }
		free(x);
		s = t + 1;
	}
	if (s != e) goto bad;
	free(buf);
	free(fn);
	return 0;
bad:
	fail(err, "%s is not a .done file of 5 lines \"name<TAB>size\" (.pac .ann .amb .bwt .sa)", fn);
out:
	free(buf);
	free(fn);
	return -1;
}

/* ---- the index kind ---- */

int galn_index_kind(const char *prefix, galn_plan_t *plan, char *err)
{
	struct stat st;
	galn_plan_t q;
	char *fn = cat2(prefix, ".plan"), e2[GALN_ERRLEN];
	if (!fn) { fail(err, "out of memory"); return -2; }
	if (stat(fn, &st) != 0) { free(fn); return 0; }   /* no plan: the 0.2.7 path */
	if (file_exists(prefix, ".bwt") || file_exists(prefix, ".64.bwt")) {
		fail(err, "both a single index (%s%s) and a multi-part plan (%s) exist for %s: remove the one that is not wanted",
			 prefix, file_exists(prefix, ".bwt") ? ".bwt" : ".64.bwt", fn, prefix);
		free(fn);
		return -1;
	}
	if (galn_plan_read(fn, &q, e2) < 0) {
		fail(err, "cannot use the multi-part index %s: %s", prefix, e2);
		free(fn);
		return -2;
	}
	free(fn);
	for (int j = 0; j < q.n_parts; ++j) {
		char *pp = galn_part_prefix(prefix, j, q.n_parts);
		if (galn_done_verify(pp, q.part[j].l_pac, e2) < 0) {
			fail(err, "part %d of %d (%s) of the multi-part index %s is not complete: %s. Run the same galn index command again to finish it",
				 j, q.n_parts, pp, prefix, e2);
			free(pp);
			galn_plan_free(&q);
			return -3;
		}
		for (int i = 0; i < 5; ++i) {   /* readable now, not only when the part's turn comes after the earlier parts were searched
		                                   (access(), not open(): the files are opened only when they are loaded) */
			char *x = (char*)malloc(strlen(pp) + 8);
			sprintf(x, "%s.%s", pp, part_ext[i]);
			if (access(x, R_OK) != 0) {
				fail(err, "part %d of %d (%s) of the multi-part index %s cannot be read: %s: %s", j, q.n_parts, pp, prefix, x, strerror(errno));
				free(x); free(pp);
				galn_plan_free(&q);
				return -3;
			}
			free(x);
		}
		free(pp);
	}
	if (plan) *plan = q; else galn_plan_free(&q);
	return 1;
}

/* ---- the .sai container ---- */

static void put32(uint8_t *b, uint32_t v) { for (int i = 0; i < 4; ++i) b[i] = (uint8_t)(v >> (8 * i)); }
static void put64(uint8_t *b, uint64_t v) { for (int i = 0; i < 8; ++i) b[i] = (uint8_t)(v >> (8 * i)); }
static uint32_t get32(const uint8_t *b) { uint32_t v = 0; for (int i = 3; i >= 0; --i) v = v << 8 | b[i]; return v; }
static uint64_t get64(const uint8_t *b) { uint64_t v = 0; for (int i = 7; i >= 0; --i) v = v << 8 | b[i]; return v; }

int galn_ctr_write_header(FILE *fp, uint32_t n_parts, uint64_t n_reads, uint64_t plan_fp)
{
	uint8_t h[GALN_CTR_HEADER_BYTES];
	memcpy(h, GALN_CTR_MAGIC, 4);
	put32(h + 4, GALN_CTR_VERSION);
	put32(h + 8, n_parts);
	put32(h + 12, 0);
	put64(h + 16, n_reads);
	put64(h + 24, plan_fp);
	return fwrite(h, 1, sizeof(h), fp) == sizeof(h) ? 0 : -1;
}

int galn_ctr_write_trailer(FILE *fp, uint32_t n_parts, const uint64_t *off, const uint64_t *len)
{
	uint8_t b[16];
	for (uint32_t j = 0; j < n_parts; ++j) {
		put64(b, off[j]);
		put64(b + 8, len[j]);
		if (fwrite(b, 1, 16, fp) != 16) return -1;
	}
	put64(b, n_parts);
	memcpy(b + 8, GALN_CTR_END_MAGIC, 4);
	return fwrite(b, 1, 12, fp) == 12 ? 0 : -1;
}

int galn_ctrw_open(galn_ctrw_t *w, FILE *fp, uint32_t n_parts, uint64_t n_reads, uint64_t plan_fp)
{
	memset(w, 0, sizeof(*w));
	w->fp = fp;
	w->n_parts = n_parts;
	w->off = (uint64_t*)calloc(n_parts ? n_parts : 1, sizeof(uint64_t));
	w->len = (uint64_t*)calloc(n_parts ? n_parts : 1, sizeof(uint64_t));
	if (!w->off || !w->len || n_parts < 1) return -1;
	if (galn_ctr_write_header(fp, n_parts, n_reads, plan_fp) < 0) return -1;
	w->pos = GALN_CTR_HEADER_BYTES;
	return 0;
}

int galn_ctrw_begin(galn_ctrw_t *w)
{
	if (w->in_section || w->cur >= w->n_parts) return -1;
	w->off[w->cur] = w->pos;
	w->in_section = 1;
	return 0;
}

int galn_ctrw_write(galn_ctrw_t *w, const void *buf, size_t n)
{
	if (n && fwrite(buf, 1, n, w->fp) != n) return -1;
	w->pos += n;
	return 0;
}

void galn_ctrw_add(galn_ctrw_t *w, uint64_t n) { w->pos += n; }

int galn_ctrw_end(galn_ctrw_t *w)
{
	if (!w->in_section) return -1;
	w->len[w->cur] = w->pos - w->off[w->cur];
	++w->cur;
	w->in_section = 0;
	return 0;
}

int galn_ctrw_close(galn_ctrw_t *w)
{
	int r = -1;
	if (!w->in_section && w->cur == w->n_parts && galn_ctr_write_trailer(w->fp, w->n_parts, w->off, w->len) == 0 && fflush(w->fp) == 0) r = 0;
	free(w->off);
	free(w->len);
	w->off = w->len = NULL;
	return r;
}

int galn_sai_kind(const char *fn, char *err)
{
	FILE *fp = fopen(fn, "rb");
	char m[4];
	size_t r;
	if (!fp) return fail(err, "cannot open %s: %s", fn, strerror(errno));
	r = fread(m, 1, 4, fp);
	fclose(fp);
	if (r == 4 && !memcmp(m, GALN_CTR_MAGIC, 4)) return 1;
	if (r == 4 && !memcmp(m, SAI_MAGIC_STR, 4)) return 0;
	return fail(err, "%s is neither a .sai file nor a multi-part .sai container", fn);
}

static int read_at(int fd, void *b, size_t n, uint64_t off)
{
	size_t d = 0;
	while (d < n) {
		ssize_t r = pread(fd, (uint8_t*)b + d, n - d, (off_t)(off + d));
		if (r < 0 && errno == EINTR) continue;
		if (r <= 0) return -1;
		d += (size_t)r;
	}
	return 0;
}

int galn_ctr_read(const char *fn, const galn_plan_t *plan, galn_ctr_t *c, char *err)
{
	uint8_t h[GALN_CTR_HEADER_BYTES], t[16], s[GALN_SAI_HEADER_BYTES];
	struct stat st;
	uint64_t tb, end;
	int fd = open(fn, O_RDONLY);
	memset(c, 0, sizeof(*c));
	if (fd < 0) return fail(err, "cannot open %s: %s", fn, strerror(errno));
	if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { close(fd); return fail(err, "%s: a multi-part .sai must be a regular file (not a pipe)", fn); }
	c->bytes = (uint64_t)st.st_size;
	if (c->bytes < 4 || read_at(fd, h, 4, 0) < 0) { close(fd); return fail(err, "%s is too short for a .sai file", fn); }
	if (!memcmp(h, SAI_MAGIC_STR, 4)) { close(fd); return fail(err, "%s is a plain .sai (of a single index), not the .sai of a multi-part index", fn); }
	if (memcmp(h, GALN_CTR_MAGIC, 4)) { close(fd); return fail(err, "%s is not a multi-part .sai (no GSA magic)", fn); }
	if (c->bytes < GALN_CTR_HEADER_BYTES + 12 || read_at(fd, h, sizeof(h), 0) < 0) { close(fd); return fail(err, "%s is truncated", fn); }
	c->version = get32(h + 4);
	c->n_parts = get32(h + 8);
	c->n_reads = get64(h + 16);
	c->plan_fp = get64(h + 24);
	if (c->version != GALN_CTR_VERSION) { close(fd); return fail(err, "%s: container version %u (this galn reads %d)", fn, c->version, GALN_CTR_VERSION); }
	if (get32(h + 12) != 0 || c->n_parts < 1 || c->n_parts > GALN_MAX_PARTS) { close(fd); return fail(err, "%s: bad container header", fn); }
	if (read_at(fd, t, 12, c->bytes - 12) < 0 || memcmp(t + 8, GALN_CTR_END_MAGIC, 4)) {
		close(fd);
		return fail(err, "%s has no container trailer: it is truncated (did galn aln finish?)", fn);
	}
	if (get64(t) != c->n_parts) { close(fd); return fail(err, "%s: the trailer has %" PRIu64 " parts, the header %u", fn, get64(t), c->n_parts); }
	tb = galn_ctr_trailer_bytes(c->n_parts);
	if (c->bytes < GALN_CTR_HEADER_BYTES + tb) { close(fd); return fail(err, "%s is truncated", fn); }
	c->off = (uint64_t*)malloc(c->n_parts * sizeof(uint64_t));
	c->len = (uint64_t*)malloc(c->n_parts * sizeof(uint64_t));
	c->opt = (sai_gap_opt_t*)malloc(c->n_parts * sizeof(sai_gap_opt_t));
	if (!c->off || !c->len || !c->opt) { close(fd); galn_ctr_free(c); return fail(err, "out of memory"); }
	end = GALN_CTR_HEADER_BYTES;
	for (uint32_t j = 0; j < c->n_parts; ++j) {
		if (read_at(fd, t, 16, c->bytes - tb + 16 * (uint64_t)j) < 0) { close(fd); galn_ctr_free(c); return fail(err, "%s: cannot read the trailer", fn); }
		c->off[j] = get64(t);
		c->len[j] = get64(t + 8);
		if (c->off[j] != end || c->len[j] < GALN_SAI_HEADER_BYTES || c->len[j] > c->bytes - tb - end) {
			close(fd); galn_ctr_free(c);
			return fail(err, "%s: section %u is not where the sections before it end, or is too long or too short", fn, j);
		}
		end += c->len[j];
		if (read_at(fd, s, sizeof(s), c->off[j]) < 0 || memcmp(s, SAI_MAGIC_STR, 4)) {
			close(fd); galn_ctr_free(c);
			return fail(err, "%s: section %u is not a .sai", fn, j);
		}
		memcpy(&c->opt[j], s + 4, sizeof(sai_gap_opt_t));
	}
	close(fd);
	if (end != c->bytes - tb) { galn_ctr_free(c); return fail(err, "%s: the sections do not end at the trailer", fn); }
	if (plan && c->n_parts != (uint32_t)plan->n_parts) {
		uint32_t np = c->n_parts;
		galn_ctr_free(c);
		return fail(err, "%s has %u parts, the index %d: it was made for another index", fn, np, plan->n_parts);
	}
	if (plan && c->plan_fp != plan->fp) {
		galn_ctr_free(c);
		return fail(err, "%s was made for another index (or an index built again): its plan fingerprint is not that of this index's plan", fn);
	}
	return 0;
}

int galn_ctr_same_opts(const galn_ctr_t *c, char *err)
{
	for (uint32_t j = 1; j < c->n_parts; ++j) {
		sai_gap_opt_t a = c->opt[0], b = c->opt[j];
		a.n_threads = b.n_threads = 0;
		if (memcmp(&a, &b, sizeof(a))) return fail(err, "section %u was made with other galn aln options than section 0", j);
	}
	return 0;
}

int galn_ctr_verify_sections(const char *fn, const galn_ctr_t *c, char *err)
{
	const size_t bs = 1 << 20;
	uint8_t *b = (uint8_t*)malloc(bs);
	int fd = open(fn, O_RDONLY);
	if (!b || fd < 0) { free(b); if (fd >= 0) close(fd); return fail(err, "cannot open %s", fn); }
	for (uint32_t j = 0; j < c->n_parts; ++j) {
		/* walk the read blocks: skip = record bytes still to pass; hdr = bytes of the next int32 n_aln gathered */
		uint64_t pos = c->off[j] + GALN_SAI_HEADER_BYTES, end = c->off[j] + c->len[j], reads = 0, skip = 0;
		uint8_t nb[4];
		int hdr = 0;
		while (pos < end) {
			size_t n = end - pos < bs ? (size_t)(end - pos) : bs, i = 0;
			if (read_at(fd, b, n, pos) < 0) { free(b); close(fd); return fail(err, "%s: cannot read section %u", fn, j); }
			while (i < n) {
				if (skip) {
					uint64_t d = skip < n - i ? skip : n - i;
					skip -= d; i += d;
					continue;
				}
				nb[hdr++] = b[i++];
				if (hdr == 4) {
					int32_t na = (int32_t)get32(nb);
					hdr = 0;
					if (na < 0) { free(b); close(fd); return fail(err, "%s: section %u, read %" PRIu64 ": negative n_aln", fn, j, reads); }
					skip = 24 * (uint64_t)na;
					++reads;
				}
			}
			pos += n;
		}
		if (hdr || skip) { free(b); close(fd); return fail(err, "%s: section %u ends inside a read", fn, j); }
		if (reads != c->n_reads) { free(b); close(fd); return fail(err, "%s: section %u has %" PRIu64 " reads, the header says %" PRIu64, fn, j, reads, c->n_reads); }
	}
	free(b);
	close(fd);
	return 0;
}

FILE *galn_ctr_open_section(const char *fn, const galn_ctr_t *c, uint32_t j, char *err)
{
	FILE *fp;
	if (j >= c->n_parts) { fail(err, "no section %u in %s", j, fn); return NULL; }
	if (!(fp = fopen(fn, "rb"))) { fail(err, "cannot open %s: %s", fn, strerror(errno)); return NULL; }
	if (fseeko(fp, (off_t)c->off[j], SEEK_SET) != 0) { fclose(fp); fail(err, "cannot seek in %s", fn); return NULL; }
	return fp;
}

void galn_ctr_free(galn_ctr_t *c)
{
	free(c->off);
	free(c->len);
	free(c->opt);
	c->off = c->len = NULL;
	c->opt = NULL;
}
