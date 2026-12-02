#define _GNU_SOURCE
#include "host_io.h"
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <errno.h>
#include <string.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <dirent.h>
#include <pthread.h>

/* Standard BWA nucleotide table: A/a=0 C/c=1 G/g=2 T/t=3, everything else 4 ('-'=5). */
static const unsigned char nt4[256] = {
    4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4,
    4,4,4,4, 4,4,4,4, 4,4,4,4, 4,5,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4,
    4,0,4,1, 4,4,4,2, 4,4,4,4, 4,4,4,4, 4,4,4,4, 3,4,4,4, 4,4,4,4, 4,4,4,4,
    4,0,4,1, 4,4,4,2, 4,4,4,4, 4,4,4,4, 4,4,4,4, 3,4,4,4, 4,4,4,4, 4,4,4,4,
    4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4,
    4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4,
    4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4,
    4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4
};

/* Load the .bwt into a 2 MB-aligned buffer (huge pages where available, so a
 * 64-byte occ block never straddles cache lines), reading in parallel chunks. */
uint32_t *load_bwt(const char *fn, bwtgpu_meta_t *m)
{
    int fd = open(fn, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "[load_bwt] cannot open %s\n", fn); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    uint64_t fsize = (uint64_t)st.st_size;
    /* header = 5 * sizeof(uint64_t) = primary + L2[1..4] */
    uint64_t hdr[5];
    if (fsize < sizeof(hdr) || pread(fd, hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        fprintf(stderr, "[load_bwt] short read on %s\n", fn); close(fd); return NULL;
    }
    m->primary = hdr[0];
    m->L2[0] = 0;
    memcpy(m->L2 + 1, hdr + 1, 4 * sizeof(uint64_t));
    m->seq_len = m->L2[4];
    m->bwt_size = (fsize - sizeof(hdr)) >> 2;

    size_t bytes = (size_t)m->bwt_size * 4, align = (size_t)2 << 20;
    size_t alloc = (bytes + align - 1) / align * align;
    void *mem = NULL;
    if (posix_memalign(&mem, align, alloc ? alloc : align) != 0) {
        fprintf(stderr, "[load_bwt] out of memory: %s needs %.2f GB\n", fn, alloc / 1e9); close(fd); return NULL;
    }
#ifdef MADV_HUGEPAGE
    madvise(mem, alloc, MADV_HUGEPAGE);
#endif
    const size_t chunk = (size_t)64 << 20;
    long nchunk = (long)((bytes + chunk - 1) / chunk);
    int ok = 1, nthr = 16;
    const char *env = getenv("BWAGPU_LOAD_THREADS");
    if (env && atoi(env) > 0) nthr = atoi(env);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
    for (long c = 0; c < nchunk; ++c) {
        size_t off = (size_t)c * chunk, len = bytes - off < chunk? bytes - off : chunk, done = 0;
        while (done < len) {
            ssize_t r = pread(fd, (char*)mem + off + done, len - done, (off_t)(sizeof(hdr) + off + done));
            if (r <= 0) { ok = 0; break; }
            done += (size_t)r;
        }
    }
    /* the page-cache copy of the .bwt is kept for the next program on the same index (galn samse, bwa, another run);
     * galn aln counts it as free memory (host_mem_avail), and the kernel gives it back when memory runs short.
     * GALN_DROP_BWT_CACHE=1 drops it (all of the file's cached pages, also those other programs cached). */
    const char *drop = getenv("GALN_DROP_BWT_CACHE");
    if (drop && atoi(drop) > 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    if (!ok) { fprintf(stderr, "[load_bwt] short read on %s\n", fn); free(mem); return NULL; }
    return (uint32_t*)mem;
}

void drop_page_cache(const char *fn)
{
    int fd = open(fn, O_RDONLY);
    if (fd < 0) return;
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
}

/* ---- FASTQ input: a decompression thread fills a ring of chunks, bwa's kseq parser reads them ---- */
#define IN_CHUNK (4 << 20)
#define IN_NCHUNK 16
typedef struct {
    gzFile fp;
    char *buf[IN_NCHUNK];
    int len[IN_NCHUNK];        /* 0: end of input */
    long head, tail;           /* chunks filled, chunks released by the parser */
    int failed, stop;          /* failed: 1 decompression error, 2 truncated input */
    pthread_mutex_t mu;
    pthread_cond_t cv;
    char *cur;                 /* parser side: chunk being read */
    int cur_len, cur_pos, eof;
} instream_t;

static void *inflate_main(void *arg)
{
    instream_t *s = (instream_t*)arg;
    for (;;) {
        pthread_mutex_lock(&s->mu);
        while (s->head - s->tail == IN_NCHUNK && !s->stop) pthread_cond_wait(&s->cv, &s->mu);
        int k = (int)(s->head % IN_NCHUNK), stop = s->stop;
        pthread_mutex_unlock(&s->mu);
        if (stop) break;
        int r = gzread(s->fp, s->buf[k], IN_CHUNK), fail = r < 0? 1 : 0;
        if (r == 0) {   /* the end: a truncated gzip stream shows here (gzclose would return Z_BUF_ERROR) */
            int e = Z_OK;
            gzerror(s->fp, &e);
            if (e != Z_OK && e != Z_STREAM_END) fail = 2;
        }
        pthread_mutex_lock(&s->mu);
        if (fail) { if (!s->failed) s->failed = fail; r = 0; }   /* a decompression error is not taken for EOF */
        s->len[k] = r; ++s->head;
        pthread_cond_signal(&s->cv);
        pthread_mutex_unlock(&s->mu);
        if (r == 0) break;
    }
    return NULL;
}

/* kseq's read function: copies from the current chunk; returns 0 only at the end of input */
static int in_read(instream_t *s, void *dst, int n)
{
    if (s->cur_pos == s->cur_len) {
        if (s->eof) return 0;
        pthread_mutex_lock(&s->mu);
        if (s->cur) { ++s->tail; pthread_cond_signal(&s->cv); }
        while (s->head == s->tail) pthread_cond_wait(&s->cv, &s->mu);
        int k = (int)(s->tail % IN_NCHUNK);
        s->cur = s->buf[k]; s->cur_len = s->len[k]; s->cur_pos = 0;
        pthread_mutex_unlock(&s->mu);
        if (s->cur_len == 0) { s->eof = 1; return 0; }
    }
    int m = s->cur_len - s->cur_pos < n ? s->cur_len - s->cur_pos : n;
    memcpy(dst, s->cur + s->cur_pos, m);
    s->cur_pos += m;
    return m;
}
#include "kseq.h"
KSEQ_INIT(instream_t*, in_read)

/* Read names and queries live in large blocks, one chain per batch (freed with the block that holds the batch). */
#define ARENA_BLOCK ((size_t)16 << 20)
typedef struct arena_blk { struct arena_blk *next; size_t used, cap; char data[]; } arena_blk;
static void *arena_alloc(arena_blk **a, size_t n)
{
    if (!*a || (*a)->cap - (*a)->used < n) {
        size_t cap = n > ARENA_BLOCK ? n : ARENA_BLOCK;
        arena_blk *b = (arena_blk*)malloc(sizeof(arena_blk) + cap);
        if (!b) return NULL;
        b->next = *a; b->used = 0; b->cap = cap; *a = b;
    }
    void *p = (*a)->data + (*a)->used;
    (*a)->used += n;
    return p;
}
static void arena_free(arena_blk *a)
{
    while (a) { arena_blk *b = a; a = b->next; free(b); }
}

/* 64-bit hash of the reads (names, bases, qualities), to see that a later pass reads the same input. Four lanes of
 * xor-multiply-shift over 8-byte words (each step a bijection of the lane, so a changed byte changes its lane and the
 * result); the lanes are independent, so their multiplies overlap, and a field's last words are loaded overlapping its
 * earlier bytes (no byte loop, no memcpy call). The lengths go in as words of their own. It runs on the parser's
 * thread: 10M reads (KapK, plain) 1.62 s with it, 1.60 s without (the former two-lane hash: 1.92 s). */
#define FQ_K1 0x9e3779b97f4a7c15ULL
#define FQ_K2 0xc2b2ae3d27d4eb4fULL
static inline uint64_t fq_fin(uint64_t h) { h ^= h >> 32; h *= 0xd6e8feb86659fd93ULL; h ^= h >> 32; return h; }
static inline uint64_t fq_mix(uint64_t x, uint64_t w, uint64_t k) { x = (x ^ w) * k; return x ^ (x >> 29); }
static inline uint64_t ld8(const char *p) { uint64_t w; memcpy(&w, p, 8); return w; }
static inline uint64_t ld_short(const char *p, size_t n)   /* n < 8 */
{
    uint64_t w = 0;
    if (n >= 4) { uint32_t u, v; memcpy(&u, p, 4); memcpy(&v, p + n - 4, 4); w = u | (uint64_t)v << 32; }
    else if (n > 0) w = (uint64_t)(unsigned char)p[0] | (uint64_t)(unsigned char)p[n / 2] << 8 | (uint64_t)(unsigned char)p[n - 1] << 16;
    return w;
}
/* one field into lanes x, y: 16 bytes per step, then the rest (< 16 bytes) as two words ending at its last byte */
static inline void fq_hash_field(uint64_t *x, uint64_t *y, const char *p, size_t n)
{
    uint64_t a = *x, b = *y;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) { a = fq_mix(a, ld8(p + i), FQ_K1); b = fq_mix(b, ld8(p + i + 8), FQ_K2); }
    if (i < n) {
        if (n >= 16) { a = fq_mix(a, ld8(p + n - 16), FQ_K1); b = fq_mix(b, ld8(p + n - 8), FQ_K2); }
        else if (n >= 8) { a = fq_mix(a, ld8(p), FQ_K1); b = fq_mix(b, ld8(p + n - 8), FQ_K2); }
        else a = fq_mix(a, ld_short(p, n), FQ_K1);
    }
    *x = a; *y = b;
}
static inline void fq_hash_read(uint64_t h[4], const kseq_t *ks)
{
    fq_hash_field(&h[0], &h[1], ks->seq.s, ks->seq.l);
    fq_hash_field(&h[2], &h[3], ks->qual.s, ks->qual.l);
    h[3] = fq_mix(h[3], (uint64_t)ks->seq.l | (uint64_t)ks->qual.l << 32, FQ_K1);
    fq_hash_field(&h[2], &h[0], ks->name.s, ks->name.l);
    h[1] = fq_mix(h[1], (uint64_t)ks->name.l, FQ_K2);
}
static inline uint64_t fq_hash_end(const uint64_t h[4]) { return fq_fin(h[0] ^ fq_fin(h[1] ^ fq_fin(h[2] ^ fq_fin(h[3])))); }

/* one bwa batch, read ahead or in a block */
struct fq_batch_s {
    read_t *r;                 /* NULL once copied into a block */
    int n;
    fq_size_t size;
    uint64_t hash;
    arena_blk *mem;
    struct fq_batch_s *next;
};

struct fq_reader_s {
    char *fn;
    instream_t s;
    pthread_t tid;
    kseq_t *ks;
    int hash, batch, end, err;
    fq_batch_t *head, *tail;   /* batches read ahead, not yet in a block */
    fq_size_t queued;          /* their size */
    FILE *copy_out;            /* NULL, or every batch is written here once read (fq_copy_start) */
    FILE *copy_in;             /* NULL, or the batches come from this copy (fq_open_copy), not from FASTQ */
};

fq_reader_t *fq_open(const char *fn, int hash)
{
    fq_reader_t *f = (fq_reader_t*)calloc(1, sizeof(fq_reader_t));
    if (!f || !(f->fn = strdup(fn))) { fprintf(stderr, "[read_fastq] out of memory\n"); free(f); return NULL; }
    instream_t *s = &f->s;
    s->fp = strcmp(fn, "-")? gzopen(fn, "rb") : gzdopen(dup(0), "rb");   /* plain or gzip; "-": stdin, as bwa's xzopen */
    if (!s->fp) {
        fprintf(stderr, "[read_fastq] cannot open %s\n", fn);
        free(f->fn); free(f);
        return NULL;
    }
    gzbuffer(s->fp, 1 << 20);
    for (int i = 0; i < IN_NCHUNK; ++i) s->buf[i] = (char*)malloc(IN_CHUNK);
    pthread_mutex_init(&s->mu, NULL); pthread_cond_init(&s->cv, NULL);
    pthread_create(&f->tid, NULL, inflate_main, s);
    f->ks = kseq_init(s);
    f->hash = hash;
    return f;
}

static void batch_free(fq_batch_t *b)
{
    while (b) { fq_batch_t *n = b->next; arena_free(b->mem); free(b->r); free(b); b = n; }
}

/* ---- the copy of the batches (input that cannot be read twice) ----
 * Per batch: uint32 n, uint32 0, uint64 payload bytes, uint64 hash; payload: per read int32 len, int32 name bytes (with
 * the NUL), the name, the query (len bytes). Only what a later pass needs, so it is smaller than the FASTQ. */
static int copy_write(FILE *o, const read_t *r, int n, uint64_t hash)
{
    uint64_t bytes = 0;
    for (int i = 0; i < n; ++i) bytes += 8 + strlen(r[i].name) + 1 + (uint64_t)r[i].len;
    uint32_t h32[2] = {(uint32_t)n, 0};
    uint64_t h64[2] = {bytes, hash};
    if (fwrite(h32, 4, 2, o) != 2 || fwrite(h64, 8, 2, o) != 2) return -1;
    for (int i = 0; i < n; ++i) {
        int32_t hd[2] = {r[i].len, (int32_t)strlen(r[i].name) + 1};
        if (fwrite_unlocked(hd, 4, 2, o) != 2 || fwrite_unlocked(r[i].name, 1, hd[1], o) != (size_t)hd[1]
            || fwrite_unlocked(r[i].query, 1, r[i].len, o) != (size_t)r[i].len) return -1;
    }
    return 0;
}
static int copy_fail(fq_reader_t *f)
{
    fprintf(stderr, "[read_fastq] cannot write the temporary copy of the reads of %s: %s\n", f->fn, strerror(errno));
    f->err = f->end = 1;
    return -1;
}

int fq_copy_start(fq_reader_t *f, FILE *out, const fq_block_t *blk0)
{
    int at = 0;
    for (const fq_batch_t *t = blk0->mem; t; t = t->next) {   /* block 0: its batches' reads are in blk0->reads */
        if (copy_write(out, blk0->reads + at, t->n, t->hash) < 0) return copy_fail(f);
        at += t->n;
    }
    for (const fq_batch_t *t = f->head; t; t = t->next)        /* the batches read ahead */
        if (copy_write(out, t->r, t->n, t->hash) < 0) return copy_fail(f);
    f->copy_out = out;
    return 0;
}

fq_reader_t *fq_open_copy(FILE *in, const char *label)
{
    fq_reader_t *f = (fq_reader_t*)calloc(1, sizeof(fq_reader_t));
    if (!f || !(f->fn = strdup(label))) { fprintf(stderr, "[read_fastq] out of memory\n"); free(f); return NULL; }
    if (fflush(in) != 0 || fseeko(in, 0, SEEK_SET) != 0) {
        fprintf(stderr, "[read_fastq] cannot read the temporary copy of the reads of %s: %s\n", label, strerror(errno));
        free(f->fn); free(f);
        return NULL;
    }
    f->copy_in = in;
    f->hash = 1;   /* the batches' hashes come with them */
    return f;
}

/* the next batch from the copy; NULL at its end or on an error (f->err, reported) */
static fq_batch_t *copy_read(fq_reader_t *f)
{
    uint32_t h32[2];
    uint64_t h64[2];
    size_t got = fread(h32, 4, 2, f->copy_in);
    if (got == 0 && feof(f->copy_in)) { f->end = 1; return NULL; }
    fq_batch_t *b = (fq_batch_t*)calloc(1, sizeof(fq_batch_t));
    char *p = NULL;
    int ok = got == 2 && fread(h64, 8, 2, f->copy_in) == 2 && b && h32[0] > 0 && h32[0] <= HOST_ALN_BATCH
             && (b->r = (read_t*)malloc(h32[0] * sizeof(read_t))) && (p = (char*)arena_alloc(&b->mem, h64[0] ? h64[0] : 1))
             && fread(p, 1, h64[0], f->copy_in) == h64[0];
    const char *end = ok? p + h64[0] : NULL;
    for (uint32_t i = 0; ok && i < h32[0]; ++i) {
        int32_t hd[2];
        if (end - p < 8) { ok = 0; break; }
        memcpy(hd, p, 8);
        if (hd[0] <= 0 || hd[1] <= 0 || end - p - 8 < (ptrdiff_t)hd[0] + hd[1]) { ok = 0; break; }
        read_t *r = &b->r[i];
        r->len = hd[0]; r->name = p + 8; r->query = (uint8_t*)p + 8 + hd[1]; r->batch = f->batch;
        p += 8 + (size_t)hd[1] + (size_t)hd[0];
        b->size.gpu += (uint64_t)hd[0] + 32;   /* as read_batch counts it */
        b->size.host += 2 * (uint64_t)hd[0] + (uint64_t)hd[1] + FQ_HOST_READ;
    }
    if (!ok) {
        fprintf(stderr, "[read_fastq] cannot read the temporary copy of the reads of %s%s\n", f->fn, ferror(f->copy_in)? " (read error)" : " (out of memory, or truncated)");
        f->err = f->end = 1;
        batch_free(b);
        return NULL;
    }
    ++f->batch;
    b->n = (int)h32[0];
    b->size.n = h32[0];
    b->hash = h64[1];
    return b;
}

/* the next bwa batch (bwa_read_seq: 0x40000 reads, or fewer before a malformed record); NULL at the end or on an
 * error (f->err, reported). With fq_copy_start, each batch is also written to the copy. */
static fq_batch_t *read_batch(fq_reader_t *f)
{
    if (f->end) return NULL;
    if (f->copy_in) return copy_read(f);
    fq_batch_t *b = (fq_batch_t*)calloc(1, sizeof(fq_batch_t));
    size_t cap = 1024;
    int oom = !b || !(b->r = (read_t*)malloc(cap * sizeof(read_t)));
    kseq_t *ks = f->ks;
    uint64_t h[4] = {0, FQ_K1, FQ_K2, FQ_K1 ^ FQ_K2};
    while (!oom) {
        int l = kseq_read(ks);
        if (l < 0) {
            /* bwa_read_seq: the batch ends here; an empty batch ends the run */
            if (b->n == 0 || l == -1) f->end = 1;
            break;                             /* -2 (malformed record): the next batch continues after it */
        }
        if (ks->seq.l == 0) continue;          /* seq.l <= l_bc: skipped */
        int len = (int)ks->seq.l;
        char *name = (char*)arena_alloc(&b->mem, ks->name.l + 1);
        uint8_t *q = (uint8_t*)arena_alloc(&b->mem, (size_t)len);
        if ((size_t)b->n >= cap) {
            read_t *r = (read_t*)realloc(b->r, (cap << 1) * sizeof(read_t));
            if (r) { b->r = r; cap <<= 1; }
            else q = NULL;
        }
        if (!name || !q) { oom = 1; break; }
        memcpy(name, ks->name.s, ks->name.l + 1);
        /* query = complement(nt4(seq[len-1-j])) : reverse + complement in one pass */
        for (int j = 0; j < len; ++j) {
            uint8_t c = nt4[(unsigned char)ks->seq.s[len - 1 - j]];
            q[j] = (c > 3) ? 4 : (uint8_t)(3 - c);
        }
        if (f->hash) fq_hash_read(h, ks);
        read_t *r = &b->r[b->n];
        r->name = name; r->len = len; r->batch = f->batch; r->query = q;
        b->size.gpu += (uint64_t)len + 32;
        b->size.host += 2 * (uint64_t)len + ks->name.l + 1 + FQ_HOST_READ;
        if (++b->n == HOST_ALN_BATCH) break;
    }
    ++f->batch;
    int failed = 0;
    if (f->end || oom) {
        pthread_mutex_lock(&f->s.mu);
        failed = f->s.failed;
        pthread_mutex_unlock(&f->s.mu);
    }
    if (oom || failed) {
        fprintf(stderr, "[read_fastq] error reading %s (%s)\n", f->fn,
                oom? "out of memory" : failed == 1? "decompression error" : "truncated or corrupt input");
        f->err = f->end = 1;
    }
    if (!b || b->n == 0 || f->err) { batch_free(b); return NULL; }
    b->size.n = (uint64_t)b->n;
    b->hash = f->hash? fq_hash_end(h) : 0;
    if (f->copy_out && copy_write(f->copy_out, b->r, b->n, b->hash) < 0) { copy_fail(f); batch_free(b); return NULL; }
    return b;
}

static int fits(const fq_size_t *a, const fq_size_t *b, const fq_size_t *lim)
{
    return a->n + b->n <= lim->n && a->gpu + b->gpu <= lim->gpu && a->host + b->host <= lim->host;
}
static void size_add(fq_size_t *a, const fq_size_t *b, int sign)
{
    a->n += sign * b->n; a->gpu += sign * b->gpu; a->host += sign * b->host;
}
static int read_ahead(fq_reader_t *f)
{
    fq_batch_t *b = read_batch(f);
    if (!b) return 0;
    if (f->tail) f->tail->next = b; else f->head = b;
    f->tail = b;
    size_add(&f->queued, &b->size, 1);
    return 1;
}

int fq_next_block(fq_reader_t *f, const fq_size_t *lim, const fq_size_t *one, fq_block_t *blk)
{
    static const fq_size_t none = {0, 0, 0};
    const fq_size_t *ahead = one? one : lim;
    memset(blk, 0, sizeof(*blk));
    /* read ahead while all that is read fits `ahead` (then the block is known) */
    while (!f->end && (!f->head || fits(&f->queued, &none, ahead)) && read_ahead(f)) {}
    if (f->err) return -1;
    if (!f->head) { blk->last = 1; return 0; }
    const int all = one && f->end && fits(&f->queued, &none, one);   /* the whole input in one block */
    fq_batch_t *first = f->head, *t = first;
    fq_size_t sz = t->size;
    while (t->next && (all || fits(&sz, &t->next->size, lim))) { t = t->next; size_add(&sz, &t->size, 1); }
    f->head = t->next;
    if (!f->head) f->tail = NULL;
    t->next = NULL;
    size_add(&f->queued, &sz, -1);
    blk->mem = first;
    if (!f->head && !f->end) read_ahead(f);   /* does a read follow? */
    if (f->err) { fq_block_free(blk); return -1; }
    blk->last = !f->head;
    blk->n = (int)sz.n;
    blk->size = sz;
    if (!(blk->reads = (read_t*)malloc((size_t)(sz.n? sz.n : 1) * sizeof(read_t)))) {
        fprintf(stderr, "[read_fastq] error reading %s (out of memory)\n", f->fn);
        f->err = f->end = 1;
        fq_block_free(blk);
        return -1;
    }
    size_t off = 0;
    uint64_t h[4] = {0, FQ_K1, FQ_K2, FQ_K1 ^ FQ_K2};
    for (t = first; t; t = t->next) {   /* the batches' reads, in order (the names and queries stay where they are) */
        memcpy(blk->reads + off, t->r, (size_t)t->n * sizeof(read_t));
        off += (size_t)t->n;
        free(t->r);
        t->r = NULL;
        h[0] = fq_mix(h[0], t->hash, FQ_K1);   /* the batches in order */
    }
    blk->hash = f->hash? fq_hash_end(h) : 0;
    return 1;
}

void fq_block_free(fq_block_t *b)
{
    batch_free(b->mem);
    free(b->reads);
    memset(b, 0, sizeof(*b));
}

int fq_close(fq_reader_t *f)
{
    if (!f) return 0;
    instream_t *s = &f->s;
    if (!f->copy_in) {
        pthread_mutex_lock(&s->mu);                /* parsing may stop before the end: release the thread */
        s->stop = 1;
        pthread_cond_signal(&s->cv);
        pthread_mutex_unlock(&s->mu);
        pthread_join(f->tid, NULL);
        kseq_destroy(f->ks);
        gzclose(s->fp);
        for (int i = 0; i < IN_NCHUNK; ++i) free(s->buf[i]);
        pthread_mutex_destroy(&s->mu); pthread_cond_destroy(&s->cv);
    }
    batch_free(f->head);
    int r = 0;
    if (f->copy_out && fflush(f->copy_out) != 0) {
        fprintf(stderr, "[read_fastq] cannot write the temporary copy of the reads of %s: %s\n", f->fn, strerror(errno));
        r = -1;
    }
    free(f->fn);
    free(f);
    return r;
}

int read_batch_ranges(const read_t *r, int n, int **start)
{
    int nb = 0;
    *start = (int*)malloc((size_t)(n + 2) * sizeof(int));
    for (int i = 0; i < n; ++i)
        if (i == 0 || r[i].batch != r[i - 1].batch) (*start)[nb++] = i;
    (*start)[nb] = n;
    return nb;
}

/* Keep this process's host memory (and the page cache it fills) on the NUMA nodes that have CPUs. On a
 * GH200 each GPU's HBM is also a NUMA node without CPUs, where Linux would otherwise put host pages once
 * the CPU memory is full, taking that memory from the GPU. Does nothing when every node has CPUs. */
int host_mem_cpu_nodes_only(void)
{
    unsigned long mask[16] = {0};
    int ncpu_nodes = 0, nmem_only = 0;
    DIR *d = opendir("/sys/devices/system/node");
    if (!d) return 0;
    for (struct dirent *e; (e = readdir(d)) != NULL; ) {
        if (strncmp(e->d_name, "node", 4) || e->d_name[4] < '0' || e->d_name[4] > '9') continue;
        int node = atoi(e->d_name + 4);
        if (node < 0 || node >= 16 * 64) continue;
        char path[300], buf[64] = "";
        snprintf(path, sizeof(path), "/sys/devices/system/node/%s/cpulist", e->d_name);
        FILE *fp = fopen(path, "r");
        if (fp) { if (!fgets(buf, sizeof(buf), fp)) buf[0] = 0; fclose(fp); }
        if (buf[0] >= '0' && buf[0] <= '9') { mask[node / 64] |= 1UL << (node % 64); ++ncpu_nodes; }
        else ++nmem_only;
    }
    closedir(d);
    if (!ncpu_nodes || !nmem_only) return 0;
    return syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, mask, (unsigned long)(16 * 64)) == 0 ? ncpu_nodes : 0;
}
