/* gpu_sa_tie.cuh: the tie stage of galn_gpu_bwt (gpu_sa.cu) for tied sets too large for device 0.
 * Included by gpu_sa.cu (it uses sort_chunk, Dev, Chunk and chunk_buffers there).
 *
 * Design note
 * -----------
 * When it runs. After pass 1, u suffixes are still tied (equal over their first d >= 32 symbols), in groups of
 * consecutive ranks; the doubling sorts them. If its state fits on device 0 (about 106 bytes per tied suffix, fewer
 * than 2^31 of them, and within GALN_GPU_BWT_TIE_MB if that is set) the in-GPU doubling of gpu_sa.cu runs as
 * before. Otherwise this stage runs: Larsson-Sadakane prefix doubling, round-synchronous, in batches of whole
 * groups spread over all GPUs, with the state in host memory. The host only stores and copies (no host-side
 * sorting or searching, no random access to host memory except writing the final BWT symbols and SA samples,
 * as the in-GPU path does), so a few CPU cores and a PCIe link are enough. The result is the same: the BWT and
 * the SA samples are unique.
 *
 * Data (host, pinned; 40-bit fields packed 5 bytes each, n < 2^39):
 *   A    active list, in rank order: the tied suffixes not yet final, 10 bytes each = position, row | (group start
 *        << 39). Rows (rank slots) are fixed; a group is a run of consecutive rows, its head (group rank) is the
 *        row of its first member. A is a sequence of segments (whole groups, each at most one batch), in place.
 *   P,Hd the tied suffixes sorted by position (P, fixed) and their current head (Hd); rank(q) of a tied q is
 *        Hd[k] for P[k] == q (the final rank once its group is a singleton).
 *   Tq,Tr this epoch's looked-up ranks: positions q = p + 2^k h that are not tied, sorted (Tq), with their exact
 *        ranks (Tr), found by pass 2 (the chunks sorted again, as in the in-GPU path).
 *   Upd  this round's head changes, 10 bytes each (position, new head), one sorted run per batch.
 * Building P/Hd: each chunk's tied list (pass 1, 15 bytes per suffix) goes through a GPU, which writes its A
 * entries and a run of (position, head) sorted by position; the runs are merged by position range: each range
 * (chosen from a position histogram so that it fits one GPU) collects its piece of every run (bounds by binary
 * search on the host), is sorted on the GPU and written to P/Hd. Tq/Tr are built the same way from pass 2's
 * per-chunk runs. Every GPU sort is below 2^31 items (batches, ranges and chunk pieces are), so the number of
 * tied suffixes is not limited by 2^31.
 *
 * A round (h = the depth the groups are sorted to): batches of whole groups, about a / (number of GPUs) each and
 * at most B (device memory), go to the GPUs. A batch: upload its A entries; queries q = pos + h sorted by q; the
 * sort-merge join for rank(q): the position-sorted tables are cut into slices of at most S entries of P and of
 * Tq (fixed for the epoch), the slice bounds are found in the sorted queries, and every slice holding queries is
 * uploaded (P, Hd, Tq, Tr pieces) and searched by those queries only; then within each group the members are
 * sorted by rank(q) (sort by key, then stable by group), new groups and heads, final suffixes (singletons) give
 * their BWT symbol and SA sample (host writes), the rest go back to A (in place, compacted) and the head changes
 * to Upd (sorted by position). After all batches, Upd is merged into Hd slice by slice on the GPUs (upload P, Hd
 * and the slice's updates, write, download Hd). So every lookup of a round sees the heads of the round's start
 * (heads stay group start ranks, so mixing refined and unrefined heads would also be valid). Then h doubles.
 * An epoch is the rounds between two pass 2: at its start the marks p + 2^k h (k < nr, active p) are set in a
 * bitmap on device 0 and the tied positions cleared (P streamed), pass 2 sorts the chunks again on all GPUs and
 * writes per-chunk runs of (position, rank), which are merged into Tq/Tr. nr is the number of rounds still needed
 * (at most 40): the depth is bounded by the longest run of consecutive tied positions plus pass 1's depth (see
 * the epochs' code); fewer if Tq/Tr and pass 2's runs (20 B per rank) do not fit in host memory or a chunk's
 * ranks do not fit a GPU's staging buffer.
 *
 * Host <-> GPU traffic per round: A: 10 a up, at most 10 a down; per batch the slices with queries:
 * 10 (u + m) up at most (fewer once the batches are small); Upd: at most 10 a down and up; Hd merge: 15 u
 * (P and Hd up, Hd down) for the slices with updates. Per epoch: A and P once (marks), pass 2 (the chunks'
 * text work is on the GPUs; 10 m down), the Tq/Tr merge (10 m up, 10 m down).
 *
 * Memory (u tied suffixes, a active, m looked-up ranks of the epoch, n text length):
 *   host, on top of the text's n + n/4 (BWT by row, SA samples): pass 1's list 15 u (freed chunk by chunk while
 *     A and the runs are written), A 10 u, runs 10 u (until P/Hd are built), P/Hd 10 u, Upd 10 u; per epoch Tq/Tr
 *     10 m and pass 2's runs 10 m. Peak about 35 u (building P/Hd) or 30 u + 20 m (epoch start). The .pac (n/8) is
 *     freed once the text is on the GPUs. A reserve stays unused: 5% of the available memory, at least 2 GiB (the
 *     estimates are close, e.g. 216 GB computed and 216 GB measured on a 65 Gbp part, but a job killed by its
 *     memory limit loses the whole build). If 20 u (+ the reserve) is not available before the stage starts, or the
 *     ranks of one round (20 m) at an epoch start, the build stops with a message naming the index, the tied count, the
 *     memory needed and a --part-size that would fit. Available: the free memory of the CPU NUMA nodes (or
 *     MemAvailable) and at most the room left in every memory cgroup of the process up to the root (Slurm's job
 *     and step limits sit below the root), the page cache counted as free.
 *   GPU, each: the text n/4 stays (pass 2 needs it); batch buffers 93 bytes per batch element, slices 30 S; at the
 *     epoch start device 0 also holds the bitmap n/8 (as do the others during pass 2, with pass 1's chunk buffers).
 *     GALN_GPU_BWT_TIE_MB=<MB> caps the stage's device memory per GPU (testing: forces small batches, slices and
 *     merge ranges); a group larger than the batch size B is given a batch of its own size if it fits a GPU.
 */
#include <unistd.h>
#include <dirent.h>
#include <string>

namespace {

#define M39 ((1ULL << 39) - 1)

struct TieStats {
	int rounds = 0, epochs = 0;
	uint64_t h = 0, prim = UINT64_MAX;
	double t_p2 = 0;
};

struct MaxOp32 {
	__device__ __forceinline__ uint32_t operator()(const uint32_t &a, const uint32_t &b) const { return a > b ? a : b; }
};

/* ---------------- host helpers ---------------- */
/* pinned host memory (portable: every GPU's copies are direct), else malloc */
struct HostBuf {
	uint8_t *p = NULL;
	size_t bytes = 0;
	bool pinned = false;
	bool alloc(size_t b) {
		release();
		if (cudaHostAlloc((void**)&p, b ? b : 1, cudaHostAllocPortable) == cudaSuccess) pinned = true;
		else { cudaGetLastError(); p = (uint8_t*)malloc(b ? b : 1); pinned = false; }
		bytes = b;
		return p != NULL;
	}
	void release() { if (p) { if (pinned) cudaFreeHost(p); else free(p); } p = NULL; bytes = 0; }
	~HostBuf() { release(); }
};

/* first i in [lo, hi) with the 40-bit field stride * i >= x (records sorted by that field) */
static uint64_t hlb40(const uint8_t *a, int stride, uint64_t lo, uint64_t hi, uint64_t x)
{
	while (lo < hi) { uint64_t mid = lo + (hi - lo) / 2; if (ld40(a, (uint64_t)stride * mid) < x) lo = mid + 1; else hi = mid; }
	return lo;
}

/* free memory of the NUMA nodes with CPUs (MemFree + Inactive(file)), -1 if every node has CPUs */
static double tie_cpu_nodes_free()
{
	double sum = 0;
	int memonly = 0;
	DIR *d = opendir("/sys/devices/system/node");
	if (!d) return -1;
	for (struct dirent *e; (e = readdir(d)) != NULL;) {
		if (strncmp(e->d_name, "node", 4) || e->d_name[4] < '0' || e->d_name[4] > '9') continue;
		char path[300], buf[64] = "", line[256];
		snprintf(path, sizeof(path), "/sys/devices/system/node/%s/cpulist", e->d_name);
		FILE *fp = fopen(path, "r");
		if (fp) { if (!fgets(buf, sizeof(buf), fp)) buf[0] = 0; fclose(fp); }
		bool cpus = buf[0] >= '0' && buf[0] <= '9';
		snprintf(path, sizeof(path), "/sys/devices/system/node/%s/meminfo", e->d_name);
		if (!(fp = fopen(path, "r"))) continue;
		double nodemem = 0, fr = 0;
		while (fgets(line, sizeof(line), fp)) {
			char key[64]; double kb;
			if (sscanf(line, "Node %*d %63s %lf", key, &kb) != 2) continue;
			if (!strcmp(key, "MemTotal:")) nodemem = kb;
			if (!strcmp(key, "MemFree:") || !strcmp(key, "Inactive(file):")) fr += kb * 1024.0;
		}
		fclose(fp);
		if (cpus) sum += fr; else if (nodemem > 0) ++memonly;
	}
	closedir(d);
	return memonly ? sum : -1;
}

/* a number from the first line of a file; -1 if missing or not a number (e.g. "max") */
static double tie_read_num(const std::string &fn)
{
	FILE *fp = fopen(fn.c_str(), "r");
	double v = -1;
	if (!fp) return -1;
	char buf[64] = "";
	if (fgets(buf, sizeof(buf), fp) && buf[0] >= '0' && buf[0] <= '9') v = atof(buf);
	fclose(fp);
	return v;
}

/* the least room left (limit minus usage, the page cache counted as free) over the memory cgroups of this process:
 * its own cgroup and every parent up to the root. Slurm sets the limit on a sub-cgroup (cgroup v2: .../job_N and
 * .../job_N/step_M/user; v1: memory/slurm/uid_U/job_N/...), not on the root, and the root's files are also what a
 * container sees. -1 if no level has a limit. */
static double tie_cgroup_room()
{
	std::string rel2, rel1;
	bool v2 = false, v1 = false;
	if (FILE *fp = fopen("/proc/self/cgroup", "r")) {
		char line[4096];
		while (fgets(line, sizeof(line), fp)) {
			line[strcspn(line, "\n")] = 0;
			char *a = strchr(line, ':'), *b = a ? strchr(a + 1, ':') : NULL;
			if (!b) continue;
			std::string ctl(a + 1, b);
			if (!strncmp(line, "0::", 3)) { rel2 = b + 1; v2 = true; }
			else if (("," + ctl + ",").find(",memory,") != std::string::npos) { rel1 = b + 1; v1 = true; }
		}
		fclose(fp);
	}
	double room = -1;
	auto level = [&](const std::string &dir, bool cg2) {
		double lim = tie_read_num(dir + (cg2 ? "/memory.max" : "/memory.limit_in_bytes"));
		if (cg2) { double hi = tie_read_num(dir + "/memory.high"); if (hi > 0 && (lim < 0 || hi < lim)) lim = hi; }
		if (lim <= 0 || lim >= 1e18) return;   /* no limit at this level (v1 says 2^63 - page) */
		double use = tie_read_num(dir + (cg2 ? "/memory.current" : "/memory.usage_in_bytes"));
		if (use < 0) return;
		double fil = 0;   /* reclaimable page cache: the file LRU lists less what still has to be written */
		if (FILE *s = fopen((dir + "/memory.stat").c_str(), "r")) {
			char key[64]; double v;
			const char *pre = cg2 ? "" : "total_";
			while (fscanf(s, "%63s %lf", key, &v) == 2) {
				const char *k = key;
				if (*pre) { if (strncmp(k, pre, 6)) continue; k += 6; }
				if (!strcmp(k, "active_file") || !strcmp(k, "inactive_file")) fil += v;
				else if (!strcmp(k, "file_dirty") || !strcmp(k, "file_writeback") || !strcmp(k, "dirty") || !strcmp(k, "writeback")) fil -= v;
			}
			fclose(s);
		}
		double left = lim - std::max(0.0, use - std::max(0.0, fil));
		if (room < 0 || left < room) room = left;
	};
	auto walk = [&](const std::string &base, std::string rel, bool cg2) {
		for (;;) {
			level(base + rel, cg2);
			if (rel.empty() || rel == "/") break;
			size_t k = rel.rfind('/');
			rel = k == std::string::npos ? std::string() : rel.substr(0, k);
		}
	};
	if (v2) walk("/sys/fs/cgroup", rel2, true);
	if (v1) walk("/sys/fs/cgroup/memory", rel1, false);
	if (!v2 && !v1) { level("/sys/fs/cgroup", true); level("/sys/fs/cgroup/memory", false); }
	return room;
}

/* host memory this process may still use: MemAvailable (or the free memory of the CPU nodes when the GPUs' memory
 * is a NUMA node too, GH200), and at most the room left in its memory cgroups (Slurm's job and step limits) */
static double tie_host_avail()
{
	double avail = tie_cpu_nodes_free();
	if (avail < 0) {
		FILE *fp = fopen("/proc/meminfo", "r");
		if (fp) {
			char key[64]; double kb;
			while (fscanf(fp, "%63s %lf kB", key, &kb) == 2) if (!strcmp(key, "MemAvailable:")) { avail = kb * 1024.0; break; }
			fclose(fp);
		}
	}
	const double cg = tie_cgroup_room();
	if (cg >= 0 && (avail < 0 || cg < avail)) avail = cg;
	return avail;
}

/* host memory the stage leaves unused out of avail (tie_host_avail): 5%, at least 2 GiB */
static double tie_host_reserve(double avail)
{
	return std::max(2.0 * (double)((size_t)1 << 30), 0.05 * std::max(0.0, avail));
}

static double tie_vmhwm()   /* peak resident set of this process, bytes */
{
	FILE *fp = fopen("/proc/self/status", "r");
	double v = 0;
	if (!fp) return 0;
	char line[256];
	while (fgets(line, sizeof(line), fp)) if (!strncmp(line, "VmHWM:", 6)) { v = atof(line + 6) * 1024.0; break; }
	fclose(fp);
	return v;
}

template <typename K, typename V> static size_t sort_tmp(uint64_t c, int bits)
{
	size_t b = 0;
	cub::DoubleBuffer<K> k(NULL, NULL);
	cub::DoubleBuffer<V> v(NULL, NULL);
	GCK(cub::DeviceRadixSort::SortPairs(NULL, b, k, v, (int)std::max<uint64_t>(c, 1), 0, bits));
	return b;
}

/* ---------------- kernels ---------------- */
__device__ __forceinline__ int64_t find40(const uint8_t *__restrict__ a, uint64_t m, uint64_t x)
{
	uint64_t lo = 0, hi = m;
	while (lo < hi) { uint64_t mid = (lo + hi) >> 1; if (ld40(a, mid) < x) lo = mid + 1; else hi = mid; }
	return lo < m && ld40(a, lo) == x ? (int64_t)lo : -1;
}

/* pass 1's tied list (15 bytes: position, rank, group rank) -> A entries and a (position, head) run to sort;
 * position histogram; the largest group (a group ends where the next element's group rank differs) */
__global__ void conv_kernel(const uint8_t *__restrict__ U, uint64_t t, uint64_t next_g, uint8_t *__restrict__ E, uint64_t *__restrict__ rk,
                            uint64_t *__restrict__ rv, uint32_t *__restrict__ hist, int shift, ull *gmax)
{
	GRID_STRIDE(i, t) {
		uint64_t p = ld40(U, 3 * i), r = ld40(U, 3 * i + 1), g = ld40(U, 3 * i + 2);
		st40(E, 2 * i, p);
		st40(E, 2 * i + 1, r | (uint64_t)(r == g) << 39);
		rk[i] = p; rv[i] = g;
		atomicAdd(&hist[p >> shift], 1u);
		uint64_t ng = i + 1 < t ? ld40(U, 3 * (i + 1) + 2) : next_g;
		if (ng != g) atomicMax(gmax, (ull)(r - g + 1));
	}
}

__global__ void pack_rec_kernel(const uint64_t *__restrict__ a, const uint64_t *__restrict__ b, uint64_t t, uint8_t *__restrict__ out)
{
	GRID_STRIDE(i, t) { st40(out, 2 * i, a[i]); st40(out, 2 * i + 1, b[i]); }
}
__global__ void unpack_rec_kernel(const uint8_t *__restrict__ in, uint64_t t, uint64_t *__restrict__ a, uint64_t *__restrict__ b)
{
	GRID_STRIDE(i, t) { a[i] = ld40(in, 2 * i); b[i] = ld40(in, 2 * i + 1); }
}
__global__ void pack_split_kernel(const uint64_t *__restrict__ a, const uint64_t *__restrict__ b, uint64_t t, uint8_t *__restrict__ oa,
                                  uint8_t *__restrict__ ob)
{
	GRID_STRIDE(i, t) { st40(oa, i, a[i]); st40(ob, i, b[i]); }
}

/* a batch's entries: positions, rows, group starts; queries pos + h (n if past the end) with their index */
__global__ void b_unpack_kernel(const uint8_t *__restrict__ E, uint64_t b, uint64_t h, uint64_t n, uint64_t *__restrict__ POS,
                                uint64_t *__restrict__ ROW, uint8_t *__restrict__ F, uint64_t *__restrict__ Q, uint32_t *__restrict__ I)
{
	GRID_STRIDE(i, b) {
		uint64_t p = ld40(E, 2 * i), rf = ld40(E, 2 * i + 1);
		POS[i] = p; ROW[i] = rf & M39; F[i] = (uint8_t)(i == 0 || (rf >> 39 & 1));
		uint64_t q = p + h;
		Q[i] = q < n ? q : n;
		I[i] = (uint32_t)i;
	}
}

/* first index of each slice start in the sorted queries */
__global__ void bounds_kernel(const uint64_t *__restrict__ Q, uint64_t b, const uint64_t *__restrict__ xs, uint64_t nx, uint64_t *__restrict__ jb)
{
	GRID_STRIDE(t, nx) {
		uint64_t lo = 0, hi = b, x = xs[t];
		while (lo < hi) { uint64_t mid = (lo + hi) >> 1; if (Q[mid] < x) lo = mid + 1; else hi = mid; }
		jb[t] = lo;
	}
}

/* rank + 1 of the suffix at q (the tied ones' heads, else pass 2's ranks), for the queries [j0, j1) of a slice */
__global__ void join_kernel(const uint64_t *__restrict__ Q, const uint32_t *__restrict__ I, uint64_t j0, uint64_t j1, const uint8_t *__restrict__ sP,
                            const uint8_t *__restrict__ sH, uint64_t kc, const uint8_t *__restrict__ sQ, const uint8_t *__restrict__ sR, uint64_t lc,
                            uint64_t *__restrict__ KEY, ull *err)
{
	GRID_STRIDE(t, j1 - j0) {
		uint64_t j = j0 + t, q = Q[j], key = 0;
		int64_t k = find40(sP, kc, q);
		if (k >= 0) key = ld40(sH, k) + 1;
		else if ((k = find40(sQ, lc, q)) >= 0) key = ld40(sR, k) + 1;
		else atomicAdd(err, 1ULL);
		KEY[I[j]] = key;
	}
}
__global__ void tail_kernel(const uint32_t *__restrict__ I, uint64_t j0, uint64_t j1, uint64_t *__restrict__ KEY)
{
	GRID_STRIDE(t, j1 - j0) KEY[I[j0 + t]] = 0;   /* q = n: the $ suffix, smaller than all */
}

__global__ void u8_to_u32_kernel(const uint8_t *__restrict__ F, uint64_t b, uint32_t *__restrict__ X) { GRID_STRIDE(i, b) X[i] = F[i]; }
__global__ void iota32_kernel(uint32_t *x, uint64_t b) { GRID_STRIDE(i, b) x[i] = (uint32_t)i; }
__global__ void gather32_kernel(const uint32_t *__restrict__ src, const uint32_t *__restrict__ idx, uint64_t b, uint32_t *__restrict__ dst)
{
	GRID_STRIDE(i, b) dst[i] = src[idx[i]];
}
__global__ void gather64_kernel(const uint64_t *__restrict__ src, const uint32_t *__restrict__ idx, uint64_t b, uint64_t *__restrict__ dst)
{
	GRID_STRIDE(i, b) dst[i] = src[idx[i]];
}
/* new group starts (group or key changes) and their index for a max-scan */
__global__ void nf_kernel(const uint32_t *__restrict__ GX, const uint64_t *__restrict__ KX, uint64_t b, uint8_t *__restrict__ NF, uint32_t *__restrict__ H0)
{
	GRID_STRIDE(j, b) {
		bool f = j == 0 || GX[j] != GX[j - 1] || KX[j] != KX[j - 1];
		NF[j] = f;
		H0[j] = f ? (uint32_t)j : 0;
	}
}
__global__ void of_kernel(const uint8_t *__restrict__ F, uint64_t b, uint32_t *__restrict__ H0) { GRID_STRIDE(j, b) H0[j] = F[j] ? (uint32_t)j : 0; }

/* slot j gets element PC[j]: final ones out, head changes out, the rest kept (in slot order, with their new
 * group start flags) */
__global__ void b_finish_kernel(const uint64_t *__restrict__ T, const uint32_t *__restrict__ PC, const uint64_t *__restrict__ POS,
                                const uint64_t *__restrict__ ROW, const uint32_t *__restrict__ NS, const uint32_t *__restrict__ OS,
                                const uint8_t *__restrict__ NF, uint64_t b, uint64_t *Lp, ull *nL, uint64_t *Sp, ull *nS, ull *prim,
                                uint64_t *Up, uint64_t *Uh, ull *nU, uint8_t *__restrict__ keep, uint64_t *__restrict__ NPOS,
                                uint64_t *__restrict__ NROW)
{
	GRID_STRIDE(j, b) {
		uint64_t p = POS[PC[j]], r = ROW[j];
		bool nf = NF[j], single = nf && (j + 1 == b || NF[j + 1]);
		keep[j] = !single;
		NPOS[j] = p;
		NROW[j] = r | (uint64_t)nf << 39;
		if (NS[j] != OS[j]) { ull at = append_slot(nU); Up[at] = p; Uh[at] = ROW[NS[j]]; }
		if (single) {
			uint64_t r1 = r + 1;
			Lp[append_slot(nL)] = r1 << 3 | (p ? sym_at(T, p - 1) : L_DOLLAR);
			if ((r1 & 31) == 0) { ull at = append_slot(nS); Sp[2 * at] = r1 >> 5; Sp[2 * at + 1] = p; }
			if (p == 0) *prim = r1;
		}
	}
}

/* Upd into Hd: each update's position is found in the P slice */
__global__ void apply_kernel(const uint8_t *__restrict__ U, uint64_t c, const uint8_t *__restrict__ sP, uint64_t kc, uint8_t *__restrict__ sH, ull *err)
{
	GRID_STRIDE(i, c) {
		int64_t k = find40(sP, kc, ld40(U, 2 * i));
		if (k >= 0) st40(sH, k, ld40(U, 2 * i + 1)); else atomicAdd(err, 1ULL);
	}
}

/* marks p + 2^k h (k < nr) of the active entries; then the tied positions are cleared */
__global__ void mark_ooc_kernel(const uint8_t *__restrict__ E, uint64_t c, uint64_t h, int nr, uint64_t n, uint32_t *mark)
{
	GRID_STRIDE(i, c) {
		uint64_t p = ld40(E, 2 * i);
		for (int k = 0; k < nr; ++k) {
			uint64_t q = p + (h << k);
			if (q >= n) break;
			atomicOr(&mark[q >> 5], 1u << (q & 31));
		}
	}
}
__global__ void unmark_kernel(const uint8_t *__restrict__ P5, uint64_t c, uint32_t *mark)
{
	GRID_STRIDE(i, c) { uint64_t p = ld40(P5, i); atomicAnd(&mark[p >> 5], ~(1u << (p & 31))); }
}
/* a piece [0, c) of P (positions, strictly increasing): the longest run of consecutive positions in it (out[0]),
 * the length of its first run (out[1], a minimum) and the start of its last run (out[2]). P[i] - i does not
 * decrease, and a run is a stretch where it is constant: each run's end finds its start by binary search. */
__global__ void tied_run_kernel(const uint8_t *__restrict__ P5, uint64_t c, ull *out)
{
	GRID_STRIDE(i, c) {
		const uint64_t p = ld40(P5, i);
		if (i + 1 < c && ld40(P5, i + 1) == p + 1) continue;
		const uint64_t key = p - i;
		uint64_t lo = 0, hi = i;
		while (lo < hi) { uint64_t mid = (lo + hi) >> 1; if (ld40(P5, mid) - mid < key) lo = mid + 1; else hi = mid; }
		atomicMax(out, (ull)(i - lo + 1));
		atomicMin(out + 1, (ull)(i + 1));
		if (i + 1 == c) out[2] = lo;
	}
}
/* marked positions per histogram bin (shift >= 5: a word is in one bin) */
__global__ void mark_hist_kernel(const uint32_t *__restrict__ mark, uint64_t nmw, int shift, uint32_t *hist)
{
	GRID_STRIDE(w, nmw) { int c = __popc(mark[w]); if (c) atomicAdd(&hist[(w << 5) >> shift], (uint32_t)c); }
}

/* ---------------- the stage ---------------- */
struct Run { const uint8_t *p; uint64_t len; };          /* host records (position, value), 10 bytes, sorted by position */
struct Seg { uint64_t off, len; };                        /* entries [off, off + len) of A */
struct Slice { uint64_t x0, x1, k0, k1, l0, l1; };        /* positions [x0, x1): P[k0, k1), Tq[l0, l1) */
struct Batch { std::vector<Seg> segs; uint64_t b = 0, loff = 0; uint64_t kept = 0, nupd = 0; };

/* a GPU's buffers for the rounds */
struct TieDev {
	Dev *G = NULL;
	DevMem M;
	uint64_t B = 0, S = 0;
	uint8_t *E = NULL, *F = NULL, *NF = NULL, *keep = NULL, *sP = NULL, *sH = NULL, *sQ = NULL, *sR = NULL, *sU = NULL;
	uint64_t *W[8] = {};
	uint32_t *X[4] = {};
	uint64_t *xs = NULL, *jb = NULL;
	void *tmp = NULL;
	size_t tmp_bytes = 0;
	ull *ctr = NULL;     /* [0] nL [1] nS [2] nU [3] prim [4] err */
	int *dnum = NULL;
	HostBuf hb;          /* final suffixes of a batch on their way to Lf and the samples */
	double peak = 0;     /* device memory in use, at most (bytes) */
	double t_up = 0, t_join = 0;
};

static void dev_peak(TieDev &D)
{
	size_t fr, tot;
	if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) D.peak = std::max(D.peak, (double)(tot - fr)); else cudaGetLastError();
}

static size_t batch_tmp(uint64_t B, int kb)
{
	size_t a = sort_tmp<uint64_t, uint32_t>(B, kb), b = sort_tmp<uint32_t, uint32_t>(B, 32), c = sort_tmp<uint64_t, uint64_t>(B, kb), d = 0, e = 0, f = 0;
	GCK(cub::DeviceScan::InclusiveSum(NULL, d, (uint32_t*)NULL, (uint32_t*)NULL, (int)B));
	GCK(cub::DeviceScan::InclusiveScan(NULL, e, (uint32_t*)NULL, (uint32_t*)NULL, MaxOp32(), (int)B));
	GCK(cub::DeviceSelect::Flagged(NULL, f, (uint64_t*)NULL, (uint8_t*)NULL, (uint64_t*)NULL, (int*)NULL, (int)B));
	return std::max({a, b, c, d, e, f});
}
#define BATCH_BYTES 93.0     /* E 10, W 8 x 8, X 4 x 4, F/NF/keep 3 */
#define HB_ENTRIES (1ULL << 25)   /* final suffixes per host transfer */

static bool tie_dev_alloc(TieDev &D, uint64_t B, uint64_t S, int kb)
{
	D.M.release();
	D.M.dev = D.G->id;
	D.B = B; D.S = S;
	D.E = (uint8_t*)D.M.get(10 * (B + 8));
	bool ok = D.E != NULL;
	for (int i = 0; i < 8; ++i) { D.W[i] = (uint64_t*)D.M.get(8 * (B + 8)); ok = ok && D.W[i]; }
	for (int i = 0; i < 4; ++i) { D.X[i] = (uint32_t*)D.M.get(4 * (B + 8)); ok = ok && D.X[i]; }
	D.F = (uint8_t*)D.M.get(B + 8); D.NF = (uint8_t*)D.M.get(B + 8); D.keep = (uint8_t*)D.M.get(B + 8);
	D.sP = (uint8_t*)D.M.get(5 * S); D.sH = (uint8_t*)D.M.get(5 * S); D.sQ = (uint8_t*)D.M.get(5 * S); D.sR = (uint8_t*)D.M.get(5 * S);
	D.sU = (uint8_t*)D.M.get(10 * S);
	D.tmp_bytes = batch_tmp(B + 8, kb);
	D.tmp = D.M.get(D.tmp_bytes);
	D.ctr = (ull*)D.M.get(16 * 8);
	D.dnum = (int*)D.M.get(sizeof(int));
	ok = ok && D.F && D.NF && D.keep && D.sP && D.sH && D.sQ && D.sR && D.sU && D.tmp && D.ctr && D.dnum;
	if (!ok) D.M.release();
	else dev_peak(D);
	return ok;
}

struct Tie {
	uint64_t n = 0, u = 0, m = 0;
	int kb = 0, shift = 0, na = 0;
	uint8_t *Lf = NULL;
	uint64_t *samples = NULL;
	HostBuf A, P, Hd, Tq, Tr, Upd;
	std::vector<Slice> sl;
	std::vector<uint64_t> xs;
	std::vector<std::unique_ptr<TieDev>> dev;
	double cap = -1;      /* GALN_GPU_BWT_TIE_MB in bytes, or -1 */
	ull err_total = 0;
	double t_conv = 0, t_merge = 0, t_epoch = 0, t_tq = 0, t_rounds = 0, t_apply = 0, t_alloc = 0;
	uint64_t prim = UINT64_MAX;
};

/* device memory the stage may use on the current GPU now */
static double tie_budget(const Tie &Z)
{
	size_t fr, tot;
	GCK(cudaMemGetInfo(&fr, &tot));
	double b = (double)fr - (double)((size_t)1 << 30);
	if (Z.cap >= 0) b = std::min(b, Z.cap);
	return std::max(b, 0.0);
}

[[noreturn]] static void tie_fail(const char *what)
{
	fprintf(stderr, "[galn index] internal error in the tie stage: %s\n", what);
	exit(4);
}

/* Merge sorted runs of (position, value) records into the position-sorted arrays K (positions) and V (values),
 * by position ranges chosen from hist (counts per 2^shift positions) to fit one GPU; on all GPUs. */
static void tie_merge(Tie &Z, const std::vector<Run> &runs, const std::vector<uint64_t> &hist, uint64_t total, uint8_t *K, uint8_t *V)
{
	if (!total) return;
	const int na = Z.na;
	/* range size: what every GPU can sort (52 bytes per item + CUB storage) */
	double sm = 1e30;
	for (int k = 0; k < na; ++k) { GCK(cudaSetDevice(Z.dev[k]->G->id)); sm = std::min(sm, tie_budget(Z) / 60.0); }
	uint64_t Sm = (uint64_t)std::min<double>(sm, (double)INT_MAX - 4096);
	Sm = std::max<uint64_t>(Sm, std::max<uint64_t>(65536, (uint64_t)1 << Z.shift));
	struct Range { uint64_t x0, x1, cnt, off; };
	std::vector<Range> rg;
	{
		uint64_t x0 = 0, c = 0, off = 0;
		for (uint64_t bin = 0; bin < hist.size(); ++bin) {
			if (c + hist[bin] > Sm && c > 0) { rg.push_back({x0, bin << Z.shift, c, off}); off += c; c = 0; x0 = bin << Z.shift; }
			c += hist[bin];
		}
		if (c) rg.push_back({x0, Z.n, c, off});
		if (off + c != total) tie_fail("merge histogram");
	}
	std::atomic<size_t> next(0);
#pragma omp parallel num_threads(na)
	{
		const int k = omp_get_thread_num();
		if (k < na) {
			TieDev &D = *Z.dev[k];
			GCK(cudaSetDevice(D.G->id));
			DevMem MM; MM.dev = D.G->id;
			uint64_t mx = 0;
			for (const Range &r : rg) mx = std::max(mx, r.cnt);
			uint8_t *rec = (uint8_t*)MM.get(10 * mx), *oK = (uint8_t*)MM.get(5 * mx), *oV = (uint8_t*)MM.get(5 * mx);
			uint64_t *a0 = (uint64_t*)MM.get(8 * mx), *a1 = (uint64_t*)MM.get(8 * mx), *b0 = (uint64_t*)MM.get(8 * mx), *b1 = (uint64_t*)MM.get(8 * mx);
			size_t tb = sort_tmp<uint64_t, uint64_t>(mx, Z.kb);
			void *tmp = MM.get(tb);
			if (!rec || !oK || !oV || !a0 || !a1 || !b0 || !b1 || !tmp) {
				fprintf(stderr, "[galn index] the tie stage: not enough device memory to merge %llu records\n", (ull)mx);
				exit(1);
			}
			dev_peak(D);
			for (size_t i; (i = next++) < rg.size();) {
				const Range &r = rg[i];
				uint64_t o = 0;
				for (const Run &x : runs) {
					uint64_t lo = hlb40(x.p, 2, 0, x.len, r.x0), hi = hlb40(x.p, 2, lo, x.len, r.x1);
					if (hi > lo) {
						if (o + (hi - lo) > r.cnt) tie_fail("merge range overflow");
						GCK(cudaMemcpy(rec + 10 * o, x.p + 10 * lo, 10 * (hi - lo), cudaMemcpyHostToDevice));
						o += hi - lo;
					}
				}
				if (o != r.cnt) tie_fail("merge range count");
				unpack_rec_kernel<<<nblocks(o), TPB>>>(rec, o, a0, b0);
				cub::DoubleBuffer<uint64_t> dk(a0, a1), dv(b0, b1);
				size_t t2 = tb;
				GCK(cub::DeviceRadixSort::SortPairs(tmp, t2, dk, dv, (int)o, 0, Z.kb));
				pack_split_kernel<<<nblocks(o), TPB>>>(dk.Current(), dv.Current(), o, oK, oV);
				GCK(cudaGetLastError());
				GCK(cudaMemcpy(K + 5 * r.off, oK, 5 * o, cudaMemcpyDeviceToHost));
				GCK(cudaMemcpy(V + 5 * r.off, oV, 5 * o, cudaMemcpyDeviceToHost));
			}
		}
	}
}

/* the epoch's slices of P and Tq (at most S entries of each), the same for every GPU */
static void tie_slices(Tie &Z, uint64_t S)
{
	Z.sl.clear(); Z.xs.clear();
	uint64_t x0 = 0, k0 = 0, l0 = 0;
	const uint64_t n = Z.n, u = Z.u, m = Z.m;
	while (x0 < n) {
		uint64_t x1 = n;
		if (k0 + S < u) x1 = std::min(x1, ld40(Z.P.p, k0 + S));
		if (l0 + S < m) x1 = std::min(x1, ld40(Z.Tq.p, l0 + S));
		uint64_t k1 = x1 == n ? u : hlb40(Z.P.p, 1, k0, std::min(u, k0 + S + 1), x1);
		uint64_t l1 = x1 == n ? m : hlb40(Z.Tq.p, 1, l0, std::min(m, l0 + S + 1), x1);
		Z.sl.push_back({x0, x1, k0, k1, l0, l1});
		Z.xs.push_back(x0);
		x0 = x1; k0 = k1; l0 = l1;
	}
	Z.xs.push_back(n);
}

/* one batch on the current GPU (D): see the design note */
static void tie_batch(Tie &Z, TieDev &D, Batch &bt, uint64_t h)
{
	const uint64_t n = Z.n, b = bt.b;
	const int kb = Z.kb;
	double t0 = galn_realtime();
	{
		uint64_t o = 0;
		for (const Seg &s : bt.segs) { GCK(cudaMemcpy(D.E + 10 * o, Z.A.p + 10 * s.off, 10 * s.len, cudaMemcpyHostToDevice)); o += s.len; }
	}
	uint64_t *POS = D.W[0], *ROW = D.W[1];
	b_unpack_kernel<<<nblocks(b), TPB>>>(D.E, b, h, n, POS, ROW, D.F, D.W[2], D.X[0]);
	size_t tb;
	cub::DoubleBuffer<uint64_t> qk(D.W[2], D.W[3]);
	cub::DoubleBuffer<uint32_t> qv(D.X[0], D.X[1]);
	tb = D.tmp_bytes; GCK(cub::DeviceRadixSort::SortPairs(D.tmp, tb, qk, qv, (int)b, 0, kb));
	const uint64_t *Qs = qk.Current();
	const uint32_t *Is = qv.Current();
	/* the join, slice by slice */
	const uint64_t nx = Z.xs.size();
	bounds_kernel<<<nblocks(nx), TPB>>>(Qs, b, D.xs, nx, D.jb);
	std::vector<uint64_t> jb(nx);
	GCK(cudaMemcpy(jb.data(), D.jb, nx * 8, cudaMemcpyDeviceToHost));
	uint64_t *KEY = D.W[4];
	ull *err = D.ctr + 4;
	double tj = galn_realtime();
	for (size_t s = 0; s + 1 < nx; ++s) {
		const uint64_t j0 = jb[s], j1 = jb[s + 1];
		if (j0 >= j1) continue;
		const Slice &L = Z.sl[s];
		const uint64_t kc = L.k1 - L.k0, lc = L.l1 - L.l0;
		if (kc) {
			GCK(cudaMemcpy(D.sP, Z.P.p + 5 * L.k0, 5 * kc, cudaMemcpyHostToDevice));
			GCK(cudaMemcpy(D.sH, Z.Hd.p + 5 * L.k0, 5 * kc, cudaMemcpyHostToDevice));
		}
		if (lc) {
			GCK(cudaMemcpy(D.sQ, Z.Tq.p + 5 * L.l0, 5 * lc, cudaMemcpyHostToDevice));
			GCK(cudaMemcpy(D.sR, Z.Tr.p + 5 * L.l0, 5 * lc, cudaMemcpyHostToDevice));
		}
		join_kernel<<<nblocks(j1 - j0), TPB>>>(Qs, Is, j0, j1, D.sP, D.sH, kc, D.sQ, D.sR, lc, KEY, err);
	}
	if (jb[nx - 1] < b) tail_kernel<<<nblocks(b - jb[nx - 1]), TPB>>>(Is, jb[nx - 1], b, KEY);
	GCK(cudaGetLastError());
	D.t_join += galn_realtime() - tj;
	/* group of each element (1-based), then sort by key and stably by group */
	u8_to_u32_kernel<<<nblocks(b), TPB>>>(D.F, b, D.X[2]);
	tb = D.tmp_bytes; GCK(cub::DeviceScan::InclusiveSum(D.tmp, tb, D.X[2], D.X[3], (int)b));
	uint32_t ngroups;
	GCK(cudaMemcpy(&ngroups, D.X[3] + b - 1, 4, cudaMemcpyDeviceToHost));
	GCK(cudaMemcpy(D.W[2], KEY, b * 8, cudaMemcpyDeviceToDevice));
	iota32_kernel<<<nblocks(b), TPB>>>(D.X[0], b);
	cub::DoubleBuffer<uint64_t> k1(D.W[2], D.W[3]);
	cub::DoubleBuffer<uint32_t> v1(D.X[0], D.X[1]);
	tb = D.tmp_bytes; GCK(cub::DeviceRadixSort::SortPairs(D.tmp, tb, k1, v1, (int)b, 0, kb));
	gather32_kernel<<<nblocks(b), TPB>>>(D.X[3], v1.Current(), b, D.X[2]);
	cub::DoubleBuffer<uint32_t> k2(D.X[2], D.X[3]), v2(v1.Current(), v1.Alternate());
	tb = D.tmp_bytes; GCK(cub::DeviceRadixSort::SortPairs(D.tmp, tb, k2, v2, (int)b, 0, std::min(32, nbits(ngroups) + 1)));
	uint32_t *GX = k2.Current(), *PC = v2.Current(), *fa = k2.Alternate(), *fb = v2.Alternate();
	uint64_t *KX = D.W[2];
	gather64_kernel<<<nblocks(b), TPB>>>(KEY, PC, b, KX);
	nf_kernel<<<nblocks(b), TPB>>>(GX, KX, b, D.NF, fa);
	uint32_t *NS = GX, *OS = fb;
	tb = D.tmp_bytes; GCK(cub::DeviceScan::InclusiveScan(D.tmp, tb, fa, NS, MaxOp32(), (int)b));
	of_kernel<<<nblocks(b), TPB>>>(D.F, b, fa);
	tb = D.tmp_bytes; GCK(cub::DeviceScan::InclusiveScan(D.tmp, tb, fa, OS, MaxOp32(), (int)b));
	GCK(cudaMemset(D.ctr, 0, 3 * 8));
	uint64_t *Lp = D.W[3], *Sp = D.W[5], *Up = D.W[6], *Uh = D.W[7], *NPOS = D.W[2], *NROW = D.W[4];
	b_finish_kernel<<<nblocks(b), TPB>>>(D.G->X.T, PC, POS, ROW, NS, OS, D.NF, b, Lp, D.ctr, Sp, D.ctr + 1,
	                                     D.ctr + 3, Up, Uh, D.ctr + 2, D.keep, NPOS, NROW);
	GCK(cudaGetLastError());
	/* kept entries back to A, compacted, at the batch's first entry */
	int kept;
	tb = D.tmp_bytes; GCK(cub::DeviceSelect::Flagged(D.tmp, tb, NPOS, D.keep, POS, D.dnum, (int)b));
	tb = D.tmp_bytes; GCK(cub::DeviceSelect::Flagged(D.tmp, tb, NROW, D.keep, ROW, D.dnum, (int)b));
	GCK(cudaMemcpy(&kept, D.dnum, sizeof(int), cudaMemcpyDeviceToHost));
	if (kept) {
		pack_rec_kernel<<<nblocks(kept), TPB>>>(POS, ROW, kept, D.E);
		GCK(cudaMemcpy(Z.A.p + 10 * bt.segs[0].off, D.E, 10 * (uint64_t)kept, cudaMemcpyDeviceToHost));
	}
	ull cnt[3];
	GCK(cudaMemcpy(cnt, D.ctr, 24, cudaMemcpyDeviceToHost));
	const uint64_t fl = cnt[0], fs = cnt[1], nu = cnt[2];
	/* head changes, sorted by position, to this batch's part of Upd */
	if (nu) {
		cub::DoubleBuffer<uint64_t> uk(Up, NPOS), uv(Uh, NROW);
		tb = D.tmp_bytes; GCK(cub::DeviceRadixSort::SortPairs(D.tmp, tb, uk, uv, (int)nu, 0, kb));
		pack_rec_kernel<<<nblocks(nu), TPB>>>(uk.Current(), uv.Current(), nu, D.E);
		GCK(cudaMemcpy(Z.Upd.p + 10 * bt.loff, D.E, 10 * nu, cudaMemcpyDeviceToHost));
	}
	/* final suffixes: BWT symbols and samples (host writes, as in the in-GPU path) */
	uint64_t *hb = (uint64_t*)D.hb.p;
	for (uint64_t i = 0; i < fl; i += HB_ENTRIES) {
		uint64_t c = std::min<uint64_t>(HB_ENTRIES, fl - i);
		GCK(cudaMemcpy(hb, Lp + i, c * 8, cudaMemcpyDeviceToHost));
		for (uint64_t j = 0; j < c; ++j) Z.Lf[hb[j] >> 3] = (uint8_t)(hb[j] & 7);
	}
	for (uint64_t i = 0; i < fs; i += HB_ENTRIES / 2) {
		uint64_t c = std::min<uint64_t>(HB_ENTRIES / 2, fs - i);
		GCK(cudaMemcpy(hb, Sp + 2 * i, c * 16, cudaMemcpyDeviceToHost));
		for (uint64_t j = 0; j < c; ++j) Z.samples[hb[2 * j] - 1] = hb[2 * j + 1];
	}
	bt.kept = (uint64_t)kept; bt.nupd = nu;
	D.t_up += galn_realtime() - t0;
}

/* this round's head changes into Hd, slice by slice on all GPUs */
static void tie_apply(Tie &Z, const std::vector<Batch> &bs)
{
	std::vector<Run> runs;
	for (const Batch &b : bs) if (b.nupd) runs.push_back({Z.Upd.p + 10 * b.loff, b.nupd});
	if (runs.empty()) return;
	std::atomic<size_t> next(0);
	const int na = Z.na;
#pragma omp parallel num_threads(na)
	{
		const int k = omp_get_thread_num();
		if (k < na) {
			TieDev &D = *Z.dev[k];
			GCK(cudaSetDevice(D.G->id));
			for (size_t s; (s = next++) < Z.sl.size();) {
				const Slice &L = Z.sl[s];
				const uint64_t kc = L.k1 - L.k0;
				if (!kc) continue;
				uint64_t o = 0;
				for (const Run &x : runs) {
					uint64_t lo = hlb40(x.p, 2, 0, x.len, L.x0), hi = hlb40(x.p, 2, lo, x.len, L.x1);
					if (hi > lo) {
						if (o + (hi - lo) > D.S) tie_fail("updates of a slice");
						GCK(cudaMemcpy(D.sU + 10 * o, x.p + 10 * lo, 10 * (hi - lo), cudaMemcpyHostToDevice));
						o += hi - lo;
					}
				}
				if (!o) continue;
				GCK(cudaMemcpy(D.sP, Z.P.p + 5 * L.k0, 5 * kc, cudaMemcpyHostToDevice));
				GCK(cudaMemcpy(D.sH, Z.Hd.p + 5 * L.k0, 5 * kc, cudaMemcpyHostToDevice));
				apply_kernel<<<nblocks(o), TPB>>>(D.sU, o, D.sP, kc, D.sH, D.ctr + 4);
				GCK(cudaGetLastError());
				GCK(cudaMemcpy(Z.Hd.p + 5 * L.k0, D.sH, 5 * kc, cudaMemcpyDeviceToHost));
			}
		}
	}
}

/* Pass 2 of an epoch on all GPUs: the (position, rank) of chunk i's marked suffixes, sorted by position, to
 * R + 10 at[i]. mark0: device 0's bitmap. Returns false (nothing allocated left) if a chunk's ranks do not fit any
 * GPU's staging buffers. */
static bool tie_pass2(Tie &Z, const std::vector<Chunk> &chunks, uint64_t C, size_t tmp_bytes, const uint32_t *mark0, uint64_t nmw,
                      const std::vector<uint64_t> &want, const std::vector<uint64_t> &at, uint8_t *R)
{
	const int na = Z.na;
	const size_t margin = (size_t)1 << 30;
	std::vector<DevMem> MK(na), MQ(na);
	std::vector<uint64_t> cap(na, 0);
	struct Stage { uint64_t *q0, *q1, *r0, *r1; uint8_t *rec; void *tmp; size_t tb; };
	std::vector<Stage> st(na);
	uint64_t wmax = 0;
	for (uint64_t w : want) wmax = std::max(wmax, w);
	bool ok = true;
	for (int k = 0; k < na && ok; ++k) {
		Dev &G = *Z.dev[k]->G;
		GCK(cudaSetDevice(G.id));
		MK[k].dev = MQ[k].dev = G.id;
		if (k == 0) G.mark = (uint32_t*)mark0;
		else {
			G.mark = (uint32_t*)MK[k].get(nmw * 4);
			if (!G.mark) { ok = false; break; }
			GCK(cudaMemcpyPeer(G.mark, G.id, mark0, Z.dev[0]->G->id, nmw * 4));
		}
		if (!chunk_buffers(G, C, tmp_bytes)) { ok = false; break; }
		size_t fr, tot;
		GCK(cudaMemGetInfo(&fr, &tot));
		uint64_t c = std::min<uint64_t>(wmax, fr > margin ? (uint64_t)((fr - margin) / 44.0) : 0);
		for (; c > 0; c = c / 4 * 3) {
			Stage &s = st[k];
			s.tb = sort_tmp<uint64_t, uint64_t>(c, Z.kb);
			s.q0 = (uint64_t*)MQ[k].get(8 * c); s.q1 = (uint64_t*)MQ[k].get(8 * c); s.r0 = (uint64_t*)MQ[k].get(8 * c); s.r1 = (uint64_t*)MQ[k].get(8 * c);
			s.rec = (uint8_t*)MQ[k].get(10 * c); s.tmp = MQ[k].get(s.tb);
			if (s.q0 && s.q1 && s.r0 && s.r1 && s.rec && s.tmp) break;
			MQ[k].release();
		}
		cap[k] = c;
		dev_peak(*Z.dev[k]);
	}
	uint64_t cmax = 0;
	for (int k = 0; k < na; ++k) cmax = std::max(cmax, cap[k]);
	if (!ok || cmax < wmax) {
		for (int k = 0; k < na; ++k) { Dev &G = *Z.dev[k]->G; G.MC.release(); MQ[k].release(); MK[k].release(); G.mark = NULL; }
		GCK(cudaSetDevice(Z.dev[0]->G->id));
		return false;
	}
	std::atomic<size_t> next(0);
	std::vector<size_t> left;
	std::mutex mu;
	auto one = [&](int k, size_t i) {
		Dev &G = *Z.dev[k]->G;
		Stage &s = st[k];
		const uint64_t w = want[i];
		sort_chunk(G.X, chunks[i], G.mark, s.q0, s.r0, w, NULL, NULL, NULL);
		cub::DoubleBuffer<uint64_t> dk(s.q0, s.q1), dv(s.r0, s.r1);
		size_t tb = s.tb;
		GCK(cub::DeviceRadixSort::SortPairs(s.tmp, tb, dk, dv, (int)w, 0, Z.kb));
		pack_rec_kernel<<<nblocks(w), TPB>>>(dk.Current(), dv.Current(), w, s.rec);
		GCK(cudaGetLastError());
		GCK(cudaMemcpy(R + 10 * at[i], s.rec, 10 * w, cudaMemcpyDeviceToHost));
	};
#pragma omp parallel num_threads(na)
	{
		const int k = omp_get_thread_num();
		if (k < na) {
			GCK(cudaSetDevice(Z.dev[k]->G->id));
			for (size_t i; (i = next++) < chunks.size();) {
				if (!want[i]) continue;
				if (want[i] <= cap[k]) one(k, i);
				else { std::lock_guard<std::mutex> lk(mu); left.push_back(i); }
			}
			GCK(cudaDeviceSynchronize());
		}
	}
	int kbig = 0;
	for (int k = 1; k < na; ++k) if (cap[k] > cap[kbig]) kbig = k;
	GCK(cudaSetDevice(Z.dev[kbig]->G->id));
	for (size_t i : left) one(kbig, i);
	for (int k = 0; k < na; ++k) { Dev &G = *Z.dev[k]->G; GCK(cudaSetDevice(G.id)); G.MC.release(); MQ[k].release(); MK[k].release(); G.mark = NULL; }
	GCK(cudaSetDevice(Z.dev[0]->G->id));
	return true;
}

/* The tie stage: sorts the u tied suffixes of pass 1 (Uc, freed here) to the end, writing their BWT symbols to Lf
 * and SA samples. act: the GPUs (text on each), act[0] current; C, tmp_bytes: pass 1's chunk buffers. */
/* the part is too large for this node's host memory: the message (index, tied count, memory needed and available)
 * and a --part-size that fits; the index's host memory scales with the part (used: what it holds now) */
[[noreturn]] static void tie_too_big(uint64_t u, uint64_t n, int64_t l_pac, double used, double need, double avail, const char *what)
{
	const double f = std::min(0.9, 0.9 * (used + std::max(0.0, avail)) / (used + need));
	fprintf(stderr, "[galn index] %s: %llu suffixes are still tied after the first sort (%.2f%% of %llu); sorting them needs "
	        "about %.1f GB more host memory%s, %.1f GB is available. Index it in smaller parts, e.g. --part-size %.0fG\n",
	        galn_gpu_bwt_name ? galn_gpu_bwt_name : "this index", (ull)u, 100.0 * u / n, (ull)n, need / 1e9, what, std::max(0.0, avail) / 1e9,
	        std::max(1.0, std::floor(f * l_pac / 1e9)));
	exit(1);
}

static TieStats tie_stage(std::vector<Dev*> &act, const std::vector<Chunk> &chunks, uint64_t C, size_t tmp_bytes,
                          std::vector<std::vector<uint8_t>> &Uc, const std::vector<uint64_t> &uat, uint64_t u, uint64_t h, uint64_t dnt, double cap,
                          uint8_t *Lf, uint64_t *samples, uint64_t n, int64_t l_pac)
{
	TieStats st;
	Tie Z;
	Z.n = n; Z.u = u; Z.cap = cap >= 0 ? std::max(cap, 4.0 * 1048576) : -1; Z.Lf = Lf; Z.samples = samples;   /* the cap: 4 MiB at least */
	Z.kb = nbits(n) + 1;
	Z.shift = std::max(5, nbits(n) - 24);
	Z.na = (int)act.size();
	const int na = Z.na;
	const uint64_t nmw = n / 32 + 1;
	const double t_all = galn_realtime();
	const size_t margin = (size_t)1 << 30;
	if (n >= (1ULL << 39)) { fprintf(stderr, "[galn index] the tie stage needs a text below 2^39 symbols (%llu): use a smaller --part-size\n", (ull)n); exit(1); }
	for (int k = 0; k < na; ++k) {
		Z.dev.emplace_back(new TieDev());
		Z.dev[k]->G = act[k];
		Dev &G = *act[k];
		GCK(cudaSetDevice(G.id));
		G.MC.release();                                    /* pass 1's chunk buffers (pass 2 gets them back) */
		if (k) { G.M.put(G.mark); G.mark = NULL; }         /* the others' bitmaps (likewise) */
	}
	GCK(cudaSetDevice(act[0]->id));
	/* host memory: A + the runs (20 u) while pass 1's list (15 u) is freed, then P/Hd and Upd (20 u) */
	{
		const double avail = tie_host_avail(), need = 20.0 * u + tie_host_reserve(avail);
		GALN_VLOG("[galn-gpu-bwt] tie stage: %llu tied suffixes, host memory needed about %.1f GB (+20 B per looked-up rank), available %.1f GB\n",
		          (ull)u, need / 1e9, avail / 1e9);
		if (avail >= 0 && avail < need) tie_too_big(u, n, l_pac, 1.25 * n + 15.0 * u, need, avail, "");
	}
	double t = galn_realtime();
	if (!Z.A.alloc(10 * u)) tie_fail("host allocation (active list)");
	HostBuf R;
	if (!R.alloc(10 * u)) tie_fail("host allocation (runs)");
	Z.t_alloc += galn_realtime() - t;
	/* ---- pass 1's lists -> A and position-sorted runs (all GPUs, a chunk at a time), then P/Hd ---- */
	t = galn_realtime();
	std::vector<uint64_t> hist((n >> Z.shift) + 1, 0);
	uint64_t gmax = 0;
	std::vector<Run> runs;
	{
		double bc = 1e30;
		for (int k = 0; k < na; ++k) { GCK(cudaSetDevice(act[k]->id)); bc = std::min(bc, (tie_budget(Z) - hist.size() * 4.0) / 80.0); }
		uint64_t Bc = (uint64_t)std::max(65536.0, std::min(bc, (double)INT_MAX - 4096));
		struct Piece { size_t i; uint64_t p0, c; };
		std::vector<std::vector<Piece>> pcs(chunks.size());
		for (size_t i = 0; i < chunks.size(); ++i) {
			const uint64_t ti = uat[i + 1] - uat[i];
			for (uint64_t p0 = 0; p0 < ti; p0 += Bc) {
				pcs[i].push_back({i, p0, std::min(Bc, ti - p0)});
				runs.push_back({R.p + 10 * (uat[i] + p0), std::min(Bc, ti - p0)});
			}
		}
		std::vector<std::vector<uint64_t>> hk(na);
		std::vector<ull> gk(na, 0);
		std::atomic<size_t> next(0);
#pragma omp parallel num_threads(na)
		{
			const int k = omp_get_thread_num();
			if (k < na) {
				TieDev &D = *Z.dev[k];
				GCK(cudaSetDevice(D.G->id));
				DevMem MM; MM.dev = D.G->id;
				uint8_t *dU = (uint8_t*)MM.get(15 * Bc), *dE = (uint8_t*)MM.get(10 * Bc), *dR = (uint8_t*)MM.get(10 * Bc);
				uint64_t *a0 = (uint64_t*)MM.get(8 * Bc), *a1 = (uint64_t*)MM.get(8 * Bc), *b0 = (uint64_t*)MM.get(8 * Bc), *b1 = (uint64_t*)MM.get(8 * Bc);
				uint32_t *dh = (uint32_t*)MM.get(hist.size() * 4);
				ull *dg = (ull*)MM.get(8);
				size_t tb = sort_tmp<uint64_t, uint64_t>(Bc, Z.kb);
				void *tmp = MM.get(tb);
				if (!dU || !dE || !dR || !a0 || !a1 || !b0 || !b1 || !dh || !dg || !tmp) {
					fprintf(stderr, "[galn index] the tie stage: not enough device memory to convert the tied lists\n");
					exit(1);
				}
				dev_peak(D);
				GCK(cudaMemset(dh, 0, hist.size() * 4)); GCK(cudaMemset(dg, 0, 8));
				for (size_t i; (i = next++) < chunks.size();) {
					for (const Piece &pc : pcs[i]) {
						const uint8_t *src = Uc[i].data() + 15 * pc.p0;
						const uint64_t ti = uat[i + 1] - uat[i];
						const uint64_t next_g = pc.p0 + pc.c < ti ? ld40(Uc[i].data(), 3 * (pc.p0 + pc.c) + 2) : UINT64_MAX;
						GCK(cudaMemcpy(dU, src, 15 * pc.c, cudaMemcpyHostToDevice));
						conv_kernel<<<nblocks(pc.c), TPB>>>(dU, pc.c, next_g, dE, a0, b0, dh, Z.shift, dg);
						cub::DoubleBuffer<uint64_t> dk(a0, a1), dv(b0, b1);
						size_t t2 = tb;
						GCK(cub::DeviceRadixSort::SortPairs(tmp, t2, dk, dv, (int)pc.c, 0, Z.kb));
						pack_rec_kernel<<<nblocks(pc.c), TPB>>>(dk.Current(), dv.Current(), pc.c, dR);
						GCK(cudaGetLastError());
						GCK(cudaMemcpy(Z.A.p + 10 * (uat[i] + pc.p0), dE, 10 * pc.c, cudaMemcpyDeviceToHost));
						GCK(cudaMemcpy(R.p + 10 * (uat[i] + pc.p0), dR, 10 * pc.c, cudaMemcpyDeviceToHost));
					}
					std::vector<uint8_t>().swap(Uc[i]);
				}
				std::vector<uint32_t> h32(hist.size());
				GCK(cudaMemcpy(h32.data(), dh, hist.size() * 4, cudaMemcpyDeviceToHost));
				hk[k].assign(h32.begin(), h32.end());
				GCK(cudaMemcpy(&gk[k], dg, 8, cudaMemcpyDeviceToHost));
			}
		}
		for (int k = 0; k < na; ++k) {
			for (size_t j = 0; j < hist.size(); ++j) hist[j] += hk[k][j];
			gmax = std::max<uint64_t>(gmax, gk[k]);
		}
	}
	std::vector<std::vector<uint8_t>>().swap(Uc);
	Z.t_conv = galn_realtime() - t;
	t = galn_realtime();
	if (!Z.P.alloc(5 * u) || !Z.Hd.alloc(5 * u)) tie_fail("host allocation (P/Hd)");
	Z.t_alloc += galn_realtime() - t;
	t = galn_realtime();
	tie_merge(Z, runs, hist, u, Z.P.p, Z.Hd.p);
	R.release(); runs.clear();
	Z.t_merge = galn_realtime() - t;
	/* the depth the doubling needs: if positions s..e are tied and e + 1 is not, the LCP of suffix p with any other is
	 * at most 1 + the LCP of suffix p + 1, so it is below (e + 1 - p) + dnt (dnt: pass 1 left no suffix untied with
	 * an LCP of dnt or more). So every group is sorted once h reaches lrun + dnt (lrun: the longest run of consecutive
	 * tied positions). Epochs mark only the rounds up to there (correctness does not depend on it: the epochs go on
	 * while suffixes are active). */
	uint64_t lrun = 0;
	{
		t = galn_realtime();
		GCK(cudaSetDevice(act[0]->id));
		DevMem MR; MR.dev = act[0]->id;
		const uint64_t pc = (uint64_t)std::max(4096.0, std::min(tie_budget(Z) / 6.0, (double)(1ULL << 28)));
		uint8_t *dp = (uint8_t*)MR.get(5 * pc);
		ull *dout = (ull*)MR.get(24);
		if (!dp || !dout) tie_fail("device allocation (tied runs)");
		uint64_t carry = 0;
		for (uint64_t o = 0; o < u; o += pc) {
			const uint64_t c = std::min(pc, u - o);
			ull v[3] = {0, ULLONG_MAX, 0};
			GCK(cudaMemcpy(dp, Z.P.p + 5 * o, 5 * c, cudaMemcpyHostToDevice));
			GCK(cudaMemcpy(dout, v, 24, cudaMemcpyHostToDevice));
			tied_run_kernel<<<nblocks(c), TPB>>>(dp, c, dout);
			GCK(cudaGetLastError());
			GCK(cudaMemcpy(v, dout, 24, cudaMemcpyDeviceToHost));
			lrun = std::max<uint64_t>(lrun, v[0]);
			if (o && ld40(Z.P.p, o) == ld40(Z.P.p, o - 1) + 1) {   /* the run goes on from the previous piece */
				lrun = std::max<uint64_t>(lrun, carry + v[1]);
				carry = v[1] == c ? carry + c : c - v[2];
			} else carry = c - v[2];
		}
		GALN_VLOG("[galn-gpu-bwt] tie stage: longest run of tied positions %llu, untied below %llu symbols: every group sorted by depth %llu (%.2f s)\n",
		          (ull)lrun, (ull)dnt, (ull)(lrun + dnt), galn_realtime() - t);
	}
	t = galn_realtime();
	if (!Z.Upd.alloc(10 * u)) tie_fail("host allocation (head changes)");
	Z.t_alloc += galn_realtime() - t;
	/* ---- batch and slice sizes (the same on every GPU) ---- */
	uint64_t B = 0, S = 0;
	{
		double bud = 1e30, bud_real = 1e30;
		for (int k = 0; k < na; ++k) {
			GCK(cudaSetDevice(act[k]->id));
			bud = std::min(bud, tie_budget(Z));
			size_t fr, tot; GCK(cudaMemGetInfo(&fr, &tot));
			bud_real = std::min(bud_real, (double)fr - margin);
		}
		auto sizes = [&](double bb, uint64_t &Bo, uint64_t &So) {
			So = (uint64_t)std::max(4096.0, std::min(bb / 400.0, (double)(1ULL << 27)));
			double rest = bb - 30.0 * So - 16 * 8.0;
			Bo = (uint64_t)std::max(0.0, std::min(rest / (BATCH_BYTES + 2.0), (double)INT_MAX - 4096));   /* + CUB storage */
		};
		sizes(bud, B, S);
		if (B < gmax) {
			uint64_t Br, Sr;
			sizes(bud_real, Br, Sr);
			if (Br < gmax) {
				fprintf(stderr, "[galn index] %s: a group of %llu tied suffixes is larger than a GPU can sort at once (%llu): use a smaller --part-size\n",
				        galn_gpu_bwt_name ? galn_gpu_bwt_name : "this index", (ull)gmax, (ull)Br);
				exit(1);
			}
			GALN_VLOG("[galn-gpu-bwt] tie stage: batches of %llu (the largest group) instead of %llu\n", (ull)gmax, (ull)B);
			B = gmax;
		}
		if (B < 1) tie_fail("no device memory for a batch");
	}
	for (int k = 0; k < na; ++k) { GCK(cudaSetDevice(act[k]->id)); if (!Z.dev[k]->hb.alloc(HB_ENTRIES * 8)) tie_fail("host allocation"); }
	/* the first segments: chunks, cut at group starts into pieces of at most B */
	auto gstart = [&](uint64_t e) { return (ld40(Z.A.p, 2 * e + 1) >> 39 & 1) != 0; };
	std::vector<Seg> segs;
	for (size_t i = 0; i < chunks.size(); ++i) {
		uint64_t s = uat[i], e = uat[i + 1];
		while (e - s > B) {
			uint64_t cut = s + B;
			while (cut > s && !gstart(cut)) --cut;
			if (cut == s) tie_fail("a group larger than a batch");
			segs.push_back({s, cut - s});
			s = cut;
		}
		if (e > s) segs.push_back({s, e - s});
	}
	GALN_VLOG("[galn-gpu-bwt] tie stage: lists converted %.2f s, P/Hd merged %.2f s, host allocations %.2f s (%s); batches up to %llu, slices "
	          "of %llu, largest group %llu, %zu segments\n", Z.t_conv, Z.t_merge, Z.t_alloc, Z.A.pinned && Z.P.pinned ? "pinned" : "pageable",
	          (ull)B, (ull)S, (ull)gmax, segs.size());
	/* ---- epochs ---- */
	uint64_t a = u;
	int rounds = 0, epochs = 0;
	double t_p2 = 0;
	const char *env_k = getenv("GALN_GPU_BWT_ROUNDS");   /* testing: doubling rounds per pass 2 */
	Dev &D0 = *act[0];
	while (a) {
		/* the rounds' buffers go while the bitmap and pass 2 need the GPUs; the last epoch's Tq/Tr are done with */
		for (int k = 0; k < na; ++k) Z.dev[k]->M.release();
		Z.Tq.release(); Z.Tr.release(); Z.m = 0;
		GCK(cudaSetDevice(D0.id));
		double te = galn_realtime();
		const double havail = tie_host_avail();
		const double m_host = std::max(0.0, (havail - tie_host_reserve(havail)) / 20.0);   /* Tq/Tr 10 B and pass 2's runs 10 B per rank */
		/* the rounds still needed (h << nr >= lrun + dnt), at most 40; fewer if the marks do not fit (below) */
		int nr = 1;
		while (nr < 40 && (h << nr) < lrun + dnt) ++nr;
		if (env_k) nr = std::max(1, atoi(env_k));
		while (nr > 1 && (h << (nr - 1)) >= n) --nr;
		DevMem MK; MK.dev = D0.id;
		uint32_t *mark = (uint32_t*)MK.get(nmw * 4);
		if (!mark) { fprintf(stderr, "[galn index] the tie stage: the bitmap (%.1f GB) does not fit on GPU %d\n", nmw * 4 / 1e9, D0.id); exit(1); }
		/* streaming buffers on device 0 for the marks */
		uint64_t Sb;
		uint8_t *sbuf;
		{
			double bb = tie_budget(Z);
			Sb = (uint64_t)std::max(4096.0, std::min(bb / 12.0, (double)(1ULL << 28)));
			sbuf = (uint8_t*)MK.get(10 * Sb);
			if (!sbuf) tie_fail("streaming buffer");
		}
		ull *dcnt = (ull*)MK.get(8);
		uint32_t *dh = (uint32_t*)MK.get(hist.size() * 4);
		ull *bc = (ull*)MK.get(NBUCKET * 8);
		if (!dcnt || !dh || !bc) tie_fail("device allocation (marks)");
		dev_peak(*Z.dev[0]);
		uint64_t m = 0;
		std::vector<uint64_t> want(chunks.size()), at(chunks.size());
		HostBuf R2;
		bool p2ok = false;
		for (;;) {
			GCK(cudaMemset(mark, 0, nmw * 4));
			for (const Seg &s : segs)
				for (uint64_t o = 0; o < s.len; o += Sb) {
					uint64_t c = std::min(Sb, s.len - o);
					GCK(cudaMemcpy(sbuf, Z.A.p + 10 * (s.off + o), 10 * c, cudaMemcpyHostToDevice));
					mark_ooc_kernel<<<nblocks(c), TPB>>>(sbuf, c, h, nr, n, mark);
				}
			for (uint64_t o = 0; o < u; o += 2 * Sb) {
				uint64_t c = std::min(2 * Sb, u - o);
				GCK(cudaMemcpy(sbuf, Z.P.p + 5 * o, 5 * c, cudaMemcpyHostToDevice));
				unmark_kernel<<<nblocks(c), TPB>>>(sbuf, c, mark);
			}
			GCK(cudaMemset(dcnt, 0, 8));
			popc_kernel<<<nblocks(nmw), TPB>>>(mark, nmw, dcnt);
			GCK(cudaGetLastError());
			m = dval(dcnt);
			if (m > m_host) {
				if (nr == 1)
					tie_too_big(u, n, l_pac, 1.25 * n + 30.0 * u, 20.0 * m + tie_host_reserve(havail), havail,
					            " (the ranks one doubling round looks up, 20 B each)");
				/* the marks grow about linearly with the rounds */
				nr = std::max(1, std::min(nr - 1, (int)(0.95 * nr * m_host / (double)m)));
				continue;
			}
			bool fits = true;
			if (m) {
				GCK(cudaMemset(bc, 0, NBUCKET * 8));
				mark_bucket_kernel<<<nblocks(nmw), TPB>>>(D0.X.T, mark, nmw, n, bc);
				GCK(cudaGetLastError());
				std::vector<ull> mb(NBUCKET);
				GCK(cudaMemcpy(mb.data(), bc, NBUCKET * 8, cudaMemcpyDeviceToHost));
				uint64_t s = 0;
				for (size_t i = 0; i < chunks.size(); ++i) {
					uint64_t w = 0;
					for (uint64_t b = chunks[i].b0; b < chunks[i].b1; ++b) w += mb[b];
					want[i] = w; at[i] = s; s += w;
				}
				if (s != m) tie_fail("marked suffixes outside the chunks");
				if (!R2.alloc(10 * m)) tie_fail("host allocation (pass 2)");
				double tp = galn_realtime();
				p2ok = tie_pass2(Z, chunks, C, tmp_bytes, mark, nmw, want, at, R2.p);
				if (p2ok) t_p2 += galn_realtime() - tp;
				else R2.release();
				fits = p2ok;
			} else p2ok = true;
			if (fits) break;
			if (nr == 1) {
				fprintf(stderr, "[galn index] %s: the tie stage's pass 2 cannot stage the %llu ranks of a chunk on any GPU: use a smaller --part-size\n",
				        galn_gpu_bwt_name ? galn_gpu_bwt_name : "this index", (ull)*std::max_element(want.begin(), want.end()));
				exit(1);
			}
			nr = std::max(1, nr / 2);
		}
		/* Tq/Tr: pass 2's runs merged by position (histogram of the marks) */
		Z.m = m;
		double tq = galn_realtime();
		if (m) {
			GCK(cudaSetDevice(D0.id));
			GCK(cudaMemset(dh, 0, hist.size() * 4));
			mark_hist_kernel<<<nblocks(nmw), TPB>>>(mark, nmw, Z.shift, dh);
			GCK(cudaGetLastError());
			std::vector<uint32_t> h32(hist.size());
			GCK(cudaMemcpy(h32.data(), dh, hist.size() * 4, cudaMemcpyDeviceToHost));
			MK.release();
			std::vector<uint64_t> mh(h32.begin(), h32.end());
			std::vector<Run> r2;
			for (size_t i = 0; i < chunks.size(); ++i) if (want[i]) r2.push_back({R2.p + 10 * at[i], want[i]});
			if (!Z.Tq.alloc(5 * m) || !Z.Tr.alloc(5 * m)) tie_fail("host allocation (Tq/Tr)");
			tie_merge(Z, r2, mh, m, Z.Tq.p, Z.Tr.p);
			R2.release();
		}
		MK.release();
		Z.t_tq += galn_realtime() - tq;
		/* the rounds' buffers and slices */
		tie_slices(Z, S);
		for (int k = 0; k < na; ++k) {
			TieDev &D = *Z.dev[k];
			GCK(cudaSetDevice(D.G->id));
			if (!tie_dev_alloc(D, B, S, Z.kb)) {
				fprintf(stderr, "[galn index] the tie stage: batch buffers (%llu) do not fit on GPU %d\n", (ull)B, D.G->id);
				exit(1);
			}
			D.xs = (uint64_t*)D.M.get(Z.xs.size() * 8); D.jb = (uint64_t*)D.M.get(Z.xs.size() * 8);
			if (!D.xs || !D.jb) tie_fail("device allocation (slices)");
			GCK(cudaMemcpy(D.xs, Z.xs.data(), Z.xs.size() * 8, cudaMemcpyHostToDevice));
			GCK(cudaMemset(D.ctr, 0, 16 * 8));
			GCK(cudaMemset(D.ctr + 3, 0xff, 8));
		}
		GCK(cudaSetDevice(D0.id));
		Z.t_epoch += galn_realtime() - te;
		++epochs;
		GALN_VLOG("[galn-gpu-bwt] tie stage epoch %d: %llu active, h=%llu, %d round(s), %llu looked-up ranks, %zu slices, %.2f s\n", epochs,
		          (ull)a, (ull)h, nr, (ull)m, Z.sl.size(), galn_realtime() - te);
		/* ---- rounds ---- */
		for (int r = 0; r < nr && a; ++r) {
			double tr = galn_realtime();
			/* batches of whole groups: about a / na each, at most B */
			const uint64_t target = std::min<uint64_t>(B, std::max<uint64_t>((a + na - 1) / na, std::min<uint64_t>(B, 1u << 20)));
			std::vector<Batch> bs;
			{
				Batch cur;
				uint64_t loff = 0;
				for (Seg s : segs) {
					while (s.len) {
						uint64_t room = target - cur.b;
						if (s.len <= room) { cur.segs.push_back(s); cur.b += s.len; s.len = 0; break; }
						uint64_t cut = s.off + room;
						while (cut > s.off && !gstart(cut)) --cut;
						if (cut == s.off) {
							if (cur.b) { cur.loff = loff; loff += cur.b; bs.push_back(cur); cur = Batch(); continue; }
							/* a group longer than the target: up to the next group start (at most B) */
							cut = s.off + room + 1;
							while (cut < s.off + s.len && !gstart(cut)) ++cut;
							if (cut - s.off > B) tie_fail("a group larger than a batch");
						}
						cur.segs.push_back({s.off, cut - s.off}); cur.b += cut - s.off;
						s.len -= cut - s.off; s.off = cut;
						cur.loff = loff; loff += cur.b; bs.push_back(cur); cur = Batch();
					}
				}
				if (cur.b) { cur.loff = loff; loff += cur.b; bs.push_back(cur); }
				if (loff != a) tie_fail("batches");
			}
			std::atomic<size_t> next(0);
#pragma omp parallel num_threads(na)
			{
				const int k = omp_get_thread_num();
				if (k < na) {
					TieDev &D = *Z.dev[k];
					GCK(cudaSetDevice(D.G->id));
					for (size_t i; (i = next++) < bs.size();) tie_batch(Z, D, bs[i], h);
					GCK(cudaDeviceSynchronize());
				}
			}
			uint64_t kept = 0, nupd = 0;
			std::vector<Seg> ns;
			for (const Batch &b : bs) {
				if (b.kept) ns.push_back({b.segs[0].off, b.kept});
				kept += b.kept; nupd += b.nupd;
			}
			double ta = galn_realtime();
			tie_apply(Z, bs);
			Z.t_apply += galn_realtime() - ta;
			GALN_VLOG("[galn-gpu-bwt] tie stage round %d: h=%llu, %llu active in %zu batches, %llu final, %llu head changes, %.2f s (merge into Hd %.2f s)\n",
			          rounds + 1, (ull)h, (ull)a, bs.size(), (ull)(a - kept), (ull)nupd, galn_realtime() - tr, galn_realtime() - ta);
			segs.swap(ns);
			a = kept;
			h <<= 1;
			++rounds;
			Z.t_rounds += galn_realtime() - tr;
			if (h >= (1ULL << 41) && a) { fprintf(stderr, "[galn index] internal error: prefix doubling did not finish\n"); exit(4); }
		}
		for (int k = 0; k < na; ++k) {
			TieDev &D = *Z.dev[k];
			GCK(cudaSetDevice(D.G->id));
			ull v[5];
			GCK(cudaMemcpy(v, D.ctr, 40, cudaMemcpyDeviceToHost));
			Z.err_total += v[4];
			Z.prim = std::min<uint64_t>(Z.prim, v[3]);
		}
		GCK(cudaSetDevice(D0.id));
		if (Z.err_total) { fprintf(stderr, "[galn index] internal error: %llu ranks not found\n", (ull)Z.err_total); exit(4); }
	}
	double tup = 0, tjoin = 0, gpeak = 0;
	for (int k = 0; k < na; ++k) { tup += Z.dev[k]->t_up; tjoin += Z.dev[k]->t_join; gpeak = std::max(gpeak, Z.dev[k]->peak); }
	for (int k = 0; k < na; ++k) { GCK(cudaSetDevice(act[k]->id)); Z.dev[k]->M.release(); Z.dev[k]->hb.release(); }
	GCK(cudaSetDevice(D0.id));
	GALN_VLOG("[galn-gpu-bwt] tie stage: %llu tied suffixes in %d rounds, %d epochs, %.2f s (convert %.2f, merge P/Hd %.2f, epoch starts %.2f "
	          "incl. pass 2 %.2f and Tq/Tr %.2f, rounds %.2f: batches %.2f GPU-s incl. joins %.2f, Hd merges %.2f; host allocations %.2f); "
	          "GPU peak %.1f GB, host peak (process) %.1f GB\n", (ull)u, rounds, epochs, galn_realtime() - t_all, Z.t_conv, Z.t_merge, Z.t_epoch, t_p2,
	          Z.t_tq, Z.t_rounds, tup, tjoin, Z.t_apply, Z.t_alloc, gpeak / 1e9, tie_vmhwm() / 1e9);
	st.rounds = rounds; st.epochs = epochs; st.h = h; st.t_p2 = t_p2; st.prim = Z.prim;
	return st;
}

}  // namespace
