/* parts.h: galn index of a reference of more bases than the part size: a multi-part index (parts.c; formats
 * and rules in src/multipart.h). */
#ifndef GALN_PARTS_H
#define GALN_PARTS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
	const char *prefix, *fa, *threads, *algo;   /* -p (set), the FASTA, -t, -a gpu|gpu-lowmem */
	int cpu, verbose, force;                     /* -a cpu, -v, --force */
	int64_t part_size;                           /* --part-size; 0: none (one index, as 0.2.7) */
	int part_size_given;                         /* --part-size was given; if not, galn_index_run sets part_size
	                                                from the GPU memory, or from the plan of a resumed build */
} galn_index_opt_t;

/* The 0.2.7 index of fa under prefix (of bytes START:END of fa only, if range is not NULL): the builder main of
 * -a, in this process, with exactly the arguments 0.2.7 gives it (galn_index.c) */
int galn_index_build(const galn_index_opt_t *o, const char *fa, const char *prefix, const char *range);

/* galn index after the options: one index exactly as 0.2.7, or a multi-part index (parts.c). Returns the exit code. */
int galn_index_run(const galn_index_opt_t *o);

#ifdef __cplusplus
}
#endif

#endif
