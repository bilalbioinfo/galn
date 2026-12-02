/* galn_index.c: `galn index`, the front end of the G-ALN index builders.
 *
 *   galn index [-a auto|gpu|gpu-lowmem|cpu] [-p prefix] [-t threads] [-v] <in.fasta>
 *
 * Writes <prefix>.{pac,ann,amb,bwt,sa}, byte-identical to `bwa index` (BWA 0.7.19): the BWT of a text is
 * unique, so every builder gives the same files.
 *   -a auto        (default) the first GPU builder that fits: gpu, then gpu-lowmem; if neither fits,
 *                  galn index stops and asks for -a cpu
 *   -a gpu         libcubwt up to about 2^31 symbols, longer texts galn_gpu_bwt_ranks (a rank per position)
 *   -a gpu-lowmem  galn_gpu_bwt: 2-bit text and a bitmap on each GPU, passes over all GPUs
 *   -a cpu         CPU-only builder (libsais64, no GPU needed); --cpu is the same
 * bwa's -a is, bwtsw and rb2 are accepted and mean auto. The prefix defaults to the FASTA file name, as in bwa index.
 *
 * A reference of more than --part-size bases becomes a multi-part index: <prefix>.plan and one such index per part,
 * <prefix>.pNN.* (parts.c). Without --part-size the part size comes from the smallest GPU's memory, at most
 * GALN_PART_BASES (idxcommon.h; galn_index_run, parts.c). --part-size none: one index, as 0.2.7.
 * The hidden option --part-range START:END builds one part (bytes START:END of the FASTA); parts.c runs it, with the
 * hidden --part-parent PID (its pid: the part stops at once if galn died before the part could follow it).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <sys/prctl.h>
#include "multipart.h"
#include "parts.h"

int galn_index_gpu_main(int argc, char *argv[]);   /* gpu_index.cu */
int galn_index_cpu_main(int argc, char *argv[]);   /* cpu_ref.c */

static int index_usage(void)
{
    fprintf(stderr,
        "\nUsage:   galn index [-a STR] [-p prefix] [-t threads] [-v] <in.fasta>\n\n"
        "Options: -a STR   index builder [auto]:\n"
        "                    auto        the fastest that fits in GPU memory: gpu, then gpu-lowmem\n"
        "                    gpu         fastest, but needs more memory\n"
        "                    gpu-lowmem  for large references\n"
        "                    cpu         CPU only (no GPU)\n"
        "         -p STR   prefix of the index files [same as the FASTA file name]\n"
        "         -t INT   CPU threads for the CPU parts [all available]\n"
        "         -v       print the time of each step\n"
        "         --part-size SIZE  a reference of more bases than SIZE becomes a multi-part index: <prefix>.plan\n"
        "                  and one index per part, <prefix>.pNN.*; K/M/G/T = 1e3/1e6/1e9/1e12, or none for one\n"
        "                  index as before [from the GPU memory, at most 70G]\n"
        "         --force  remove the index files of this prefix first (a multi-part index and its parts, or a\n"
        "                  single index) and build anew; without it, a multi-part build resumes\n\n");
    return 1;
}

int galn_index_build(const galn_index_opt_t *o, const char *fa, const char *prefix, const char *range)
{
    char *av[14]; int ac = 0;
    av[ac++] = (char*)(o->cpu? "galn-index-cpu" : "galn-index-gpu");
    if (o->threads) { av[ac++] = (char*)"-t"; av[ac++] = (char*)o->threads; }
    if (o->verbose) av[ac++] = (char*)"-v";
    if (o->algo && !o->cpu) { av[ac++] = (char*)"-A"; av[ac++] = (char*)o->algo; }
    if (range) { av[ac++] = (char*)"-R"; av[ac++] = (char*)range; }
    av[ac++] = (char*)"-f"; av[ac++] = (char*)fa;
    av[ac++] = (char*)prefix;
    av[ac] = NULL;
    optind = 1;
    return o->cpu? galn_index_cpu_main(ac, av) : galn_index_gpu_main(ac, av);
}

int galn_index(int argc, char *argv[])
{
    galn_index_opt_t o = {0};
    const char *range = NULL;
    long parent = 0;
    o.part_size = GALN_PART_BASES;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "-p") && i + 1 < argc) o.prefix = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) o.threads = argv[++i];
        else if (!strcmp(argv[i], "--cpu")) o.cpu = 1;
        else if (!strcmp(argv[i], "-v")) o.verbose = 1;
        else if (!strcmp(argv[i], "-a") && i + 1 < argc) {
            const char *a = argv[++i];
            if (!strcmp(a, "cpu")) o.cpu = 1;
            else if (!strcmp(a, "gpu") || !strcmp(a, "gpu-lowmem")) o.algo = a;
            else if (strcmp(a, "auto") && strcmp(a, "is") && strcmp(a, "bwtsw") && strcmp(a, "rb2")) {
                fprintf(stderr, "[galn index] unknown builder -a %s\n", a);
                return index_usage();
            }
        }
        else if (!strcmp(argv[i], "--part-size")) {
            if (i + 1 == argc || galn_parse_size(argv[i + 1], &o.part_size) < 0) {
                fprintf(stderr, "[galn index] --part-size needs a number of bases, e.g. 70G, 1.2G or 1500000, or none\n");
                return index_usage();
            }
            o.part_size_given = 1;
            ++i;
        }
        else if (!strcmp(argv[i], "--force")) o.force = 1;
        else if (!strcmp(argv[i], "--part-range") && i + 1 < argc) range = argv[++i];
        else if (!strcmp(argv[i], "--part-parent") && i + 1 < argc) parent = atol(argv[++i]);
        else if (argv[i][0] == '-') { fprintf(stderr, "[galn index] unknown option %s\n", argv[i]); return index_usage(); }
        else if (!o.fa) o.fa = argv[i];
        else return index_usage();
    }
    if (!o.fa) return index_usage();
    if (!o.prefix) o.prefix = o.fa;
    if (range) {   /* a child of parts.c: dies with it */
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (parent > 0 ? (long)getppid() != parent : getppid() == 1) return 1;   /* galn died before the prctl */
        return galn_index_build(&o, o.fa, o.prefix, range);
    }
    return galn_index_run(&o);
}
