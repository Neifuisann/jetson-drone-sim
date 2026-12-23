/* Parameter flash of the Kakute H7 on the laptop: PX4's own flashfs32.c on emulated flash (32-byte rows, 128 KB erase, a row can be
 * written only once). Counts erases outside boot, and cuts the power at every write and erase. Run: run.sh [<PX4 tree>]
 * Why: an erase halts the FC for about 1 s; after a landing the ESCs then drop out until the battery is unplugged (docs/gotchas.md). */
#include <sys/mman.h>
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <errno.h>
#include <sys/types.h>
#define BASE 0x081C0000u
#define SEC (128u * 1024u)
static int erases, bad_write, ops, cut_at = -1;
static jmp_buf cut;
static void op(void) { if (cut_at >= 0 && ops++ == cut_at) { longjmp(cut, 1); } }
ssize_t up_progmem_getpage(size_t a) { return (a - 0x08000000u) / 32; }
size_t up_progmem_pagesize(size_t p) { (void)p; return 32; }
size_t up_progmem_erasesize(size_t b) { (void)b; return SEC; }
_Bool up_progmem_isuniform(void) { return 1; }
ssize_t up_progmem_eraseblock(size_t b) { op(); erases++; memset((void *)(uintptr_t)(0x08000000u + b * SEC), 0xff, SEC); return SEC; }
ssize_t up_progmem_write(size_t a, const void *buf, size_t n)
{
	if (a % 32) { bad_write++; return -EINVAL; }
	for (size_t i = 0; i < n; i += 32) {
		op();
		size_t k = n - i < 32 ? n - i : 32;
		for (int j = 0; j < 32; j++) { if (((uint8_t *)a)[i + j] != 0xff) { bad_write++; return -EIO; } }
		memcpy((void *)(a + i), (const uint8_t *)buf + i, k);
	}
	return n;
}
#include "flashfs32.c"
static sector_descriptor_t one[] = {{15, SEC, 0x081E0000}, {0, 0, 0}}, two[] = {{15, SEC, 0x081E0000}, {14, SEC, 0x081C0000}, {0, 0, 0}};
static int save(int n, int len) { uint8_t *b; size_t s = len; if (parameter_flashfs_alloc(parameters_token, &b, &s)) { return -1; }
	memset(b, n & 0x7f, len); int r = parameter_flashfs_write(parameters_token, b, len); parameter_flashfs_free(); return r; }
static int load(void) { uint8_t *b; size_t s; return parameter_flashfs_read(parameters_token, &b, &s) < 0 ? -1 : b[s / 2]; }
static int run(sector_descriptor_t *m, int len, int per_boot, int boots, int *at_boot)
{
	int late = 0, n = 1; *at_boot = 0; memset((void *)(uintptr_t)BASE, 0xff, 2 * SEC);
	memset((void *)(uintptr_t)BASE, 0x5a, 4096);              /* rest of an older, larger firmware in sector 14 */
	erases = 0; parameter_flashfs_init(m, NULL, 0); save(n, len);
	for (int b = 0; b < boots; b++) {
		erases = 0; if (parameter_flashfs_init(m, NULL, 0) < 0 || load() != (n & 0x7f)) { printf("LOST after boot %d\n", b); exit(1); }
		*at_boot += erases; erases = 0;
		for (int i = 0; i < per_boot; i++) { n++; if (save(n, len) < 0 || load() != (n & 0x7f)) { printf("SAVE FAILED\n"); exit(1); } }
		late += erases;
	}
	return late;
}
int main(void)
{
	if (mmap((void *)(uintptr_t)BASE, 2 * SEC, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED) { perror("mmap"); return 2; }
	int fail = 0, len = 20800, ab;
	for (int k = 1; k <= 9; k++) {
		int a = run(one, len, k, 200, &ab), ab1 = ab, b = run(two, len, k, 200, &ab);
		printf("%d saves per boot, 200 boots: erases after boot, one sector %3d (at boot %3d), two sectors %3d (at boot %3d)\n", k, a, ab1, b, ab);
		if (k <= 6 && b) { fail = 1; }
	}
	/* power cut at every write and erase of one boot, for every fill level. What is lost here must not get worse with the spare sector */
	int lost[2] = {0, 0}, cuts[2] = {0, 0};
	for (int v = 0; v < 2; v++) {
		sector_descriptor_t *m = v ? two : one;
		for (int k = 1; k <= 13; k++) {
			for (int c = 0;; c++) {
				cut_at = -1; run(m, len, 1, 1, &ab);
				for (int i = 0; i < k; i++) { save(60 + i, len); }
				int before = load(); volatile int done = 0; ops = 0; cut_at = c;
				if (!setjmp(cut)) { parameter_flashfs_init(m, NULL, 0); done = 1; }
				cut_at = -1; if (done) { break; }
				cuts[v]++; parameter_flashfs_free(); parameter_flashfs_init(m, NULL, 0); if (load() != before) { lost[v]++; }
			}
		}
		printf("%s: power cut at %d points of a boot, 13 fill levels: parameters lost at %d\n", v ? "two sectors" : "one sector ", cuts[v], lost[v]);
	}
	if (lost[1] > lost[0]) { fail = 1; }
	printf("writes over used flash: %d\n", bad_write);
	return fail || bad_write;
}
