# Detailed plan: OpenCL mxm: port SortAndCombine.cuh (task #267)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/267-sort-and-combine`, created from `mxm-opencl` (see `git-workflow`).

This increment ports `GALATIC/include/device/SortAndCombine.cuh` into spla's
OpenCL mxm module. It is tracked as task #267 and attached to hub #251 as a sub-issue.
The task delivers a reusable kernel module, a host wrapper and dedicated tests; it
does not wire the module into the SpGEMM or merge kernels yet.

### S1: Block-radix sort kernel module [done 2b06e502]

**Code:** add `src/opencl/kernels/sort_and_combine.cl` with a reusable, stable,
block-local, in-place radix sort for paired keys/values and the production
entry point `spla_sac_sort_kernel`; specialize keys for 32 and 64 bits with
`SAC_KEY_BITS`, use `SAC_THREADS`, `SAC_ELEMENTS_PER_THREAD`, `SAC_VALUE_TYPE`
and runtime `sort_bits`; add the generated header
`src/opencl/generated/auto_sort_and_combine.hpp` via `python3 ./generate.py`
(never edited by hand). Add `src/opencl/cl_sort_and_combine.hpp` in
`spla::cl_mxm` with `SortAndCombineConfig`, `SortAndCombineSortBuffers`,
`sac_key_bytes()`, `sac_tile_slots()`, `sac_radix_local_bytes()`,
`validate_sort_and_combine_config()` and `sort_and_combine_sort()`. Register the
host header in `SRC_OPENCL` in `CMakeLists.txt`. Reuse `LM_ADDR`/`LM_SIZE`,
`CLProgramBuilder`, `CLAccelerator` limits, `CLAlloc`, cached programs and
`spla::Status`.

**Tests:** add `tests/test_opencl_sort_and_combine.cpp` registered as
`test_opencl_sort_and_combine` inside `if (SPLA_BUILD_OPENCL)` in
`tests/CMakeLists.txt`, with the same private include dirs as the other mxm
tests. The test builds buffers, calls `sort_and_combine_sort()` and compares the
read-back buffers with a CPU reference, matching the internal-kernel wrapper
test pattern. Cover config validation, local-memory accounting, 32-bit and
64-bit keys, full-width and reduced `sort_bits`, duplicate keys, invalid
sentinel keys, values following keys, stable tie order, and blocked output
arrangement. Expected arrays are computed by a plain CPU stable radix reference
independent of the kernel.

**Docs:** this file is the record of the internal contract and the user
guidance; no public API is introduced, so no Doxygen/README/Python doc update is
required. The `.cl` source and its generated header are the single source of
truth for the kernel code.

**Spec:**
- Preserve CUB `BlockRadixSort` semantics: ascending, stable, in-place on
  key/value registers, blocked output, `RADIX_BITS = 4`, LSB-first passes,
  `ceil(sort_bits / 4)` passes, and sorting only bits `[0, sort_bits)` while
  leaving the remaining stored key bits intact.
- Compute the rank from a block-wide per-digit histogram: `rank = global
  prefix count of all smaller digits + count of the same digit in earlier
  threads + count of the same digit earlier in this thread`. Keep CUB's
  4-bit radix digits, LSB-first passes and packed 16-bit per-thread counters;
  scatter keys and values by rank into a padded local exchange array, then
  read them back in blocked order. This is equivalent to CUB's stable
  ascending `BlockRadixSort` ordering (see the S1 rank design note below).
- Local scratch is a union of radix per-digit counters, key/value exchange
  slots, inclusive-scan buffers and the boundary array; host sizing uses the
  exact aligned maximum and the same `LM_ADDR`/`LM_SIZE` padding as the kernel.
- With `sort_bits < key_bits`, callers must keep every bit consulted by
  `SAC_SAME_ROW` and `SAC_SAME_ELEMENT` inside `[0, sort_bits)`; this matches
  GALATIC's `colBits + rowBits` sort-width precondition.
- Host validation requires an accelerator, key width of exactly 32 or 64 bits,
  positive power-of-two `threads` and `elements_per_thread`,
  `threads <= get_max_wgs()`, `sort_bits` within the key width, exchange/local
  memory within `get_max_local_mem()`, and buffer sizes of exactly
  `threads * elements_per_thread`.
- `spla_sac_sort_kernel` is the production sort entry point; it writes sorted
  keys and values to global buffers and has no test-only op selector.

### S2: Combine state and inclusive scan [done 34e1bdb7]

**Code:** extend `sort_and_combine.cl` with `SacEntry` (`state`, `index`,
`value`), `spla_sac_memoffset()`, `SAC_ADD_VALUES`, `SAC_ADDITIVE_IDENTITY`,
`SAC_SAME_ELEMENT`, `SAC_SAME_ROW` macro bindings, boundary marker creation,
the non-commutative inclusive scan, the returned result count and the production
entry point `spla_sac_combine_kernel`; extend `cl_sort_and_combine.hpp` with
combine buffers, `sac_scan_local_bytes()`, alignment-aware
`sac_local_memory_bytes()`, `validate_sort_and_combine_count()` and
`sort_and_combine_combine()`; regenerate the generated header. Keep the CMake
registration from S1.

**Tests:** extend `tests/test_opencl_sort_and_combine.cpp` with CPU reference
cases for raw state bits (`0x1`, `0x10000`, `0x20003`, memoffset/rowcount bits),
combined values, result count, and write-out order. Cover duplicates inside one thread,
duplicates across thread boundaries, row boundaries across threads, invalid
padding keys with additive-identity values, `sort_bits < key width`, 32-bit and
64-bit keys, and at least two different add operations (ordinary addition and
min-plus) supplied through `CLProgramBuilder::add_op`. Exercise
`spla_sac_sort_and_combine_entries()` from a test-local kernel and compare its
output with the split sort/combine path.

**Docs:** this file is the record of the internal contract; no public API is
introduced, so no Doxygen/README/Python doc update is required.

**Spec:**
- Preserve `CombResult` state encoding exactly: bit 0 `isResult`, bits 1-15
  `memoffset + 1`, bit 16 `isRowend`, bits 17+ `rowcount`; a boundary entry is
  created with `(endRow ? 0x10000 : 0) | (endElement ? 0x20003 : 0)`.
- Boundary markers are computed after sorting: for each blocked item compare
  its key with the next key, and for each thread's last item compare with the
  first key of the next thread; thread `THREADS` holds the sentinel `~0` so
  trailing invalid keys do not create results.
- Preserve `CombinerOp` exactly: `newastate = !sameRow(a.index, b.index) ?
  (a.state & 0xFFFE) : (a.state & 0xFFFEFFFE)`; value =
  `SAC_ADD(sameElement(a.index, b.index) ? a.value : additive_identity,
  b.value)`; index = `b.index`; state = `newastate + b.state`; operand order is
  `op(prefix, current)`.
- Preserve CUB `BlockScan` behavior for multiple items per thread: thread-local
  inclusive reduction, block-wide inclusive scan of thread aggregates with an
  additive-identity seed, then thread-local inclusive scan; input and output
  alias the same entry array and every thread receives the block aggregate.
- Return `accumulate.memoffset() + 1` as the result count, exactly as in
  GALATIC, and reject configurations whose count cannot fit in 15 bits only
  when validating test inputs, not by changing the encoding.
- The semiring add operation and additive identity are supplied as compile-time
  macros through `CLProgramBuilder`; the two predicates are supplied as
  compile-time macros defined by the calling kernel or by the production entry
  point.

## Design Notes (discovered during planning)

### SortAndCombine scope and bindings

User guidance recorded verbatim on task #267:

- "Reusable module + host wrapper + tests (Recommended)"
- "Compile-time macros via host wrapper (Recommended)"
- "Both 32-bit and 64-bit (Recommended)"

The OpenCL C 1.2 port therefore uses compile-time macros for type and operation
specialization, mirrors GALATIC's CUB block primitives instead of substituting
spla's device-wide sort/scan kernels, and covers both `SortType` widths used by
GALATIC.

### SortAndCombine test entry point pattern

User guidance recorded verbatim on task #267:

- "Test like it was done before. Not see on a_row_storage testing. Follow pattern from other kernels."

The module therefore exposes `spla_sac_sort_kernel` as its production sort
entry point, compiled from the generated source by `sort_and_combine_sort()`,
and tests call that wrapper as internal-kernel wrapper tests do elsewhere. No
`*_test_kernel` or test-only op selector is kept in the production `.cl`.

### Device helper reuse

The reusable implementation lives in `src/opencl/kernels/sort_and_combine_device.cl`
as OpenCL device helpers. `spla_sac_sort_and_combine_entries()` sorts the
per-thread register arrays and then builds/scan-combines entries in the same
work group, returning `memoffset + 1` exactly like GALATIC's
`SortAndCombiner::combine()`. `sort_and_combine.cl` keeps the standalone sort
and combine kernels as thin host-testable entry points. Future mxm kernels can
include the device source and call the helper directly with their own local
scratch, predicates, and semiring op; no device-side kernel launch is needed.

### S1 rank computation

CUB's generic `BlockRadixRank` packs 16-bit counters for digits `[8i, 8i+8)`
into one 32-bit word and propagates the low half into the high half through
`PrefixCallBack`. A direct copy of that packed exclusive-scan path was tried
first: `prefixes[i]` counted only earlier equal digits in the thread, the scan
added the block aggregate shifted left by 16 bits, and
`rank = thread_prefix + block_prefix`. On `sort_32bit_full_width` this produced
duplicate destinations and lost keys, for example ranks
`[9, 1, 15, 5, ...]` mapped all four items of one thread into occupied slots.
The root cause is that for `RADIX_BITS = 4` the smaller digits of an upper-half
digit (e.g. digit 8 before digit 9) are not all represented by the propagated
low-half total, so that prefix cannot by itself order all digits globally.

The implemented equivalent keeps the 16-bit packed per-thread counters but
stores each digit's count in a local `digits[16][THREADS]` array. A stable
destination is then computed as:

- `global_prefix[d]` — total count of all digits `< d` across the whole block;
- `same_prefix[d]` — count of digit `d` in threads with a smaller blocked index;
- `prefixes[i]` — count of digit `d` earlier in the current thread.

`rank = global_prefix[d] + same_prefix[d] + prefixes[i]` reproduces CUB's
observable stable ascending order without relying on the packed half carry.
All 7 S1 sort tests pass with this design, including duplicate keys, ascending
tie order, reduced `sort_bits`, 64-bit keys and padded exchange slots.
