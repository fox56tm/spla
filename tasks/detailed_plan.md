# Detailed plan: OpenCL mxm: port SortAndCombine.cuh (task #267)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/267-sort-and-combine`, created from `mxm-opencl` (see `git-workflow`).

This increment ports `GALATIC/include/device/SortAndCombine.cuh` into spla's
OpenCL mxm module. It is tracked as task #267 and attached to hub #251 as a sub-issue.
The task delivers a reusable kernel module, a host wrapper and dedicated tests; it
does not wire the module into the SpGEMM or merge kernels yet.

### S1: Block-radix sort kernel module [pending]

**Code:** add `src/opencl/kernels/sort_and_combine.cl` with a reusable, stable,
block-local, in-place radix sort for paired keys/values; specialize keys for 32
and 64 bits with `SAC_KEY_BITS`, use `SAC_THREADS`, `SAC_ELEMENTS_PER_THREAD`,
`SAC_VALUE_TYPE` and runtime `sort_bits`; add the generated header
`src/opencl/generated/auto_sort_and_combine.hpp` via `python3 ./generate.py`
(never edited by hand). Add `src/opencl/cl_sort_and_combine.hpp` in
`spla::cl_mxm` with `SortAndCombineConfig`, `SortAndCombineTestOp::Sort`,
sort-test buffers, `sac_key_bytes()`, `sac_tile_slots()`,
`sac_radix_local_bytes()`, `validate_sort_and_combine_config()` and
`run_sort_and_combine_test()`. Register the host header in `SRC_OPENCL` in
`CMakeLists.txt`. Reuse `LM_ADDR`/`LM_SIZE`, `CLProgramBuilder`,
`CLAccelerator` limits, `CLAlloc`, cached programs and `spla::Status`.

**Tests:** add `tests/test_opencl_sort_and_combine.cpp` registered as
`test_opencl_sort_and_combine` inside `if (SPLA_BUILD_OPENCL)` in
`tests/CMakeLists.txt`, with the same private include dirs as the other mxm
tests. Cover config validation, local-memory accounting, 32-bit and 64-bit
keys, full-width and reduced `sort_bits`, duplicate keys, invalid sentinel
keys, values following keys, stable tie order, and blocked output arrangement.
Expected arrays are computed by a plain CPU stable radix reference independent
of the kernel.

**Docs:** this file is the record of the internal contract and the user
guidance; no public API is introduced, so no Doxygen/README/Python doc update is
required. The `.cl` source and its generated header are the single source of
truth for the kernel code.

**Spec:**
- Preserve CUB `BlockRadixSort` semantics: ascending, stable, in-place on
  key/value registers, blocked output, `RADIX_BITS = 4`, LSB-first passes,
  `ceil(sort_bits / 4)` passes, and sorting only bits `[0, sort_bits)` while
  leaving the remaining stored key bits intact.
- Preserve CUB's rank mechanism: per-thread 16-bit digit counters packed into
  32-bit words, thread-local prefix counts, a packed block-wide exclusive scan
  with the high-half carry propagation from CUB's `PrefixCallBack`, and
  `rank = thread_prefix + block_prefix`. Scatter keys and values by rank into
  a padded local exchange array, then read them back in blocked order.
- Local scratch is a union of radix counters/scan slots, key/value exchange
  slots and the boundary array; host sizing uses the exact maximum and the
  same `LM_ADDR`/`LM_SIZE` padding as the kernel.
- Host validation requires an accelerator, key width of exactly 32 or 64 bits,
  positive power-of-two `threads` and `elements_per_thread`,
  `threads <= get_max_wgs()`, `sort_bits` within the key width, exchange/local
  memory within `get_max_local_mem()`, and buffer sizes of exactly
  `threads * elements_per_thread`.
- The test kernel is an integration seam only; it exposes one op selector and
  writes sorted keys and values to global buffers.

### S2: Combine state and inclusive scan [pending]

**Code:** extend `sort_and_combine.cl` with `SacEntry` (`state`, `index`,
`value`), state accessors, `SAC_ADD`, `SAC_ADDITIVE_IDENTITY`,
`SAC_SAME_ELEMENT`, `SAC_SAME_ROW` macro bindings, boundary marker creation,
the non-commutative inclusive scan and the returned result count; extend
`cl_sort_and_combine.hpp` with `SortAndCombineTestOp::Combine`, combine-test
buffers, `sac_entry_bytes()`, `sac_scan_local_bytes()`,
`sac_local_memory_bytes()` and the complete `run_sort_and_combine_test()`
wrapper; regenerate the generated header. Keep the CMake registration from S1.

**Tests:** extend `tests/test_opencl_sort_and_combine.cpp` with CPU reference
cases for `is_result()`, `is_rowend()`, `memoffset()`, `rowcount()`, combined
values, result count, and write-out order. Cover duplicates inside one thread,
duplicates across thread boundaries, row boundaries across threads, invalid
padding keys with additive-identity values, `sort_bits < key width`, 32-bit and
64-bit keys, and at least two different add operations (ordinary addition and
min-plus) supplied through `CLProgramBuilder::add_op`.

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
  compile-time macros defined by the calling kernel or by the test kernel.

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
