# Detailed plan: overlap OpenCL mxm merge paths on three queues (task #294)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/294-three-merge-queues`, created from `mxm-opencl`.

Task: "in cl_mxm_pipeline.hpp:697-790, enqueue the simple, max-chunks and generalized merge kernels on three separate OpenCL queues so they can overlap like GALATIC’s three CUDA streams, with events making all three wait for compute/assign and the final scan/status read wait for all three."

The current merge stage launches all three merge kernels on the single pipeline queue, so they serialize. GALATIC creates three merge streams (`GALATIC/source/device/Multiply.cuh:207-215`) and launches SIMPLE on stream 0 (`:465-508`), MAX_CHUNKS on stream 1 (`:511-536`) and GENERALIZED on stream 2 (`:539-566`). The port will mirror that with three in-order OpenCL queues and explicit events: one marker on the pipeline queue after compute/assign, a wait barrier on each merge queue before its kernel, one completion marker per merge queue, and one barrier on the pipeline queue before the row-count copy, scan and status read.

### S1: Add a reusable three-queue merge group with event barriers [done 58ba40a3]

**Code:** in `src/opencl/cl_mxm_pipeline.hpp`, add a private `ClMxmMergeQueues` helper next to `ClMxmStaging`. Construct three `cl::CommandQueue` objects from the source queue's context, device and properties, mirroring `CLAccelerator::set_queues_count()`; expose accessors for the simple, max-chunks and generalized queues. Provide `wait_for_source()` (record a marker on the source queue and enqueue a barrier with that event on all three merge queues), `mark_done()` (record one completion marker on each merge queue) and `make_source_wait()` (enqueue a barrier on the source queue with all three completion events). Add a `CL_MXM_MERGE_QUEUE_COUNT` constant as the single source of truth for the queue/event count. Reuse OpenCL 1.2 markers/barriers already available through `CL/opencl.hpp`; do not add wrapper parameters, new kernels, generated sources, CMake targets or public APIs.

**Tests:** in `tests/test_opencl_mxm_pipeline.cpp`, add a focused `mxm_pipeline.overlaps_three_merge_queues` case that constructs the helper from the default queue, asserts three distinct queue handles, asserts `wait_for_source()` orders a source-queue fill ahead of reads from all three merge queues, and asserts `mark_done()` plus `make_source_wait()` orders writes from all three merge queues ahead of the source-queue status read via the existing pinned staging helper. Keep the case host-only apart from its OpenCL buffers.

**Docs:** record in this plan that the helper mirrors GALATIC's three merge streams and that no public C/C++ or Python API changes occur (private pipeline header and focused test only).

**Spec:**
- Exactly three distinct in-order queues are created with the same properties as the pipeline queue.
- `wait_for_source()` makes every merge queue wait for all work previously enqueued on the pipeline queue, including compute and assign.
- `mark_done()` captures completion of all commands previously enqueued on each merge queue.
- `make_source_wait()` blocks every later pipeline-queue command until all three recorded completion events are done.
- No merge wrapper signature, kernel source, generated header or allocation path changes.

### S2: Enqueue all merge kernels on the three queues and join before the final scan [done 2f06ba36]

**Code:** in `multiply_unfiltered()`, instantiate `ClMxmMergeQueues` once before the merge restart loop. At the top of each restart iteration call `wait_for_source(queue)` after `reset_flags()`. Enqueue `merge_simple` on the simple queue, `merge_max_chunks` on the max-chunks queue and `merge_generalized` on the generalized queue. Replace the existing single-queue operation with `mark_done()` followed by `make_source_wait(queue)` immediately before `cl_mxm_copy_row_counts()`, so `compute_row_offsets()`, the output-count copy, `status_layout.snapshot()` and later CSR assembly observe all three paths. Keep the restart decision, growth, flag reset, buffer sets and case offsets unchanged.

**Tests:** keep all existing `mxm_pipeline.*` product, cancellation, direct-chunk, empty-input, identity-valued-output and overflow cases enabled unchanged; add no new product case. The new S1 case plus the unchanged end-to-end cases verify queue identities, event ordering and final results.

**Docs:** record in this plan that the final pinned status read is the join point for all three merge queues, matching GALATIC's implicit default-stream synchronization after its merge streams.

**Spec:**
- All three merge wrappers are called with their own `cl::CommandQueue&` inside each restart iteration.
- Each restart iteration records three completion events even when a category has zero rows.
- The pipeline queue does not proceed to row-count copy, scan or status snapshot until all three completion events are satisfied.
- The restart flags, counters, chunk ownership and output CSR values are unchanged from the pre-change pipeline.

### S3: Review, final gate and task completion

**Code:** update `tasks/global_plan.md` with T25 and mark it `[done #294]` only after this final subtask is integrated. No production code change in this subtask.

**Tests:** after all code-bearing subtasks are committed, perform whole-repo review against `mxm-opencl` until zero findings, then run the full quality gate from `DEVELOPMENT.md`: Release build, full `python ./run_tests.py --build-dir=build`, clang-format v21 dry-run over `include/ src/ tests/ examples/`, `doxygen Doxyfile` and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`.

**Docs:** record the review and gate result in this plan, mirror the final detailed plan to issue #294 and the final global plan to hub #251, and keep `Algorithm Semantics.md` unchanged because this is an execution/queue parity fix, not a semantics change.

**Spec:**
- The final `(294-S3)` commit carries standalone `Closes #294`; it does not close hub #251 because other tasks of the batch remain open.
- After the review and gate pass, fast-forward the feature branch into `mxm-opencl` and delete the feature branch.
- No pull request to `main` is opened.

## Design notes

### User decisions (verbatim)

- The task was logged as a separate task in the existing `mxm-opencl` hub following the established per-fix workflow.

### GALATIC stream semantics

GALATIC uses the default stream for block-start estimation, SpGEMM compute and assignment, then launches the three merge cases on three non-default streams (`Multiply.cuh:204-215,465-566`). Its subsequent `cudaMemcpy` of `flagsAndListAllocCounters` (`:569-571`) and `computeRowOffsets` on the default stream (`:712`) observe all merge work because the legacy default stream synchronizes with other blocking streams. OpenCL has no such implicit cross-queue ordering, so the port uses explicit marker/barrier events.

### Event placement

One marker on the pipeline queue after `reset_flags()` is enough to cover compute and assign because that queue is in-order. Each merge queue gets a barrier waiting on that marker before its kernel and a marker after its kernel. The pipeline queue gets a barrier waiting on all three completion markers before `cl_mxm_copy_row_counts()`; from that point its in-order execution covers the scan, status snapshot and CSR assembly. Recording completion markers even for empty merge categories keeps the join shape constant, matching the always-created GALATIC streams.

### Pipeline join point

The pipeline queue barrier is placed immediately before `cl_mxm_copy_row_counts()`; from there its in-order execution covers `compute_row_offsets()`, the output-count copy, `status_layout.snapshot()` and CSR assembly. Completion markers are recorded on all three merge queues on every restart iteration, including empty categories, so the join shape is constant like GALATIC's always-created streams.

### Reuse

- Reuse the three existing merge wrappers unchanged, the queue construction pattern from `CLAccelerator::set_queues_count()`, OpenCL 1.2 marker/barrier primitives from `CL/opencl.hpp`, the existing `ClMxmStaging`, `ClMxmStatus::snapshot()` and focused test harness. No CUB primitive is involved in this queue path; no naive replacement is introduced.

## Verification

Focused build and `mxm_pipeline.*` tests after each code-bearing subtask. One commit per subtask, with the `(294-S<n>)` subject format. S1 focused build passed and `mxm_pipeline.overlaps_three_merge_queues` passed. S2 focused build passed and all 10 `mxm_pipeline.*` tests passed. Review finding `(294-R1)`: the S2 heading still carried the placeholder commit hash after its implementation commit; it now records `2f06ba36`. Re-review found zero findings. Final gate from `DEVELOPMENT.md`: `python ./build.py --build-dir=build --build-type=Release --tests=YES`, `python ./run_tests.py --build-dir=build`, clang-format v21 dry-run over `include/ src/ tests/ examples/`, `doxygen Doxyfile`, and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`. Final gate result: **PASS** — build exit 0, 34 test binaries executed with 0 `FAILED` and 0 skipped, clang-format v21.1.0 clean, Doxygen and pdoc exit 0. No PR to `main` is opened in stacked mode.
