# Detailed plan: align OpenCL mxm identity semantics with GALATIC (task #292)

Integration branch: `mxm-opencl` (stacked mode). Feature branch: `feature/292-literal-galatic-identity`, created from `mxm-opencl`.

Task: "Check that your implementation cl_mxm_pipeline.hpp match with galatic. I tnink some things is incorrectly (e.g. identity filtering)". The verified divergence is that `cl_mxm_drop_identity<T>()` deletes stored entries equal to the additive identity from both inputs before compute. GALATIC passes raw `matA`/`matB` CSR arrays directly (`GALATIC/source/device/Multiply.cuh:399-444`) and performs no value-based identity filtering. The OpenCL path will follow literal GALATIC source semantics; CPU `mxm` is explicitly out of scope.

### S1: Remove input identity filtering from the OpenCL pipeline

**Code:** in `src/opencl/cl_mxm_pipeline.hpp`, delete `cl_mxm_drop_identity<T>()` and remove the `additive_identity_value` parameter from `cl_mxm::multiply()`; call `multiply_unfiltered()` with the original A and B objects. Keep the string `additive_identity` parameter because it is still injected into compute and merge kernel defines. Keep `ClMxmStaging` because the compute/merge loop uses it for pinned status and row-count transfers. In `src/opencl/cl_mxm.hpp`, stop passing `init->get_value()` to `cl_mxm::multiply()` while keeping the typed `init` null check and identity-literal generation. Raw inputs can exceed the GALATIC-equivalent merge chunk cap; add `CHUNK_FAIL_CHUNKS` from `chunk.cl` to the generalized and max-chunks overflow guards, aggregate merge flags on the host, and return `Status::NotImplemented` instead of silently copying unmerged chunks. In `src/core/dispatcher.cpp`, reuse the CPU algorithm when an accelerator algorithm returns `Status::NotImplemented`, so a legal public `exec_mxm` call still produces correct results while direct pipeline callers retain the explicit unsupported signal. Regenerate the embedded OpenCL kernel headers after changing `.cl` sources. Reuse the existing `cl_mxm_prepare_empty()`, `cl_mxm_configs()` and private wrapper calls; introduce no new allocator, buffer or kernel path.

**Tests:** update every direct `cl_mxm::multiply<float>()` call in `tests/test_opencl_mxm_pipeline.cpp` to the reduced signature so the focused target compiles and existing dense-equivalence cases continue to exercise small, cancelled, empty, parity and bounded explicit-zero inputs. Convert the wide explicit-zero parity case to assert `Status::NotImplemented` for the GALATIC-equivalent chunk cap instead of accepting unmerged output, and assert the new chunk-failure bit in the configuration test.

**Docs:** record in this plan that the OpenCL path uses raw CSR inputs, that no new public API is introduced, and that the public `init` contract remains unchanged.

**Spec:**
- No value from stored A/B data is compared against `init` on the host or device.
- `nnz_a` and `nnz_b` passed to pool estimation and block count are the original `A.values` and `B.values`.
- The typed `init` value is no longer threaded into the private pipeline; only its generated literal string remains.
- Empty-input handling and all restart/status behavior are unchanged.
- A row whose raw inputs produce more chunks than the GALATIC-equivalent merge cap returns `Status::NotImplemented` from the private OpenCL pipeline; no value-based filtering is introduced to avoid that limit. The public dispatcher falls back to the CPU algorithm on that status, preserving the public `exec_mxm` result.

### S2: Test literal GALATIC identity behavior

**Code:** adjust only `tests/test_opencl_mxm_pipeline.cpp`; no production code change in this subtask. Reuse `make_csr()`, `multiply_reference()`, `read_dense()` and `expect_dense_eq()` rather than adding a new fixture.

**Tests:** remove the unconditional identity-absence assertion from `run_product()` and repurpose the raw-CSR reader as an identity-presence assertion. Rename `drops_cancelled_entries` to `preserves_cancelled_identity_entry`, use products that cancel exactly at column 0, and verify that the stored CSR contains the zero result while dense values still match `multiply_reference()`. Route the bounded explicit-zero case through `run_product()` and assert that raw output data contains identity-valued entries produced from stored zeros in A. Keep zero failures and zero skipped tests.

**Docs:** record in this plan that OpenCL allows explicit additive-identity values in stored output, matching GALATIC, and that CPU remains unchanged per user decision.

**Spec:**
- Dense results still equal `multiply_reference()` for all bounded cases; the deliberately oversized raw-input case asserts `Status::NotImplemented`. Identity-valued products are now asserted in stored `Ax` data for exact cancellation and stored-zero inputs.
- At least one focused case asserts that `csr.values` and stored `Ax` values include an additive identity value.
- No test is skipped or weakened to hide identity-valued output.

### S3: Record the semantics decision and finalize the task

**Code:** update `tasks/global_plan.md` with T23 and mark it `[done #292]` only after this final subtask is integrated. No production code change in this subtask.

**Tests:** run the full quality gate after all code-bearing subtasks are committed: Release build, full tests, clang-format v21 dry-run over `include/`, `src/`, `tests/`, `examples/`, Doxygen and pdoc. A whole-repo review must reach zero findings before integration.

**Docs:** record the verbatim user decisions in `## Design notes`, mirror the final detailed plan to issue #292 and the final global plan to hub #251, and keep `Algorithm Semantics.md` unchanged because the user chose literal GALATIC behavior for OpenCL only.

**Spec:**
- The final `(292-S3)` commit carries standalone `Closes #292` and `Closes #251` lines.
- After the gate and review pass, fast-forward the feature branch into `mxm-opencl`, push the stacked integration branch and delete the feature branch.
- No pull request to `main` is opened.

## Design notes

### User decisions (verbatim)

- "Literal GALATIC (Recommended)"
- "OpenCL pipeline only (Recommended)"

### GALATIC identity semantics

GALATIC's multiply orchestrator passes raw CSR arrays to `h_computeSpgemmPart()` at `GALATIC/source/device/Multiply.cuh:399-444`. The checked device path uses `AdditiveIdentity()` only for combine neutrality and inactive-lane padding; no kernel compares a stored or computed value against the identity to decide whether to emit it, and `acSpGEMM_ChunksToCSR.cuh` gathers all published chunk elements. Therefore literal GALATIC semantics preserve stored identity-valued inputs and may emit identity-valued results.

Literal raw inputs can make long B rows exceed the direct-row cutoff. GALATIC traps in `acSpGEMM_MergeGeneralized.cuh:329-334` when a row supplies more than `MERGE_MAX_CHUNKS` chunks; the SPLA port previously returned silently with unmerged chunks copied into CSR. S1 keeps GALATIC value semantics and reports the same unsupported fan-out as `Status::NotImplemented` instead of filtering values or returning wrong data. The dispatcher treats that status as a capability miss and re-executes the task on CPU, so backend capability limits do not change results observed through `exec_mxm`.

`Algorithm Semantics.md` states an output invariant that identity-valued elements are dropped. That document is not changed by this task; the user chose literal GALATIC behavior for the OpenCL pipeline and explicitly kept CPU `mxm` unchanged, so backend behavior remains intentionally divergent on this point.

### Reuse

- Reuse `multiply_unfiltered()` with raw A/B inputs instead of adding a second compute path.
- Reuse `ClMxmStaging` from T22 for status and row-count transfers after removing the only input-filtering host transfers.
- Reuse existing focused-test helpers and existing GALATIC source locations as the semantic reference. Regenerate the embedded merge and chunk headers from their `.cl` sources with `generate.py` rather than editing generated sources manually.

## Verification

Focused build and `mxm_pipeline.*` / `mxm.*` tests after each code-bearing subtask. One commit per subtask, with the `(292-S<n>)` subject format; whole-task review reached zero findings after `(292-R1)` added the chunk-failure configuration assertion and corrected stale plan wording. Final gate from `DEVELOPMENT.md`: `python ./build.py --build-dir=build --build-type=Release --nt=4 --tests=YES --examples=YES`, `python ./run_tests.py --build-dir=build`, clang-format v21 dry-run over `include/ src/ tests/ examples/`, `doxygen Doxyfile`, and `SPLA_DOCS=true pdoc -o pydocs python/pyspla`. Final gate result: build exit 0, full tests 0 `FAILED` and 0 skipped, clang-format v21.1.0 clean, Doxygen and pdoc exit 0; Doxygen emitted graphviz rename errors because `dot` is not installed locally. After the gate, fast-forward the task into `mxm-opencl` and mark T23 `[done #292]` in `tasks/global_plan.md`.
