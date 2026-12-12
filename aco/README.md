# ACO policy and sparse row addressing

This directory exposes two pieces of the inference runtime to C, C++, CUDA
and Python callers. The dense entry point compiles the same
[controller](../src/llama-kv-policy.cpp) used by llama.cpp. The row resolver
shares its [address encoding](../ggml/include/aco-row.h) with the direct
CUDA Turbo4 consumer. The runner owns memory, model selection, scheduling,
stream synchronization and rollback.

The interface is experimental and has had source review only. For the
runner-specific integration work, see the [vLLM](../docs/aco-vllm-port.md)
and [Basalt](../docs/aco-basalt-port.md) designs.

## Standalone build

Use the repository root as the working directory. The only build dependencies
are CMake 3.16 or later and a C++17 compiler. This entry point does not
configure the main project, link GGML or require a GPU.

```sh
cmake -S aco -B build-aco -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-aco --parallel 16
cmake --install build-aco --prefix "$PWD/build-aco/install"
```

Include `aco.h` from the installed include directory and link
`aco_policy`. For an embedded build, `add_subdirectory` the `aco` directory
and link the same target. Use `BUILD_SHARED_LIBS=OFF` for static linking.
The installed `aco-row.h` can also be used alone in device kernels.

The [Python binding](python/aco_policy.py) uses the standard library and
an explicit shared library path. Its module example covers both calls.
Pass contiguous, aligned host arrays. Keep those arrays alive and immutable
while the call runs. Python 3.10 or later is required.

## Dense page policy

Submit one snapshot per request and layer or allocation group at an existing
policy boundary. Each page must represent the same number of slots. Use a
stable nonzero logical ID that identifies the model, request generation,
group and page contents in the runner's mapping. Physical slot numbers
can be recycled and are unsafe as identities.

1. Assign a nonzero epoch. Include all candidate and resident pages. Mark
   active writes, protected prefixes, shared leases, speculative rows and
   pending transfers as pinned. A single write can use `write_id`.
2. Set `ACO_RESIDENT` from actual placement and `ACO_PREVIOUS` from the
   preceding published target. Mark available attention evidence with
   `ACO_OBSERVED`. Leave both attention fields zero when evidence is
   unavailable. Supply nonnegative integers in consistent units for each
   metric. Higher recency means more recent use. Age, dirty cost and fault
   cost reduce the retention score. Summary and exploration lists must
   contain only IDs in this snapshot.
3. Allocate up to `min(capacity_pages, page_count)` target entries and
   `page_count` victim entries. Call `aco_plan_dense_v1` once. The result
   uses the release controller's pin, quota, ranking and hysteresis rules.
   `ACO_NO_SPACE` reports both required counts without writing either array.
   On pin overflow keep the current mapping and reduce the requested work.
4. Recheck the epoch and each page's ownership. Only fetch target pages
   absent from the resident set. Ensure victims have valid backing and no
   readers. Wait for writes and transfers before atomically publishing the
   new mapping. Discard stale plans, including after speculative rejection.

The decision describes placement. Sparse approximation of dense attention
additionally requires a runner-specific attention implementation with the
original logical positions and causal mask. The library does not compute
page summaries, inspect model tensors or authorize an eviction.

## Native sparse selection

Preserve the model's selected rows. Expand pools and position blocks with
the runner's own membership table, preserve partial tails and local windows,
and convert padding to index `-1`. Bind every selected index to the same
nonzero content generation as its owner. An absent bank uses `-1`.
The [C API](include/aco.h) resolves a flat, ordered selection in bulk.

| Binding | Signed reference |
| --- | --- |
| Valid hot slot `h` | `h` |
| Only archive row `c` available | `-c - 2` |
| Explicit padding | `-1` |
| Stale generation or missing required row | Entire call fails, output stays unchanged |

The largest cold index is `INT32_MAX - 1`. A stale hot binding must be
invalidated before consulting the archive. Keep bank leases valid until
the consumer stream finishes. Use this host resolver as a reference for
captured selections or a CPU runner. In a GPU runtime, validate generation
and bounds on the device, then form references inline on the same stream.
An invalid required row must trigger recovery. Only intentional padding may
be dropped. Preserve duplicate rows and query order even if transfers are
deduplicated.

The API carries native in-process structs. It defines no on-disk format
or network protocol. Different runners can retain their own codecs, page
sizes, physical layouts and GPU kernels.
