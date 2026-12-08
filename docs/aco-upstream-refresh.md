# Refresh Buun and tag ACO releases

`main` is the ACO release branch. `upstream-buun` mirrors `spiritbuun/buun-llama-cpp:master`. The histories share Buun commit `958b444c677a`. Above that base, the curated commits carry native CPU target KV with GPU MTP, followed by the ACO implementation in functional commits. The original source remains available on the vanwho Buun fork. [Buun upstream](https://github.com/spiritbuun/buun-llama-cpp) · [Original ACO source](https://github.com/vanwho/buun-llama-cpp/tree/4d3e2a0579f81a4b3718a429ac34049ca55d6424)

## Refresh in a worktree

From a clone of `vanwho/aco-buun-llama-cpp`, run `git remote add upstream https://github.com/spiritbuun/buun-llama-cpp.git` once. The existing migration checkout already has this remote. Then start a candidate at the published release tip.

```sh
scripts/refresh-buun.sh ../aco-buun-refresh
```

A successful merge retains release ancestry. If Git reports conflicts, check the candidate before advancing `main`. Review CUDA routing and Turbo4 kernel changes, the paged storage layout, indexed memory transactions, and server MTP as functional areas. Run the existing pager and MTP tests, the Qwen4 CPU architecture test, and the staged CUDA checks in the [Qwen4 plan](qwen4-aco-plan.md). The helper enables `rerere` during the merge. Run `git config rerere.enabled true` in the candidate worktree before recording conflict resolutions so future refreshes can reuse them. For Buun changes that can be validated independently, cherry-pick with `-x` so a later full merge has traceable provenance.

The first full refresh resolved 26 files and passed the CPU pager, MTP,
prompt-cache, Qwen4 and Qwen3.5 MoE tests. The RTX 4080 also passed the
paged Turbo4 and Qwen4 cold-row parity tests with the refresh applied. [Buun refresh candidate](https://github.com/vanwho/aco-buun-llama-cpp/tree/codex/buun-refresh-qwen4)

Publish a tested candidate with a fast-forward from the primary checkout. Keep release tags on validated `main` commits.

```sh
git switch main
git merge --ff-only refresh/buun-YYYYMMDD-HHMMSS
git push origin main
git tag -a aco-vX.Y.Z -m 'ACO vX.Y.Z'
git push origin refs/tags/aco-vX.Y.Z
```

The mirror and release branch give this GitHub repository a Git-based refresh path. GitHub lists it as a standalone repository. `vanwho/buun-llama-cpp` is already registered as the fork in the Buun network. [GitHub fork documentation](https://docs.github.com/en/pull-requests/reference/forks)
