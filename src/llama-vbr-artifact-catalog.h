#pragma once

#include "llama-vbr-artifact-capture.h"

#include <cstdint>
#include <memory>
#include <array>
#include <vector>

// Internal immutable artifact catalog. It is deliberately absent from
// public llama.h and has no server/backend dependency.
enum class llama_vbr_artifact_publish_status : uint8_t {
    published = 0,
    adopted,
    invalid_argument,
    shard_failed,
    duplicate_completion,
    missing_completion,
    format_rejected,
    accounting_unavailable,
    admission_refused,
    stage_failed,
    commit_failed,
    publication_failed,
    internal_error,
    _count,
};

struct llama_vbr_artifact_domain_binding {
    uint32_t topology_index = UINT32_MAX;
    uint16_t device_ordinal = UINT16_MAX;
    llama_cache_acct_resource_domain domain;
};

struct llama_vbr_artifact_publish_result {
    llama_vbr_artifact_publish_status status =
        llama_vbr_artifact_publish_status::internal_error;
    llama_cache_acct_artifact_id reference_artifact;
    llama_cache_acct_content_digest unit_content;
    llama_cache_acct_lineage_id reference_lineage;
};

struct llama_vbr_artifact_catalog_snapshot {
    uint64_t blobs = 0;
    uint64_t stashes = 0;
    uint64_t references = 0;
    uint64_t published = 0;
    uint64_t adopted = 0;
    uint64_t refusals = 0;
    uint64_t staging_overlap_refusals = 0;
};

// Canonical host backing identity for one selected Turbo4 attention page.  The
// page id carries the model, sequence, page, representation, codec, and epoch
// tuple; the capture scope fields prevent aliases across controller children.
struct vbr_selected_page_host_key {
    uint64_t source_namespace = 0;
    uint32_t child_id = UINT32_MAX;
    uint32_t stream_index = UINT32_MAX;
    llama_kv_page_id page;
};

bool operator==(const vbr_selected_page_host_key & lhs,
                const vbr_selected_page_host_key & rhs) noexcept;

enum class vbr_selected_page_host_status : uint8_t {
    stored = 0,
    alias,
    invalid_argument,
    budget_unavailable,
    budget_refused,
    checksum_failure,
    short_payload,
    representation_mismatch,
    stale_identity,
    duplicate_ownership,
    overflow,
    internal_error,
    _count,
};

struct vbr_selected_page_host_result {
    vbr_selected_page_host_status status =
        vbr_selected_page_host_status::internal_error;
    uint32_t page_index = UINT32_MAX;
    uint64_t pageable_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t pinned_bytes = 0;
};

struct vbr_selected_page_host_view {
    vbr_selected_page_host_key key;
    vbr_selected_page_descriptor page;
    bool dirty = false;
    bool obsolete = false;
    uint64_t metadata_bytes = 0;
    uint64_t pinned_bytes = 0;
};

struct vbr_selected_page_host_catalog_snapshot {
    uint64_t live_pages = 0;
    uint64_t obsolete_pages = 0;
    uint64_t pageable_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t pinned_bytes = 0;
};

// The canonical pageable owner for selected target pages.  Device residency
// is intentionally only a duplicate of this backing: publication never
// charges a second full-page device copy, while the bounded pinned staging
// window remains separately accounted.
class llama_vbr_selected_page_host_catalog {
public:
    explicit llama_vbr_selected_page_host_catalog(llama_cache_acct_ledger & ledger);
    ~llama_vbr_selected_page_host_catalog();

    llama_vbr_selected_page_host_catalog(
        const llama_vbr_selected_page_host_catalog &) = delete;
    llama_vbr_selected_page_host_catalog & operator=(
        const llama_vbr_selected_page_host_catalog &) = delete;

    vbr_selected_page_host_result publish(
        const vbr_selected_page_capture & capture,
        const llama_cache_budget_config & budget,
        bool dirty,
        uint64_t pinned_staging_bytes = 0) noexcept;

    const vbr_selected_page_host_view * find(
            const vbr_selected_page_host_key & key) const noexcept;
    bool find_copy(
            const vbr_selected_page_host_key & key,
            vbr_selected_page_host_view & output) const noexcept;
    // Return immutable copies of every live page.  Exact attention uses this
    // inventory to reconcile resident rows with canonical cold backing without
    // exposing the catalog's mutex-protected storage.
    std::vector<vbr_selected_page_host_view> pages() const noexcept;
    // Mutations need only live identities intersecting [begin, end). Let
    // allocation failure propagate so it cannot look like an empty catalog.
    std::vector<llama_kv_page_id> page_ids(llama_pos begin, llama_pos end) const;
    // Retire accounting and drop catalog ownership of the payload. Immutable
    // reader copies remain valid until their last reference is released.
    // Retired slots are reusable; page_index is not a durable page identity.
    bool invalidate(const vbr_selected_page_host_key & key) noexcept;
    vbr_selected_page_host_catalog_snapshot snapshot() const noexcept;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

struct llama_vbr_artifact_reference_tokens {
    llama_cache_acct_artifact_id artifact;
    llama_cache_acct_content_digest unit_content;
    llama_cache_acct_lineage_id lineage;
};

struct llama_vbr_projected_publication_request {
    uint64_t manifest_id = 0;
    std::vector<vbr_artifact_portable_accounting_row> accounting;
    // Subset of unit_payload bytes this manifest must be able to materialize
    // freshly. Other unit rows are zero-reserve placeholders that bind to a
    // preceding manifest's immutable allocation at publication.
    std::vector<vbr_artifact_portable_accounting_row> reserve_accounting;
    bool reserve_accounting_explicit = false;
};

// Catalog-owned split-phase durable-publication fence. Preparation resolves
// portable accounting through this catalog and admits the complete bounded
// row set before projected D2H. The opaque move-only owner is later
// repartitioned onto content-addressed publication leaves; dropping it aborts
// every still-live reservation.
class llama_vbr_projected_publication_claim {
public:
    llama_vbr_projected_publication_claim() noexcept;
    ~llama_vbr_projected_publication_claim();
    llama_vbr_projected_publication_claim(
        const llama_vbr_projected_publication_claim &) = delete;
    llama_vbr_projected_publication_claim & operator=(
        const llama_vbr_projected_publication_claim &) = delete;
    llama_vbr_projected_publication_claim(
        llama_vbr_projected_publication_claim &&) noexcept;
    llama_vbr_projected_publication_claim & operator=(
        llama_vbr_projected_publication_claim &&) noexcept;

    bool ready() const noexcept;
    uint64_t manifest_id() const noexcept;
    const llama_cache_prepare_result & preparation() const noexcept;

private:
    struct impl;
    explicit llama_vbr_projected_publication_claim(
        std::unique_ptr<impl> state) noexcept;
    std::unique_ptr<impl> impl_;

    friend class llama_vbr_artifact_catalog;
};

// One pre-D2H fence for a complete projected batch. Physical unit rows are
// reserved once for the batch while every manifest retains its own metadata
// and zero-reserve reference leaves. Dependency shrink repartitions this
// owner in place; only the final sealed assembly partitions it into the
// manifest-local claims consumed by publication.
class llama_vbr_projected_publication_batch_claim {
public:
    llama_vbr_projected_publication_batch_claim() noexcept;
    ~llama_vbr_projected_publication_batch_claim();
    llama_vbr_projected_publication_batch_claim(
        const llama_vbr_projected_publication_batch_claim &) = delete;
    llama_vbr_projected_publication_batch_claim & operator=(
        const llama_vbr_projected_publication_batch_claim &) = delete;
    llama_vbr_projected_publication_batch_claim(
        llama_vbr_projected_publication_batch_claim &&) noexcept;
    llama_vbr_projected_publication_batch_claim & operator=(
        llama_vbr_projected_publication_batch_claim &&) noexcept;

    bool ready() const noexcept;
    uint32_t manifests() const noexcept;
    const llama_cache_prepare_result & preparation() const noexcept;

private:
    struct impl;
    explicit llama_vbr_projected_publication_batch_claim(
        std::unique_ptr<impl> state) noexcept;
    std::unique_ptr<impl> impl_;

    friend class llama_vbr_artifact_catalog;
};

enum class vbr_artifact_resolve_status : uint8_t {
    ok = 0,
    not_found,
    busy,
    unavailable,
    internal_error,
    _count,
};

enum class vbr_artifact_retire_status : uint8_t {
    retired = 0,
    busy,
    not_found,
    internal_error,
    _count,
};

struct vbr_artifact_allocation_view {
    llama_cache_acct_category category =
        llama_cache_acct_category::container_overhead;
    llama_cache_acct_resource_domain domain;
    uint64_t logical = 0;
    uint64_t resident = 0;
    llama_cache_acct_alloc_id allocation;
    llama_cache_acct_artifact_id artifact;
    llama_cache_acct_content_digest content;
    llama_cache_acct_lineage_id lineage;
};

struct vbr_artifact_unit_view {
    vbr_unit_version_id unit_version_id;
    vbr_payload_digest payload_digest;
    vbr_artifact_unit_descriptor descriptor;
    std::vector<std::shared_ptr<const artifact_segment_chain>> payload_shards;
    std::vector<std::shared_ptr<const artifact_segment_chain>> stash_shards;
    std::vector<vbr_artifact_allocation_view> payload_allocations;
    std::vector<vbr_artifact_allocation_view> stash_allocations;
};

struct vbr_artifact_companion_view {
    vbr_artifact_companion_payload descriptor;
    std::shared_ptr<const artifact_segment_chain> payload;
};

// Reference-local authenticated projection retained with a catalog package.
// The projected unit owns the complete packed shard while this proof names
// the exact byte ranges authorized by one logical manifest.
struct vbr_artifact_projected_range_view {
    uint32_t unit_index = UINT32_MAX;
    uint32_t shard_index = UINT32_MAX;
    vbr_capture_range_proof proof;
};

struct vbr_artifact_prefix_token_digest_tag;
struct vbr_artifact_prefix_projection_digest_tag;
using vbr_artifact_prefix_token_digest =
    llama_cache_acct_digest<vbr_artifact_prefix_token_digest_tag>;
using vbr_artifact_prefix_projection_digest =
    llama_cache_acct_digest<vbr_artifact_prefix_projection_digest_tag>;

enum class vbr_artifact_prefix_projection_status : uint8_t {
    projected = 0,
    invalid_argument,
    unsupported_layout,
    prefix_mismatch,
    parent_stale,
    proof_unavailable,
    limit_exceeded,
    internal_error,
    _count,
};

struct vbr_artifact_prefix_projection_limits {
    uint32_t max_tokens = 1048576;
    uint32_t max_placements = 1048576;
    uint32_t max_units = 16384;
    uint32_t max_proofs = 16384;
    uint32_t max_source_runs = 1048576;
    uint64_t max_metadata_bytes = uint64_t(64)*1024*1024;
    vbr_capture_range_proof_limits proof;
};

struct vbr_artifact_attention_prefix_request {
    const llama_token * tokens = nullptr;
    size_t token_count = 0;
    uint64_t lcp_tokens = 0;
    // The artifact schema intentionally has no media parser. Its trusted
    // adapter must positively assert the text-only gate that it already owns.
    bool text_only = false;
};

// One canonical source-row mapping inherited from the parent reference. Runs
// coalesce only when logical, captured-physical, and packed-source rows are all
// consecutive, so a future destination binder cannot confuse those spaces.
struct vbr_artifact_prefix_cell_run {
    llama_pos first_logical_position = -1;
    uint32_t first_physical_cell = UINT32_MAX;
    uint64_t first_packed_row = 0;
    uint32_t cell_count = 0;
};

struct vbr_artifact_prefix_source_run {
    uint32_t unit_index = UINT32_MAX;
    uint32_t shard_index = UINT32_MAX;
    llama_pos first_logical_position = -1;
    uint32_t first_physical_cell = UINT32_MAX;
    uint64_t source_offset = 0;
    uint64_t size = 0;
    uint32_t cell_count = 0;
};

struct vbr_artifact_prefix_range_proof {
    uint32_t unit_index = UINT32_MAX;
    uint32_t shard_index = UINT32_MAX;
    vbr_capture_range_proof proof;
};

// Borrowed, immutable catalog evidence available only while the owning prefix
// projection remains alive.  The validator uses this narrow view instead of
// manufacturing a package for a prefix which has no independent catalog
// reference.
struct vbr_artifact_prefix_validation_source {
    llama_cache_acct_artifact_id artifact;
    const std::vector<vbr_artifact_portable_topology> * topologies = nullptr;
    const vbr_artifact_reference_manifest * manifest = nullptr;
    const std::vector<vbr_artifact_unit_view> * units = nullptr;
    const std::vector<vbr_artifact_companion_view> * companions = nullptr;
    const std::vector<vbr_artifact_allocation_view> *
        reference_allocations = nullptr;
};

struct vbr_target_validation_snapshot;
struct vbr_adopt_policy;
struct vbr_manifest_validation_result;

class vbr_artifact_attention_prefix_projection {
public:
    vbr_artifact_attention_prefix_projection() noexcept;
    vbr_artifact_attention_prefix_projection(
        vbr_artifact_attention_prefix_projection &&) noexcept;
    vbr_artifact_attention_prefix_projection & operator=(
        vbr_artifact_attention_prefix_projection &&) noexcept;
    ~vbr_artifact_attention_prefix_projection();

    vbr_artifact_attention_prefix_projection(
        const vbr_artifact_attention_prefix_projection &) = delete;
    vbr_artifact_attention_prefix_projection & operator=(
        const vbr_artifact_attention_prefix_projection &) = delete;

    explicit operator bool() const noexcept;
    llama_cache_acct_artifact_id parent_artifact() const noexcept;
    const vbr_manifest_digest & parent_manifest_digest() const noexcept;
    const vbr_artifact_identity_block & identity() const noexcept;
    const std::vector<llama_token> & prefix_tokens() const noexcept;
    const vbr_artifact_prefix_token_digest & token_digest() const noexcept;
    const std::vector<vbr_artifact_prefix_cell_run> & cell_runs() const noexcept;
    const std::vector<vbr_artifact_prefix_source_run> & source_runs() const noexcept;
    const std::vector<vbr_artifact_prefix_range_proof> & proofs() const noexcept;
    uint64_t selected_bytes() const noexcept;
    const vbr_artifact_prefix_projection_digest & digest() const noexcept;
    void reset() noexcept;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
    bool structural_ready() const noexcept;
    bool validation_source(
        vbr_artifact_prefix_validation_source & output) const noexcept;
    bool transfer_ready() const noexcept;
    friend class llama_vbr_artifact_catalog;
    friend class vbr_validated_manifest;
    friend vbr_manifest_validation_result
    vbr_validate_attention_prefix_projection(
        const vbr_target_validation_snapshot &,
        vbr_artifact_attention_prefix_projection &&,
        const vbr_adopt_policy &) noexcept;
};

enum class vbr_projected_manifest_publish_status : uint8_t {
    published = 0,
    adopted,
    dependency_unavailable,
    companion_unavailable,
    metadata_invalid,
    accounting_unavailable,
    admission_refused,
    publication_failed,
    internal_error,
    _count,
};

// Admission and companion evidence for one logical row of an immutable
// projected assembly. Semantic identity, placement, generation, controller
// policy, unit geometry, payload sources, and content IDs come exclusively
// from the sealed assembly. The caller supplies only the portable accounting
// budget and the topology namespace in which those rows are interpreted.
// Keeping this envelope narrow prevents the restore scheduler from manufacturing a
// mostly-placeholder artifact package that the catalog then overwrites.
struct vbr_projected_manifest_publication {
    uint64_t manifest_id = 0;
    std::vector<vbr_artifact_portable_topology> topologies;
    std::vector<vbr_artifact_portable_accounting_row> accounting;
    std::vector<vbr_capture_sealed_companion> companions;
};

struct vbr_projected_manifest_publish_result {
    uint64_t manifest_id = 0;
    vbr_projected_manifest_publish_status status =
        vbr_projected_manifest_publish_status::internal_error;
    llama_vbr_artifact_publish_result publication;
};

struct vbr_projected_batch_publish_diagnostics {
    uint64_t ready_manifests = 0;
    uint64_t published_manifests = 0;
    uint64_t dependency_unavailable = 0;
    uint64_t main_payload_bytes_rehashed = 0;
    uint64_t companion_payload_hash_bytes = 0;
};

class llama_vbr_artifact_catalog;

enum class vbr_artifact_prepared_retire_status : uint8_t {
    retired = 0,
    retired_projection_stale,
    unavailable,
    _count,
};

// Move-only scheduler capability for retiring one or more host-owned catalog
// references through one exact accounting union. Preparation performs every
// allocation and last-reference preview; commit is allocation-free.
class vbr_artifact_prepared_retire {
public:
    vbr_artifact_prepared_retire() noexcept;
    vbr_artifact_prepared_retire(vbr_artifact_prepared_retire &&) noexcept;
    vbr_artifact_prepared_retire & operator=(
        vbr_artifact_prepared_retire &&) noexcept;
    ~vbr_artifact_prepared_retire();

    vbr_artifact_prepared_retire(
        const vbr_artifact_prepared_retire &) = delete;
    vbr_artifact_prepared_retire & operator=(
        const vbr_artifact_prepared_retire &) = delete;

    bool ready() const noexcept;
    const llama_cache_acct_release_set_preview & preview() const noexcept;
    vbr_artifact_prepared_retire_status commit() noexcept;
    void reset() noexcept;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
    friend class llama_vbr_artifact_catalog;
};

class vbr_artifact_package_view;

struct vbr_artifact_package_set_view {
    const vbr_artifact_package_view * const * data = nullptr;
    size_t size = 0;
};

struct vbr_artifact_retire_resident_preview {
    uint64_t resident = 0;
    bool known = false;
};

// A catalog lease exposes only immutable restore inputs that passed the
// catalog's sealed publication transaction. Resolving or retaining a view is
// therefore an O(metadata) capability operation, not a request to re-read and
// rehash its payload. Explicit import boundaries may still validate bytes.
// The catalog is the single owner and must outlive every view.
class vbr_artifact_package_view {
public:
    vbr_artifact_package_view() = default;
    vbr_artifact_package_view(vbr_artifact_package_view && other) noexcept;
    vbr_artifact_package_view & operator=(vbr_artifact_package_view && other) noexcept;
    ~vbr_artifact_package_view();

    vbr_artifact_package_view(const vbr_artifact_package_view &) = delete;
    vbr_artifact_package_view & operator=(const vbr_artifact_package_view &) = delete;

    explicit operator bool() const noexcept { return owner_ != nullptr; }
    bool same_catalog(const vbr_artifact_package_view & other) const noexcept {
        return owner_ != nullptr && owner_ == other.owner_;
    }
    // Process-local ownership check used by the automatic prompt-cache
    // adapter. A sealed catalog package is already charged in exactly one
    // ledger; logical aliases must never duplicate those physical bytes in a
    // second host-cache accounting transaction.
    bool accounted_by(const llama_cache_acct_ledger * ledger) const noexcept;
    // Transfer the catalog reference's retirement authority to this view.
    // The view already owns one borrow; later aliases retain that immutable
    // view rather than minting another physical reference.
    bool claim_host_ownership() noexcept;
    bool host_owned() const noexcept { return host_owned_; }
    bool prepare_owned_retire(
        const std::vector<const vbr_artifact_package_view *> & packages,
        uint64_t expected_serial,
        vbr_artifact_prepared_retire & out) const noexcept;
    bool preview_owned_retire(
        const std::vector<const vbr_artifact_package_view *> & packages,
        uint64_t expected_serial,
        llama_cache_acct_release_set_preview & out) const noexcept;
    bool preview_owned_retire_resident_batch(
        const std::vector<vbr_artifact_package_set_view> & package_sets,
        uint64_t expected_serial,
        std::vector<vbr_artifact_retire_resident_preview> & out) const noexcept;
    bool preview_owned_retire_resident_conditioned_batch(
        vbr_artifact_package_set_view baseline,
        const std::vector<vbr_artifact_package_set_view> & package_sets,
        uint64_t expected_serial,
        std::vector<vbr_artifact_retire_resident_preview> & out) const noexcept;
    llama_cache_acct_artifact_id reference_artifact() const noexcept;
    const std::vector<vbr_artifact_portable_topology> & topologies() const noexcept;
    const vbr_artifact_reference_manifest & manifest() const noexcept;
    const std::vector<vbr_artifact_unit_view> & units() const noexcept;
    const std::vector<vbr_artifact_companion_view> & companions() const noexcept;
    const std::vector<vbr_artifact_projected_range_view> &
        projected_ranges() const noexcept;
    const std::vector<vbr_artifact_allocation_view> &
        reference_allocations() const noexcept;
    vbr_artifact_status validate() const noexcept;
    // Reuse publication authentication only for immutable catalog metadata
    // whose owned backing still has its verified revisions. Legacy/unproven
    // packages use validate(); final import barriers must also use validate().
    vbr_artifact_status validate_authenticated() const noexcept;
    // Rebuild the prepared wire package of an exact (non-projected) reference.
    // Payload sources borrow this view's storage, so the view must outlive
    // every read of `out`.
    vbr_artifact_status exact_package(vbr_artifact_package & out) const noexcept;
    // Encode that package, reusing the unit ids published with it.
    vbr_artifact_status encode_exact(
        const vbr_artifact_stream_writer & output,
        uint64_t max_total_bytes) const noexcept;
    vbr_artifact_resolve_status retain(
        vbr_artifact_package_view & output) const noexcept;
    void reset() noexcept;

private:
    struct storage;
    friend class llama_vbr_artifact_catalog;
    friend class vbr_explicit_capture_operation;
    friend class vbr_artifact_attention_prefix_projection;
    llama_vbr_artifact_catalog * owner_ = nullptr;
    std::shared_ptr<const storage> storage_;
    bool host_owned_ = false;
};

class llama_vbr_artifact_catalog : public vbr_unit_version_sink {
public:
    explicit llama_vbr_artifact_catalog(llama_cache_acct_ledger & ledger);
    ~llama_vbr_artifact_catalog();

    llama_vbr_artifact_catalog(const llama_vbr_artifact_catalog &) = delete;
    llama_vbr_artifact_catalog & operator=(const llama_vbr_artifact_catalog &) = delete;

    // Bind every portable topology/device ordinal through C's canonical
    // topology interner. Callers use the returned domains in their one-shot
    // completeness manifest and point-in-time budget configuration.
    bool bind_topologies(
        const std::vector<vbr_artifact_portable_topology> & topologies,
        std::vector<llama_vbr_artifact_domain_binding> & bindings) noexcept;

    // Create measured-zero cells for every package accounting row plus the
    // temporary leaves in those same capacity domains. This never certifies a
    // producer and never resets a cell already configured by this catalog.
    bool configure_accounting(const vbr_artifact_package & package) noexcept;

    // The explicit-capture preparation door atomically requires/binds the
    // package topology set and creates every measured-zero accounting cell.
    bool prepare_capture_package(
        const vbr_artifact_package & package) noexcept;

    // Prepare the conservative durable rows that a projected batch may
    // publish. Rows must be nonzero, canonical (unique role/domain), and use
    // equal logical/resident bytes. This performs the only budget admission;
    // content dedup later may only repartition the fence downward.
    llama_vbr_projected_publication_claim
    prepare_projected_publication_claim(
        uint64_t manifest_id,
        const std::vector<vbr_artifact_portable_accounting_row> & rows,
        const llama_cache_budget_config & budget) noexcept;

    // Batch form used by automatic capture. The physical unit union is
    // reserved exactly once; later manifest groups carry zero-reserve
    // reference placeholders until the first publication materializes the
    // shared allocations. No second ledger snapshot or capacity decision is
    // permitted after this call succeeds.
    llama_vbr_projected_publication_batch_claim
    prepare_projected_publication_claims(
        const std::vector<llama_vbr_projected_publication_request> & requests,
        const llama_cache_budget_config & budget) noexcept;

    // Replace the admitted batch inventory with an ordered dependency-local
    // subset. Aggregate reserved bytes may only decrease; the claim remains
    // one owner and the scheduler is not re-entered.
    bool shrink_projected_publication_claims(
        llama_vbr_projected_publication_batch_claim & claim,
        const std::vector<llama_vbr_projected_publication_request> & requests)
        noexcept;

    // Final ownership handoff after assembly. Counts and manifest identities
    // are taken from the batch claim, so partial or swapped output is
    // unrepresentable.
    bool partition_projected_publication_claims(
        llama_vbr_projected_publication_batch_claim && claim,
        std::vector<llama_vbr_projected_publication_claim> & output) noexcept;

    // bounded streaming path and the abstract capture-sink entry point.
    std::unique_ptr<vbr_capture_build> begin_capture(
        const vbr_artifact_package & package,
        const llama_cache_budget_config & budget,
        const llama_cache_transaction_fault & fault,
        vbr_capture_stream_status & status,
        vbr_capture_begin_diagnostics * diagnostics =
            nullptr) noexcept override;

    // Dependency-scoped publication. Structural assembly corruption or a
    // malformed publication inventory clears all output and returns false.
    // Missing/stale unit or companion evidence is reported per manifest;
    // unaffected rows publish independently. Authentication comes from the
    // opaque sealed assembly, without rehashing main payloads. Storage sharing
    // may byte-compare a retained prefix; it does not grant new authority.
    bool publish_projected_batch(
        const vbr_capture_manifest_assembly & assembly,
        std::vector<vbr_projected_manifest_publication> && publications,
        const llama_cache_budget_config & budget,
        std::vector<vbr_projected_manifest_publish_result> & output,
        vbr_projected_batch_publish_diagnostics * diagnostics = nullptr,
        const llama_cache_transaction_fault & fault = {})
        noexcept;

    // Prepared-capacity counterpart used only by the automatic store path.
    // Claims are consumed per ready manifest; no capacity sample or second
    // durable admission occurs after D2H.
    bool publish_projected_batch_claimed(
        const vbr_capture_manifest_assembly & assembly,
        std::vector<vbr_projected_manifest_publication> && publications,
        std::vector<llama_vbr_projected_publication_claim> && claims,
        std::vector<vbr_projected_manifest_publish_result> & output,
        vbr_projected_batch_publish_diagnostics * diagnostics = nullptr,
        const llama_cache_transaction_fault & fault = {})
        noexcept;

    // Automatic-capture form. The intact batch fence reaches catalog
    // normalization so a dependency-local invalid row cannot strand the
    // shared physical reserve in an unusable manifest claim.
    bool publish_projected_batch_claimed(
        const vbr_capture_manifest_assembly & assembly,
        std::vector<vbr_projected_manifest_publication> && publications,
        llama_vbr_projected_publication_batch_claim && claim,
        std::vector<vbr_projected_manifest_publish_result> & output,
        vbr_projected_batch_publish_diagnostics * diagnostics = nullptr,
        const llama_cache_transaction_fault & fault = {}) noexcept;

    // Release every ledger reference owned by this checkpoint reference.
    // Physical payload/stash bytes discharge only when C observes the last op.
    vbr_artifact_resolve_status resolve_reference(
        llama_cache_acct_artifact_id reference,
        vbr_artifact_package_view & out) noexcept;

    // O(1) authenticity check for an already host-owned immutable view. A
    // host owner deliberately cannot be resolved into a second borrow; this
    // predicate lets the trusted scheduler return that same capability to
    // its originating catalog without reopening ownership.
    bool owns_host_package(
        const vbr_artifact_package_view & package) const noexcept;
    // Read-only answer to whether project_attention_prefix would accept parent
    // for some shorter prefix: the same currency and layout checks, no borrow.
    // `projected` here is a capability at the moment asked, not a reservation.
    vbr_artifact_prefix_projection_status projection_parent_status(
        const vbr_artifact_package_view & parent,
        const vbr_artifact_prefix_projection_limits & limits = {}) const noexcept;
    // Derive an immutable, least-authority prefix capability without creating
    // a catalog reference or reading payload bytes. The result owns an
    // independent borrow of parent and therefore delays its physical retire.
    vbr_artifact_prefix_projection_status project_attention_prefix(
        const vbr_artifact_package_view & parent,
        const vbr_artifact_attention_prefix_request & request,
        const vbr_artifact_prefix_projection_limits & limits,
        vbr_artifact_attention_prefix_projection & output) noexcept;
    // Scheduler-only handoff for references returned by one just-completed
    // projected publication. The input must be nonempty and unique, and the
    // output must be empty. Allocation or structural failure leaves every
    // reference unborrowed and unowned; success materializes the complete
    // immutable views and transfers host retirement authority atomically.
    bool claim_fresh_host_batch(
        const std::vector<llama_cache_acct_artifact_id> & references,
        std::vector<vbr_artifact_package_view> & output) noexcept;
    vbr_artifact_retire_status retire(
        llama_cache_acct_artifact_id reference) noexcept;
    // Allocation-free compensating terminal for a reference that was just
    // published but could not be handed to its intended owner. The caller
    // must hold no view and the reference must not be host-owned.
    vbr_artifact_retire_status discard_unowned_reference(
        llama_cache_acct_artifact_id reference) noexcept;

    bool reference_tokens(
        llama_cache_acct_artifact_id reference,
        llama_vbr_artifact_reference_tokens & out) const noexcept;
    llama_vbr_artifact_catalog_snapshot snapshot() const noexcept;

private:
    struct impl;
    std::unique_ptr<impl> impl_;

    llama_vbr_artifact_publish_result publish_stream(
        const vbr_artifact_package & package,
        const std::vector<vbr_verified_segment> & segments,
        const llama_cache_budget_config & budget,
        const llama_cache_transaction_fault & fault,
        void * prepared_stream_state) noexcept;

    llama_vbr_artifact_publish_result publish_stream_complete(
        vbr_artifact_package package,
        const std::vector<vbr_verified_segment> & segments,
        const llama_cache_budget_config & budget,
        const llama_cache_transaction_fault & fault,
        void * prepared_stream_state,
        bool sealed_projected = false,
        const std::vector<vbr_artifact_projected_range_view> *
            projected_ranges = nullptr,
        uint64_t * payload_bytes_rehashed = nullptr,
        llama_vbr_projected_publication_claim * projected_claim = nullptr)
        noexcept;

    bool publish_projected_batch_impl(
        const vbr_capture_manifest_assembly & assembly,
        std::vector<vbr_projected_manifest_publication> && publications,
        const llama_cache_budget_config & budget,
        std::vector<vbr_projected_manifest_publish_result> & output,
        vbr_projected_batch_publish_diagnostics * diagnostics,
        const llama_cache_transaction_fault & fault,
        std::vector<llama_vbr_projected_publication_claim> * claims,
        llama_vbr_projected_publication_batch_claim * batch_claim) noexcept;

    std::unique_ptr<vbr_capture_build> begin_capture_impl(
        const vbr_artifact_package & package,
        const llama_cache_budget_config & budget,
        const llama_cache_transaction_fault & fault,
        bool charge_transfer_staging,
        vbr_capture_stream_status & status,
        vbr_capture_begin_diagnostics * diagnostics) noexcept;

    friend class llama_vbr_artifact_catalog_stream_build;
    friend class vbr_artifact_package_view;
    friend class vbr_artifact_prepared_retire;
    friend class vbr_artifact_attention_prefix_projection;
    vbr_artifact_resolve_status materialize_reference_locked(
        llama_cache_acct_artifact_id reference,
        std::shared_ptr<const vbr_artifact_package_view::storage> & output);
    vbr_artifact_resolve_status retain_package_view(
        const vbr_artifact_package_view & source,
        vbr_artifact_package_view & output) noexcept;
    bool accounted_by(const llama_cache_acct_ledger * ledger) const noexcept;
    bool claim_host_ownership(
        llama_cache_acct_artifact_id reference) noexcept;
    bool prepare_owned_retire(
        const std::vector<llama_cache_acct_artifact_id> & references,
        uint64_t expected_serial,
        vbr_artifact_prepared_retire & out) noexcept;
    bool preview_owned_retire(
        const std::vector<llama_cache_acct_artifact_id> & references,
        uint64_t expected_serial,
        llama_cache_acct_release_set_preview & out) const noexcept;
    bool preview_owned_retire_resident_batch(
        const std::vector<vbr_artifact_package_set_view> & package_sets,
        uint64_t expected_serial,
        std::vector<vbr_artifact_retire_resident_preview> & out) const noexcept;
    bool preview_owned_retire_resident_conditioned_batch(
        vbr_artifact_package_set_view baseline,
        const std::vector<vbr_artifact_package_set_view> & package_sets,
        uint64_t expected_serial,
        std::vector<vbr_artifact_retire_resident_preview> & out) const noexcept;
    vbr_artifact_prepared_retire_status commit_owned_retire(
        uint64_t token,
        const std::vector<llama_cache_acct_artifact_id> & references,
        const std::vector<vbr_unit_version_id> & unit_ids,
        const std::vector<vbr_stash_payload_id> & stash_ids,
        llama_cache_prepared_release_set & release) noexcept;
    void cancel_owned_retire(
        uint64_t token,
        const std::vector<llama_cache_acct_artifact_id> & references,
        const std::vector<vbr_unit_version_id> & unit_ids,
        const std::vector<vbr_stash_payload_id> & stash_ids,
        llama_cache_prepared_release_set & release) noexcept;
    void release_reference_lease(
        llama_cache_acct_artifact_id reference,
        bool host_owned) noexcept;
};

const char * llama_vbr_artifact_publish_status_name(
    llama_vbr_artifact_publish_status status) noexcept;
