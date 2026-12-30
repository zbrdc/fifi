//! Derived attention state: KVQ code pages fitted from sealed exact rows.
//!
//! Exact K/V rows are the canonical attention state ([`super::layout::StepStateLayout`],
//! [`super::host_state::HostStepState`], snapshots). A derived page is a deterministic function of
//! a sealed row range, its metric and the codec configuration. A derived page is never the only
//! copy of the rows it codes. Nothing reads a page yet: fitting one changes no attention output.
//!
//! Identity. [`DerivedIdentity`] is a SHA-256 over every transformation input. Those inputs are the
//! codec version and bit cap, the chunk size and bit averages, and the page key. The page key holds
//! the tenant scope, state slot, logical visit, KV head, plane, and row range. The identity also
//! covers the row width, the digest of the exact rows, and the digest of the metric. Pages with
//! equal identity are interchangeable. A difference in any input is a different page.
//!
//! Validity. A page is fitted only over rows below the caller's committed count. The store drops a
//! page after its canonical inputs stop holding. [`DerivedStore::truncate`] drops pages on
//! rollback. [`DerivedStore::revalidate`] drops pages after sealed rows change.
//! [`DerivedStore::clear`] drops pages after the whole state is replaced.
//!
//! Bytes. Every page is charged through the `Quota`/`Charge` pair of the paged KV host backing,
//! and the charge leaves with the last page owner. [`DerivedStore::charge`] routes through `Quota`
//! bound to [`crate::family::mem::resource_ledger::ResourceLedger`] via
//! [`DerivedStore::bind_resource_ledger`] (aligned with
//! `ResourceCostEstimator`/`MemoryHeadroomInput` admission). No second ledger lives here.
//!
//! Generality. A page is keyed by tenant scope, state slot, and logical visit. Thus repeated
//! logical visits over shared weights stay possible. The same key keeps pages shared between
//! sequences of equal identity, topology-aware placement, and tenant isolation possible.

use std::{fmt, sync::Arc};

use sha2::{Digest, Sha256};

use crate::family::kvq_codec::{self, Table};
use crate::family::mem::quota::{Charge, Quota};

const DERIVED_STATE_VAR: &str = "FIFI_KVQ_DERIVED_STATE";
const UNIFORM_BITS_VAR: &str = "FIFI_KVQ_UNIFORM_BITS";
const IDENTITY_DOMAIN: &[u8] = b"fifi/kvq-derived-identity/v1";
const IDENTITY_DOMAIN_UNIFORM: &[u8] = b"fifi/kvq-derived-identity/v1/uniform";
const ROWS_DOMAIN: &[u8] = b"fifi/kvq-derived-rows/v1";
const METRIC_DOMAIN: &[u8] = b"fifi/kvq-derived-metric/v1";
/// The two reference counts of an `Arc`, the same figure the paged KV backing charges.
const ARC_HEADER: usize = 2 * size_of::<usize>();

/// The codec the pages are fitted with. A change here changes every identity.
pub(crate) const CODEC_VERSION: u32 = 1;
/// The most bits one component takes (`kvq_codec::fit_bits`).
pub(crate) const BIT_CAP: u8 = 8;

/// The switch word of the operator (`env_switch::parse_bool_word`): `Some(on)` for an
/// enable or disable word, `None` for unset or anything else. Split from the environment
/// read so the rule has a portable test: edition 2024 makes `std::env::set_var` unsafe and
/// the crate denies `unsafe`.
pub(crate) fn override_from(raw: Option<&str>) -> Option<bool> {
    raw.and_then(|raw| crate::env_switch::parse_bool_word(raw, false))
}

/// Off until a native code-domain kernel reads the pages and its device parity passes.
pub(crate) fn qualified_default() -> bool {
    false
}

/// The switch for a raw environment value: the operator's word, else the default.
pub(crate) fn enabled_from(raw: Option<&str>) -> bool {
    override_from(raw).unwrap_or_else(qualified_default)
}

/// Whether derived pages are fitted in this process (`FIFI_KVQ_DERIVED_STATE`).
pub(crate) fn enabled() -> bool {
    enabled_from(std::env::var(DERIVED_STATE_VAR).ok().as_deref())
}

/// Default-off until real-text cross-family quality qualification passes.
pub(crate) fn uniform_bits_default() -> bool {
    false
}

/// Tri-state resolution for `FIFI_KVQ_UNIFORM_BITS`: operator word, else default-off.
pub(crate) fn uniform_bits_from(raw: Option<&str>) -> bool {
    override_from(raw).unwrap_or_else(uniform_bits_default)
}

/// Whether KVQ derived-page fitting uses uniform component bit widths (`FIFI_KVQ_UNIFORM_BITS`).
pub(crate) fn uniform_bits_enabled() -> bool {
    uniform_bits_from(std::env::var(UNIFORM_BITS_VAR).ok().as_deref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Plane {
    Key,
    Value,
}

impl Plane {
    pub(crate) fn is_v(self) -> bool {
        matches!(self, Self::Value)
    }

    fn avg_bits(self, config: &CodecConfig) -> f32 {
        f32::from(match self {
            Plane::Key => config.key_bits,
            Plane::Value => config.value_bits,
        })
    }
}

/// Codec configuration shared by every page of a store. Every field enters the identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CodecConfig {
    /// Rows per page. A page is fitted after this many rows are sealed.
    pub chunk_rows: usize,
    /// Average bits per K component and per V component.
    pub key_bits: u8,
    pub value_bits: u8,
}

impl CodecConfig {
    /// K2V1 at the reference chunk of 8,192 rows.
    pub const fn k2v1() -> Self {
        Self {
            chunk_rows: 8192,
            key_bits: 2,
            value_bits: 1,
        }
    }

    /// Nominal words of one packed row at a uniform allocation: offset-binary codes, then the fp16
    /// gain of V. Test-only, for the planning figure of [`budget_bytes`]. A fitted page records its
    /// actual count.
    #[cfg(test)]
    pub(crate) fn row_words(&self, plane: Plane, row_width: usize) -> usize {
        let bits = match plane {
            Plane::Key => self.key_bits,
            Plane::Value => self.value_bits,
        };
        (usize::from(bits) * row_width).div_ceil(32) + usize::from(plane.is_v())
    }
}

/// What a page derives from. Each field enters the identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PageKey {
    /// Tenant scope digest (`chunk_identity`). Pages never cross it.
    pub tenant: [u8; 32],
    /// State slot: repeated logical visits over shared weights own their rows.
    pub slot: usize,
    /// Logical visit in the recipe walk.
    pub visit: usize,
    pub kv_head: usize,
    pub plane: Plane,
    /// First canonical row (token position) and row count of the page.
    pub first_row: u64,
    pub rows: usize,
}

/// The canonical inputs a page was fitted from, kept for revalidation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DerivedInputs {
    pub key: PageKey,
    pub row_width: usize,
    /// SHA-256 of the exact rows, contiguous row by row.
    pub row_digest: [u8; 32],
    /// SHA-256 of the metric.
    pub metric_digest: [u8; 32],
}

/// SHA-256 over every transformation input of one page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DerivedIdentity([u8; 32]);

impl DerivedIdentity {
    fn of(config: &CodecConfig, inputs: &DerivedInputs) -> Self {
        Self::of_mode(config, inputs, false)
    }

    fn of_mode(config: &CodecConfig, inputs: &DerivedInputs, uniform_bits: bool) -> Self {
        let k = &inputs.key;
        let mut words = Vec::with_capacity(88);
        for v in [
            u64::from(CODEC_VERSION),
            u64::from(BIT_CAP),
            config.chunk_rows as u64,
            u64::from(config.key_bits),
            u64::from(config.value_bits),
            k.slot as u64,
            k.visit as u64,
            k.kv_head as u64,
            u64::from(k.plane.is_v()),
            k.first_row,
            k.rows as u64,
            inputs.row_width as u64,
        ] {
            words.extend_from_slice(&v.to_le_bytes());
        }
        let domain = if uniform_bits {
            IDENTITY_DOMAIN_UNIFORM
        } else {
            IDENTITY_DOMAIN
        };
        Self(digest(&[
            domain,
            &k.tenant,
            &words,
            &inputs.row_digest,
            &inputs.metric_digest,
        ]))
    }
}

fn digest(parts: &[&[u8]]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update(part);
    }
    hash.finalize().into()
}

/// Digest of exact rows in the page's contiguous order.
pub(crate) fn row_digest(rows: &[f32]) -> [u8; 32] {
    let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    digest(&[ROWS_DOMAIN, &bytes])
}

fn metric_digest(metric: &[f64]) -> [u8; 32] {
    let bytes: Vec<u8> = metric.iter().flat_map(|v| v.to_le_bytes()).collect();
    digest(&[METRIC_DOMAIN, &bytes])
}

/// A borrowed view of one canonical K or V plane.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlaneView<'a> {
    /// `fed * stride` floats: row `r` at `r * stride`, head `h` at `h * row_width` in it.
    pub floats: &'a [f32],
    pub stride: usize,
    pub row_width: usize,
}

#[derive(Debug)]
pub(crate) enum DerivedError {
    /// The page reaches beyond the committed rows. Only sealed rows are fitted.
    UnsealedRows {
        first_row: u64,
        rows: usize,
        committed: usize,
    },
    /// The plane or the metric does not have the shape the key asks for.
    Shape { expected: usize, got: usize },
    /// The codec refused the rows.
    Fit(kvq_codec::FitError),
    /// The host-byte quota cannot hold the page.
    OverQuota { need: usize, limit: usize },
}

impl fmt::Display for DerivedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsealedRows {
                first_row,
                rows,
                committed,
            } => write!(
                f,
                "derived page rows {first_row}..{} reach beyond the {committed} committed rows",
                first_row + *rows as u64
            ),
            Self::Shape { expected, got } => {
                write!(
                    f,
                    "derived page input holds {got} floats, expected {expected}"
                )
            }
            Self::Fit(e) => write!(f, "derived page fit: {e}"),
            Self::OverQuota { need, limit } => {
                write!(
                    f,
                    "derived page needs {need} bytes, the quota holds {limit}"
                )
            }
        }
    }
}

/// One fitted page. Clones of a store share the page and its charge.
pub(crate) struct DerivedPage {
    identity: DerivedIdentity,
    inputs: DerivedInputs,
    table: Table,
    /// `rows * row_words` words in the `kvq_codec::pack_rows` layout.
    packed: Vec<u32>,
    /// Code words of one row without the gain word.
    words: usize,
    inv8: Vec<i8>,
    aux: Vec<f32>,
    bytes: usize,
    _charge: Charge,
}

impl DerivedPage {
    pub(crate) fn identity(&self) -> DerivedIdentity {
        self.identity
    }

    pub(crate) fn inputs(&self) -> &DerivedInputs {
        &self.inputs
    }

    pub(crate) fn table(&self) -> &Table {
        &self.table
    }

    pub(crate) fn packed_rows(&self) -> &[u32] {
        &self.packed
    }

    /// Packed words of one row, the gain word included.
    pub(crate) fn row_words(&self) -> usize {
        self.words + usize::from(self.inputs.key.plane.is_v())
    }

    /// Inputs of the kernel's dequantization table (`kvq_codec::pack_table`).
    pub(crate) fn table_words(&self) -> (&[i8], &[f32]) {
        (&self.inv8, &self.aux)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

/// The derived pages of one host state, charged against one host-byte quota.
pub(crate) struct DerivedStore {
    quota: Arc<Quota>,
    /// Tenant scope of the state (`chunk_identity::tenant_scope_digest`). It enters every page key.
    tenant: [u8; 32],
    config: CodecConfig,
    pages: Vec<(DerivedIdentity, Arc<DerivedPage>)>,
    /// Rows already offered to the fitter in whole chunks.
    offered: usize,
    /// Fits the codec or the quota refused since the store was built.
    failures: usize,
}

impl Clone for DerivedStore {
    fn clone(&self) -> Self {
        Self {
            quota: Arc::clone(&self.quota),
            tenant: self.tenant,
            config: self.config.clone(),
            pages: self.pages.clone(),
            offered: self.offered,
            failures: self.failures,
        }
    }
}

impl fmt::Debug for DerivedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DerivedStore")
            .field("config", &self.config)
            .field("pages", &self.pages.len())
            .field("bytes", &self.bytes())
            .field("failures", &self.failures)
            .finish()
    }
}

impl DerivedStore {
    pub(crate) fn new(quota: Arc<Quota>, tenant: [u8; 32], config: CodecConfig) -> Self {
        Self {
            quota,
            tenant,
            config,
            pages: Vec::new(),
            offered: 0,
            failures: 0,
        }
    }

    pub(crate) fn config(&self) -> &CodecConfig {
        &self.config
    }

    /// Binds this store's underlying [`Quota`] to a shared [`ResourceLedger`] so every derived
    /// page allocation, truncate, and drop is reflected in `GlobalKv`.
    pub(crate) fn bind_resource_ledger(
        &self,
        ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
    ) {
        self.quota.attach_resource_ledger(
            ledger,
            domain,
            crate::family::mem::resource_ledger::ResourceCategory::GlobalKv,
        );
    }

    pub(crate) fn len(&self) -> usize {
        self.pages.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Bytes the pages hold charged.
    pub(crate) fn bytes(&self) -> usize {
        self.pages.iter().map(|(_, page)| page.bytes).sum()
    }

    pub(crate) fn failures(&self) -> usize {
        self.failures
    }

    pub(crate) fn get(&self, identity: &DerivedIdentity) -> Option<&DerivedPage> {
        self.pages
            .iter()
            .find(|(id, _)| id == identity)
            .map(|(_, page)| page.as_ref())
    }

    pub(crate) fn pages(&self) -> impl Iterator<Item = &DerivedPage> {
        self.pages.iter().map(|(_, page)| page.as_ref())
    }

    /// Rows already offered to the fitter in whole chunks of the configuration.
    pub(crate) fn offered_rows(&self) -> usize {
        self.offered
    }

    pub(crate) fn set_offered_rows(&mut self, rows: usize) {
        self.offered = rows;
    }

    /// Fit a page over sealed rows of `plane`: head `key.kv_head` of each row
    /// `key.first_row + r`, `committed` being the caller's committed row count. A page of
    /// equal identity is returned as is, so a refit charges nothing twice. A refusal is
    /// counted in `failures` and leaves the store unchanged.
    pub(crate) fn fit(
        &mut self,
        key: PageKey,
        plane: PlaneView<'_>,
        committed: usize,
        metric: &[f64],
    ) -> Result<DerivedIdentity, DerivedError> {
        self.fit_window(key, plane, 0, committed, metric)
    }

    /// Like [`Self::fit`], where `plane` begins at canonical row `plane_first_row` (so callers
    /// need not mirror rows before `key.first_row` while preserving canonical `DerivedIdentity`).
    pub(crate) fn fit_window(
        &mut self,
        key: PageKey,
        plane: PlaneView<'_>,
        plane_first_row: u64,
        committed: usize,
        metric: &[f64],
    ) -> Result<DerivedIdentity, DerivedError> {
        match self.fit_inner(key, plane, plane_first_row, committed, metric) {
            Ok(identity) => Ok(identity),
            Err(e) => {
                self.failures += 1;
                Err(e)
            }
        }
    }

    fn fit_inner(
        &mut self,
        key: PageKey,
        plane: PlaneView<'_>,
        plane_first_row: u64,
        committed: usize,
        metric: &[f64],
    ) -> Result<DerivedIdentity, DerivedError> {
        // the state's tenant scope, not the caller's word, owns the page
        let key = PageKey {
            tenant: self.tenant,
            ..key
        };
        let end = key
            .first_row
            .checked_add(key.rows as u64)
            .filter(|&end| end <= committed as u64);
        let Some(end) = end else {
            return Err(DerivedError::UnsealedRows {
                first_row: key.first_row,
                rows: key.rows,
                committed,
            });
        };
        let (n, stride) = (plane.row_width, plane.stride);
        let Some(local_start) = key.first_row.checked_sub(plane_first_row) else {
            return Err(DerivedError::Shape {
                expected: key.first_row as usize,
                got: plane_first_row as usize,
            });
        };
        let local_end = local_start.saturating_add(key.rows as u64);
        let need = stride.saturating_mul(local_end as usize);
        if key.rows == 0 || n == 0 || need > plane.floats.len() {
            return Err(DerivedError::Shape {
                expected: need,
                got: plane.floats.len(),
            });
        };
        if metric.len() != n * n {
            return Err(DerivedError::Shape {
                expected: n * n,
                got: metric.len(),
            });
        }
        let head = key.kv_head * n;
        let mut rows = Vec::with_capacity(key.rows * n);
        let _ = end;
        for r in local_start as usize..local_end as usize {
            let row = &plane.floats[r * stride + head..r * stride + head + n];
            rows.extend_from_slice(row);
        }
        let inputs = DerivedInputs {
            key,
            row_width: n,
            row_digest: row_digest(&rows),
            metric_digest: metric_digest(metric),
        };
        let uniform_bits = uniform_bits_enabled();
        let identity = DerivedIdentity::of_mode(&self.config, &inputs, uniform_bits);
        if let Some(page) = self.get(&identity) {
            return Ok(page.identity());
        }

        let is_v = key.plane.is_v();
        let mut table = Table::new(n, is_v);
        kvq_codec::fit_with_uniform(
            &mut table,
            &rows,
            metric,
            key.plane.avg_bits(&self.config),
            is_v,
            uniform_bits,
        )
        .map_err(DerivedError::Fit)?;
        let mut codes = vec![0i8; rows.len()];
        let mut gain = vec![0.0f32; if is_v { key.rows } else { 0 }];
        kvq_codec::encode(&table, &rows, &mut codes, &mut gain);
        let words = kvq_codec::pack_words(&table);
        let mut packed = vec![0u32; key.rows * (words + usize::from(is_v))];
        kvq_codec::pack_rows(&table, &codes, &gain, &mut packed);
        let mut inv8 = vec![0i8; n * n];
        let mut aux = vec![0.0f32; 3 * n];
        kvq_codec::pack_table(&table, &mut inv8, &mut aux);

        // mu, sigma, step and both transform matrices of the table, the kernel table,
        // the packed rows, the page and its `Arc`.
        let floats = 2 * n * n + 4 * n + 3 * n;
        let bytes = size_of::<DerivedPage>()
            + ARC_HEADER
            + floats * size_of::<f32>()
            + n * n
            + packed.capacity() * size_of::<u32>();
        let charge = self.charge(bytes)?;
        let page = Arc::new(DerivedPage {
            identity,
            inputs,
            table,
            packed,
            words,
            inv8,
            aux,
            bytes,
            _charge: charge,
        });
        self.pages.push((identity, page));
        Ok(identity)
    }

    /// The rows of one page back through the reference decoder.
    pub(crate) fn decode(&self, page: &DerivedPage, out: &mut [f32]) -> Result<(), DerivedError> {
        let (n, rows) = (page.inputs.row_width, page.inputs.key.rows);
        if out.len() != rows * n {
            return Err(DerivedError::Shape {
                expected: rows * n,
                got: out.len(),
            });
        }
        let mut codes = vec![0i8; rows * n];
        let mut gain = vec![
            0.0f32;
            if page.inputs.key.plane.is_v() {
                rows
            } else {
                0
            }
        ];
        kvq_codec::unpack_rows(&page.table, &page.packed, &mut codes, &mut gain);
        kvq_codec::decode(&page.table, &codes, &gain, out);
        Ok(())
    }

    /// Drop every page that reaches beyond `committed` rows (rollback). Returns the count dropped.
    pub(crate) fn truncate(&mut self, committed: usize) -> usize {
        let before = self.pages.len();
        self.pages.retain(|(_, page)| {
            let k = page.inputs.key;
            k.first_row + k.rows as u64 <= committed as u64
        });
        self.offered = self
            .offered
            .min(committed / self.config.chunk_rows * self.config.chunk_rows);
        before - self.pages.len()
    }

    /// Drop every page whose canonical rows no longer digest as fitted. Returns the count dropped.
    pub(crate) fn revalidate(
        &mut self,
        current_row_digest: impl Fn(&DerivedInputs) -> [u8; 32],
    ) -> usize {
        let before = self.pages.len();
        self.pages
            .retain(|(_, page)| current_row_digest(&page.inputs) == page.inputs.row_digest);
        before - self.pages.len()
    }

    /// Drop every page (the whole state is replaced or reset).
    pub(crate) fn clear(&mut self) {
        self.pages.clear();
        self.offered = 0;
    }

    /// The one place derived bytes enter a ledger (`Quota` bound to
    /// [`crate::family::mem::resource_ledger::ResourceLedger`] via [`Self::bind_resource_ledger`],
    /// aligned with `ResourceCostEstimator`/`MemoryHeadroomInput`).
    fn charge(&self, bytes: usize) -> Result<Charge, DerivedError> {
        Charge::new(&self.quota, bytes).map_err(|_| DerivedError::OverQuota {
            need: bytes,
            limit: self.quota.limit(),
        })
    }
}

/// Bytes the K2V1 pages of one state hold: `visits * heads` K and V pages per chunk of `rows`, each
/// with its kernel table. A test-only planning figure that pins the ledger's numbers. The fitted
/// pages report their own.
#[cfg(test)]
pub(crate) fn budget_bytes(
    visits: usize,
    heads: usize,
    row_width: usize,
    rows: usize,
    config: &CodecConfig,
) -> u64 {
    let chunks = rows.div_ceil(config.chunk_rows) as u64;
    let pages = chunks * (visits * heads) as u64;
    let k = config.row_words(Plane::Key, row_width) as u64;
    let v = config.row_words(Plane::Value, row_width) as u64;
    let codes = pages * config.chunk_rows as u64 * (k + v) * size_of::<u32>() as u64;
    // int8 inverse, three aux floats per dimension, the 32-byte identity of one table
    let table = row_width as u64 * row_width as u64 + 3 * row_width as u64 * 4 + 32;
    codes + pages * 2 * table
}

#[cfg(test)]
mod tests;
