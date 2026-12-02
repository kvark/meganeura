//! Unified contraction fusion slots, canonical affine/indirect [`IndexMap`],
//! neighbour-reading [`Footprint`], and declared [`SlotCapabilities`].
//!
//! Every contraction family (dense matmul, GEMV, implicit-GEMM conv,
//! grad-input conv, Winograd) exposes two typed fusion hooks over logical
//! coordinates `(batch, row, col, k)`:
//! - **Load slot** (`LoadSlot`): prologue transforms, extra operand loads, and
//!   input gathers.
//! - **Store slot** (`StoreSlot`): epilogue DAGs, extra operand loads,
//!   neighbour-reading stages (e.g. RoPE), and output scatters.
//!
//! All indexing patterns (per-row, per-column, per-batch-row, broadcast,
//! per-element, post-scatter, permute, 2D transpose, 2× upsample, paired slice,
//! embedding gather, and KV-cache row write) are instances of one struct,
//! [`IndexMap`], parameterized by buffer handle type `B`:
//! - `B = BufferRef` on [`super::Dispatch`] (carries live buffer handles for
//!   dependency tracking and runtime binding);
//! - `B = ()` in kernel `Code` pipeline keys (canonicalized: unit axes dropped,
//!   contiguous runs merged, no mirror enums).

use super::{BufferRef, Dispatch};
use crate::schedule::{PointwiseDAG, Pw};
use serde::{Deserialize, Serialize};

/// Logical coordinate axis available inside a contraction's load or store hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Coord {
    /// Batch / image index (`0` for unbatched 2D products).
    Batch,
    /// Output row or channel (`gr` in load hooks, `row` in store hooks).
    Row,
    /// Output column or spatial pixel (`col` in store hooks).
    Col,
    /// Reduction axis (`tc` in load hooks).
    K,
    /// Flat pre-scatter element index (`idx` in store hooks, `gr * k + tc` in load hooks).
    Flat,
    /// Flat post-scatter element index (`out_idx` in store hooks).
    ScatteredFlat,
    /// Batched row index (`image * m + row` / `batch_row`).
    BatchRow,
    /// Per-plane base offset (`c_base`, e.g. `n * output_stride` or `0u`).
    PlaneBase,
    /// Input spatial height coordinate (`ih` in NCHW / Winograd load hooks).
    InH,
    /// Input spatial width coordinate (`iw` in NCHW / Winograd load hooks).
    InW,
}

/// Multiplier for an affine term or indirect index: either a compile-time
/// constant or a runtime contraction dimension from shader uniforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Stride {
    /// Compile-time constant element stride.
    Const(u32),
    /// Runtime `M` dimension (rows per plane).
    M,
    /// Runtime `N` dimension (columns per plane).
    N,
    /// Runtime `K` dimension (reduction extent).
    K,
}

/// One affine term `((coord / div) % modulus) * stride` in an [`IndexMap`].
///
/// `div` is `>= 1` (`1` = no division). `modulus == 0` means unbounded (no `%`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AffineTerm {
    pub coord: Coord,
    pub div: u32,
    pub modulus: u32,
    pub stride: Stride,
}

/// Bounds behavior for an indirect index loaded from a `u32` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IndexBound {
    /// Clamp the loaded index to `0..limit` via `min(idx, limit - 1)` (e.g. embedding gather).
    Clamp(u32),
    /// Guard the memory access on `idx < limit` (e.g. KV-cache row write).
    Guard(u32),
}

/// Optional single-level indirection in an [`IndexMap`]:
/// loads `u = buf[coord]` (or `buf[0u]` when `coord` is `None`), applies
/// `bound`, and adds `u * stride` to the affine address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Indirection<B = BufferRef> {
    pub buf: B,
    pub coord: Option<Coord>,
    pub bound: IndexBound,
    pub stride: Stride,
}

impl<B> Indirection<B> {
    /// Strip buffer handles to produce the pipeline-key form `Indirection<()>`.
    pub fn strip_buffers(&self) -> Indirection<()> {
        Indirection {
            buf: (),
            coord: self.coord,
            bound: self.bound,
            stride: self.stride,
        }
    }

    /// Re-attach a placeholder or concrete buffer handle.
    pub fn with_buf<B2>(&self, buf: B2) -> Indirection<B2> {
        Indirection {
            buf,
            coord: self.coord,
            bound: self.bound,
            stride: self.stride,
        }
    }
}

/// Unified affine + optional single-indirection coordinate map:
///
/// `index = Σ ((coord / div) % modulus) * stride + indirection + base`
///
/// Covers every load broadcast, gather, and output scatter pattern in one type.
/// Call [`Self::canonical_key`] to obtain the canonical pipeline key (`IndexMap<()>`),
/// dropping unit axes and merging contiguous runs.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(bound(serialize = "B: Serialize", deserialize = "B: Deserialize<'de>"))]
pub struct IndexMap<B = BufferRef> {
    pub terms: Vec<AffineTerm>,
    #[serde(default)]
    pub base: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indirection: Option<Indirection<B>>,
}

impl<B> IndexMap<B> {
    /// Construct an affine-only map and canonicalize it immediately.
    pub fn affine(terms: Vec<AffineTerm>, base: u32) -> Self {
        let mut map = Self {
            terms,
            base,
            indirection: None,
        };
        map.canonicalize();
        map
    }

    /// Constant offset `base` (e.g. `0u` for scalar broadcast).
    pub fn constant(base: u32) -> Self {
        Self {
            terms: Vec::new(),
            base,
            indirection: None,
        }
    }

    /// Single-axis identity map (`coord`).
    pub fn axis(coord: Coord) -> Self {
        Self::affine(
            vec![AffineTerm {
                coord,
                div: 1,
                modulus: 0,
                stride: Stride::Const(1),
            }],
            0,
        )
    }

    /// Pre-scatter flat element index (`Flat`).
    pub fn per_element() -> Self {
        Self::axis(Coord::Flat)
    }

    /// Per-column broadcast (`Col`).
    pub fn per_col() -> Self {
        Self::axis(Coord::Col)
    }

    /// Per-row / per-channel broadcast (`Row`).
    pub fn per_row() -> Self {
        Self::axis(Coord::Row)
    }

    /// Per-K-column broadcast (`K`).
    pub fn per_k_col() -> Self {
        Self::axis(Coord::K)
    }

    /// Per-batch-row broadcast (`BatchRow`).
    pub fn per_batch_row() -> Self {
        Self::axis(Coord::BatchRow)
    }

    /// Pre-scatter flat broadcast `(Flat / divisor) % modulus`.
    pub fn broadcast(divisor: u32, modulus: u32) -> Self {
        Self::affine(
            vec![AffineTerm {
                coord: Coord::Flat,
                div: divisor.max(1),
                modulus,
                stride: Stride::Const(1),
            }],
            0,
        )
    }

    /// Post-scatter flat element index (`ScatteredFlat`).
    pub fn per_scattered_element() -> Self {
        Self::axis(Coord::ScatteredFlat)
    }

    /// Post-scatter flat broadcast `(ScatteredFlat / divisor) % modulus`.
    pub fn broadcast_scattered(divisor: u32, modulus: u32) -> Self {
        Self::affine(
            vec![AffineTerm {
                coord: Coord::ScatteredFlat,
                div: divisor.max(1),
                modulus,
                stride: Stride::Const(1),
            }],
            0,
        )
    }

    /// 2D plane transpose `PlaneBase + Col * M + Row`.
    pub fn transpose_2d() -> Self {
        Self::affine(
            vec![
                AffineTerm {
                    coord: Coord::PlaneBase,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(1),
                },
                AffineTerm {
                    coord: Coord::Col,
                    div: 1,
                    modulus: 0,
                    stride: Stride::M,
                },
                AffineTerm {
                    coord: Coord::Row,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(1),
                },
            ],
            0,
        )
    }

    /// Bijective (or broadcast-strided) axis permutation decomposing `Flat`
    /// along `dims` (outermost to innermost) and summing `coord_a * strides[a]`.
    ///
    /// Unit axes (`dims[a] <= 1`) and zero-stride axes are dropped, the
    /// effective outermost axis omits its redundant modulo (making the map
    /// batch-size independent), and contiguous runs merge automatically.
    pub fn permute(dims: &[u32], strides: &[u32]) -> Self {
        assert_eq!(dims.len(), strides.len());
        let mut suffix = vec![1u32; dims.len()];
        for a in (0..dims.len().saturating_sub(1)).rev() {
            suffix[a] = suffix[a + 1].saturating_mul(dims[a + 1].max(1));
        }
        let mut terms = Vec::with_capacity(dims.len());
        let mut prefix_prod = 1u32;
        for a in 0..dims.len() {
            let d = dims[a];
            let s = strides[a];
            if d > 1 && s != 0 {
                let modulus = if prefix_prod == 1 { 0 } else { d };
                terms.push(AffineTerm {
                    coord: Coord::Flat,
                    div: suffix[a],
                    modulus,
                    stride: Stride::Const(s),
                });
            }
            prefix_prod = prefix_prod.saturating_mul(d.max(1));
        }
        Self::affine(terms, 0)
    }

    /// Row-strided slice `Row * stride + K + base` (for `PairedSlice` / SwiGLU
    /// / GeGLU concatenated inputs).
    pub fn paired_slice(stride: u32, base: u32) -> Self {
        Self::affine(
            vec![
                AffineTerm {
                    coord: Coord::Row,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(stride),
                },
                AffineTerm {
                    coord: Coord::K,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(1),
                },
            ],
            base,
        )
    }

    /// Row-strided column index `Row * stride + Col + base` (for paired-half
    /// store epilogues such as `SwiGLUConcatGrad` / `GeGLUConcatGrad`).
    pub fn row_strided_col(stride: u32, base: u32) -> Self {
        Self::affine(
            vec![
                AffineTerm {
                    coord: Coord::Row,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(stride),
                },
                AffineTerm {
                    coord: Coord::Col,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(1),
                },
            ],
            base,
        )
    }

    /// Nearest-neighbor 2× spatial upsample over NCHW logical coordinates:
    /// `BatchRow * (in_h * in_w) + (InH / 2) * in_w + (InW / 2)`.
    pub fn upsample_2x(in_h: u32, in_w: u32) -> Self {
        Self::affine(
            vec![
                AffineTerm {
                    coord: Coord::BatchRow,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(in_h * in_w),
                },
                AffineTerm {
                    coord: Coord::InH,
                    div: 2,
                    modulus: 0,
                    stride: Stride::Const(in_w),
                },
                AffineTerm {
                    coord: Coord::InW,
                    div: 2,
                    modulus: 0,
                    stride: Stride::Const(1),
                },
            ],
            0,
        )
    }

    /// Indirect token-ID embedding gather:
    /// `min(indices_buf[Row], table_rows - 1) * K + K`.
    pub fn embedding(indices_buf: B, table_rows: u32) -> Self {
        let mut map = Self {
            terms: vec![AffineTerm {
                coord: Coord::K,
                div: 1,
                modulus: 0,
                stride: Stride::Const(1),
            }],
            base: 0,
            indirection: Some(Indirection {
                buf: indices_buf,
                coord: Some(Coord::Row),
                bound: IndexBound::Clamp(table_rows),
                stride: Stride::K,
            }),
        };
        map.canonicalize();
        map
    }

    /// Indirect single-row KV-cache write scatter:
    /// `if pos_buf[0] < cache_rows { pos_buf[0] * N + Col }`.
    pub fn cache_write_row(pos_buf: B, cache_rows: u32) -> Self {
        let mut map = Self {
            terms: vec![AffineTerm {
                coord: Coord::Col,
                div: 1,
                modulus: 0,
                stride: Stride::Const(1),
            }],
            base: 0,
            indirection: Some(Indirection {
                buf: pos_buf,
                coord: None,
                bound: IndexBound::Guard(cache_rows),
                stride: Stride::N,
            }),
        };
        map.canonicalize();
        map
    }

    /// Canonicalize in place:
    /// 1. Normalize `div == 0` to `1`.
    /// 2. Drop zero-stride terms (`Stride::Const(0)`) and unit axes (`modulus == 1`).
    /// 3. Merge adjacent contiguous constant-stride runs on the same coordinate:
    ///    `((c / (d * m)) % M) * (s * m) + ((c / d) % m) * s == ((c / d) % (M * m)) * s`.
    /// 4. Sort terms canonically so semantically equal maps share pipeline keys.
    pub fn canonicalize(&mut self) {
        for t in &mut self.terms {
            if t.div == 0 {
                t.div = 1;
            }
        }
        self.terms
            .retain(|t| t.stride != Stride::Const(0) && t.modulus != 1);

        // Iteratively merge contiguous runs on the same coord (e.g. adjacent
        // non-transposed permute axes or identity permutations).
        loop {
            let mut merged = false;
            'outer: for i in 0..self.terms.len() {
                let inner = self.terms[i];
                let (Stride::Const(s_in), m_in) = (inner.stride, inner.modulus) else {
                    continue;
                };
                if m_in == 0 {
                    continue;
                }
                let Some(expected_div) = inner.div.checked_mul(m_in) else {
                    continue;
                };
                let Some(expected_stride) = s_in.checked_mul(m_in) else {
                    continue;
                };
                for j in 0..self.terms.len() {
                    if i == j {
                        continue;
                    }
                    let outer = self.terms[j];
                    if outer.coord == inner.coord
                        && outer.div == expected_div
                        && outer.stride == Stride::Const(expected_stride)
                    {
                        let new_mod = if outer.modulus == 0 {
                            0
                        } else {
                            let Some(prod) = outer.modulus.checked_mul(m_in) else {
                                continue;
                            };
                            prod
                        };
                        self.terms[i] = AffineTerm {
                            coord: inner.coord,
                            div: inner.div,
                            modulus: new_mod,
                            stride: Stride::Const(s_in),
                        };
                        self.terms.remove(j);
                        merged = true;
                        break 'outer;
                    }
                }
            }
            if !merged {
                break;
            }
        }

        self.terms.sort_unstable();
    }

    /// Return the canonical pipeline key (`IndexMap<()>`), with buffer handles
    /// stripped and affine terms normalized.
    pub fn canonical_key(&self) -> IndexMap<()> {
        let mut key = IndexMap {
            terms: self.terms.clone(),
            base: self.base,
            indirection: self.indirection.as_ref().map(Indirection::strip_buffers),
        };
        key.canonicalize();
        key
    }

    /// Return a copy with `delta` added to `self.base` (e.g. second lane of a
    /// `PairedSlice`).
    pub fn with_added_base(&self, delta: u32) -> Self
    where
        B: Clone,
    {
        Self {
            terms: self.terms.clone(),
            base: self.base.saturating_add(delta),
            indirection: self.indirection.clone(),
        }
    }

    /// Map the optional indirection buffer handle to a new type.
    pub fn map_buf<B2>(&self, f: impl FnOnce(&B) -> B2) -> IndexMap<B2> {
        IndexMap {
            terms: self.terms.clone(),
            base: self.base,
            indirection: self
                .indirection
                .as_ref()
                .map(|ind| ind.with_buf(f(&ind.buf))),
        }
    }

    /// Optional indirection `u32` buffer carried by this map.
    pub fn indirect_buf(&self) -> Option<&B> {
        self.indirection.as_ref().map(|ind| &ind.buf)
    }

    /// True if this map is the bare identity `Flat` index (no indirection, no base).
    pub fn is_identity_flat(&self) -> bool {
        self.indirection.is_none()
            && self.base == 0
            && self.terms.len() == 1
            && self.terms[0]
                == AffineTerm {
                    coord: Coord::Flat,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(1),
                }
    }

    /// True if this map reads or writes a single `Row` or `K` axis (the legacy
    /// simple multiplicative RmsNorm factor pattern supported by `CooperativeTiled`).
    pub fn is_simple_row_or_k(&self) -> bool {
        self.indirection.is_none()
            && self.base == 0
            && self.terms.len() == 1
            && matches!(self.terms[0].coord, Coord::Row | Coord::K)
            && self.terms[0].div == 1
            && self.terms[0].modulus == 0
            && self.terms[0].stride == Stride::Const(1)
    }

    /// True if this map is a 2D transpose (`Row` has unit stride and `Col` has
    /// stride `M`), so cooperative shared-memory scratch can be read
    /// column-major to keep global stores coalesced.
    pub fn is_row_contiguous_transpose(&self) -> bool {
        self.indirection.is_none()
            && self.base == 0
            && self.terms.iter().any(|t| {
                t.coord == Coord::Row
                    && t.div == 1
                    && t.modulus == 0
                    && t.stride == Stride::Const(1)
            })
            && self.terms.iter().any(|t| {
                t.coord == Coord::Col && t.div == 1 && t.modulus == 0 && t.stride == Stride::M
            })
    }

    /// If this map is the exact canonical guarded row-write scatter
    /// (`CacheWriteRow`: `pos_buf[0] * N + Col`, with `base == 0` and no extra
    /// terms), return its `cache_rows` bound.
    pub fn cache_write_rows(&self) -> Option<u32> {
        if self.base != 0
            || self.terms.len() != 1
            || self.terms[0]
                != (AffineTerm {
                    coord: Coord::Col,
                    div: 1,
                    modulus: 0,
                    stride: Stride::Const(1),
                })
        {
            return None;
        }
        match self.indirection {
            Some(Indirection {
                coord: None,
                bound: IndexBound::Guard(rows),
                stride: Stride::N,
                ..
            }) => Some(rows),
            _ => None,
        }
    }

    /// Check that every coordinate referenced by this map's affine terms and
    /// optional indirection is provided by the target hook site.
    pub fn validate_coords(&self, allowed: &[Coord]) -> Result<(), String> {
        for term in &self.terms {
            if !allowed.contains(&term.coord) {
                return Err(format!(
                    "IndexMap references coordinate {:?} which is not provided at this slot site",
                    term.coord
                ));
            }
        }
        if let Some(ref ind) = self.indirection
            && let Some(coord) = ind.coord
            && !allowed.contains(&coord)
        {
            return Err(format!(
                "IndexMap indirection references coordinate {:?} which is not provided at this slot site",
                coord
            ));
        }
        Ok(())
    }

    /// True if this map is valid as a `WinogradInputTransform` gather (affine
    /// spatial upsample or flat permute, with no indirection).
    pub fn is_winograd_gather(&self) -> bool {
        self.indirection.is_none()
            && self.terms.iter().all(|t| {
                matches!(
                    t.coord,
                    Coord::Flat | Coord::BatchRow | Coord::InH | Coord::InW
                )
            })
    }

    /// True if this map references `Coord::ScatteredFlat`.
    pub fn uses_scattered_flat(&self) -> bool {
        self.terms.iter().any(|t| t.coord == Coord::ScatteredFlat)
    }

    /// Emit the WGSL `u32` index expression for this map in `env`.
    pub(crate) fn emit_wgsl(&self, env: &CoordEnv<'_>) -> String {
        let mut parts: Vec<String> = Vec::new();
        for term in &self.terms {
            let coord_expr = env.coord(term.coord);
            if coord_expr == "0u" {
                continue;
            }
            let mut expr = if term.div > 1 {
                format!("({} / {}u)", atom(coord_expr), term.div)
            } else {
                coord_expr.to_owned()
            };
            if term.modulus > 0 {
                expr = format!("({} % {}u)", atom(&expr), term.modulus);
            }
            let scaled = match term.stride {
                Stride::Const(0) => continue,
                Stride::Const(1) => expr,
                Stride::Const(s) => format!("{} * {s}u", atom(&expr)),
                Stride::M => format!("{} * {}", atom(&expr), atom(env.m)),
                Stride::N => format!("{} * {}", atom(&expr), atom(env.n)),
                Stride::K => format!("{} * {}", atom(&expr), atom(env.k_dim)),
            };
            parts.push(scaled);
        }
        if let Some(ref ind) = self.indirection {
            let idx_expr = match ind.coord {
                None => "0u",
                Some(c) => env.coord(c),
            };
            let loaded = format!("{}[{idx_expr}]", env.indirection_buf);
            let bounded = match ind.bound {
                IndexBound::Clamp(limit) => {
                    format!("min({loaded}, {}u)", limit.saturating_sub(1))
                }
                IndexBound::Guard(_) => loaded,
            };
            let scaled = match ind.stride {
                Stride::Const(0) => None,
                Stride::Const(1) => Some(bounded),
                Stride::Const(s) => Some(format!("{} * {s}u", atom(&bounded))),
                Stride::M => Some(format!("{} * {}", atom(&bounded), atom(env.m))),
                Stride::N => Some(format!("{} * {}", atom(&bounded), atom(env.n))),
                Stride::K => Some(format!("{} * {}", atom(&bounded), atom(env.k_dim))),
            };
            if let Some(s) = scaled {
                parts.push(s);
            }
        }
        if self.base > 0 {
            parts.push(format!("{}u", self.base));
        }
        if parts.is_empty() {
            "0u".to_owned()
        } else {
            parts.join(" + ")
        }
    }

    /// Emit the optional WGSL guard predicate for an [`IndexBound::Guard`]
    /// indirection (e.g. `scatter_pos_buf[0u] < 128u`).
    #[cfg(test)]
    pub(crate) fn emit_guard(&self, env: &CoordEnv<'_>) -> Option<String> {
        let ind = self.indirection.as_ref()?;
        let IndexBound::Guard(limit) = ind.bound else {
            return None;
        };
        let idx_expr = match ind.coord {
            None => "0u",
            Some(c) => env.coord(c),
        };
        Some(format!("{}[{idx_expr}] < {limit}u", env.indirection_buf))
    }
}

/// WGSL variable-name environment for [`IndexMap::emit_wgsl`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct CoordEnv<'a> {
    pub batch: &'a str,
    pub row: &'a str,
    pub col: &'a str,
    pub k: &'a str,
    pub flat: &'a str,
    pub scattered_flat: &'a str,
    pub batch_row: &'a str,
    pub plane_base: &'a str,
    pub in_h: &'a str,
    pub in_w: &'a str,
    pub m: &'a str,
    pub n: &'a str,
    pub k_dim: &'a str,
    pub indirection_buf: &'a str,
}

impl<'a> CoordEnv<'a> {
    /// Standard contraction store-hook environment (`row`, `col`, `idx`, `out_idx`, `batch_row`).
    pub(crate) const STORE_DEFAULT: Self = Self {
        batch: "0u",
        row: "row",
        col: "col",
        k: "0u",
        flat: "idx",
        scattered_flat: "out_idx",
        batch_row: "batch_row",
        plane_base: "0u",
        in_h: "0u",
        in_w: "0u",
        m: "params.m",
        n: "params.n",
        k_dim: "params.k",
        indirection_buf: "scatter_pos_buf",
    };

    fn coord(&self, c: Coord) -> &'a str {
        match c {
            Coord::Batch => self.batch,
            Coord::Row => self.row,
            Coord::Col => self.col,
            Coord::K => self.k,
            Coord::Flat => self.flat,
            Coord::ScatteredFlat => self.scattered_flat,
            Coord::BatchRow => self.batch_row,
            Coord::PlaneBase => self.plane_base,
            Coord::InH => self.in_h,
            Coord::InW => self.in_w,
        }
    }
}

fn atom(expr: &str) -> String {
    let is_simple = !expr.is_empty()
        && expr
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.');
    if is_simple || (expr.starts_with('(') && expr.ends_with(')')) {
        expr.to_owned()
    } else {
        format!("({expr})")
    }
}

/// Tile-local coordinate footprint required by a neighbour-reading stage
/// (such as half-split RoPE coupling `col` with `col ± head_dim / 2`, or a
/// future stencil reading a local tile neighbourhood).
///
/// Kernel families compute admission from their chosen output tile via
/// [`Footprint::fits_tile`] instead of special-casing `head_dim` per generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Footprint {
    /// Row-axis group width that must stay within one output tile (`1` = independent rows).
    pub row_group: u32,
    /// Column-axis group width that must divide the output tile width (`1` = independent cols).
    pub col_group: u32,
}

impl Footprint {
    /// Pointwise footprint (no cross-element communication within a tile).
    pub const POINTWISE: Self = Self {
        row_group: 1,
        col_group: 1,
    };

    /// Whether an output tile `[tile_rows, tile_cols]` contains every neighbour
    /// required by this footprint without cross-workgroup communication.
    pub const fn fits_tile(self, tile_rows: u32, tile_cols: u32) -> bool {
        tile_rows >= self.row_group
            && tile_rows.is_multiple_of(self.row_group)
            && tile_cols >= self.col_group
            && tile_cols.is_multiple_of(self.col_group)
    }
}

/// Position source for a fused [`NeighbourStage::RoPE`], parameterized over
/// buffer handle `B` (`BufferRef` in plans, `()` in pipeline keys).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoPEPosition<B = BufferRef> {
    /// Static `row + pos_offset` (0 extra storage buffers).
    Static { pos_offset: u32 },
    /// Dynamic offset `row + pos_offset + pairwise_pos_buf[0]` (1 `u32` buffer).
    DynamicOffset { pos_buf: B, pos_offset: u32 },
    /// Per-row absolute position `pairwise_pos_buf[row]` (1 `u32` buffer).
    PerRow { pos_buf: B },
}

impl<B> RoPEPosition<B> {
    pub fn strip_buffers(&self) -> RoPEPosition<()> {
        match *self {
            Self::Static { pos_offset } => RoPEPosition::Static { pos_offset },
            Self::DynamicOffset { pos_offset, .. } => RoPEPosition::DynamicOffset {
                pos_buf: (),
                pos_offset,
            },
            Self::PerRow { .. } => RoPEPosition::PerRow { pos_buf: () },
        }
    }

    pub fn map_buf<B2>(&self, f: impl FnOnce(&B) -> B2) -> RoPEPosition<B2> {
        match *self {
            Self::Static { pos_offset } => RoPEPosition::Static { pos_offset },
            Self::DynamicOffset {
                ref pos_buf,
                pos_offset,
            } => RoPEPosition::DynamicOffset {
                pos_buf: f(pos_buf),
                pos_offset,
            },
            Self::PerRow { ref pos_buf } => RoPEPosition::PerRow {
                pos_buf: f(pos_buf),
            },
        }
    }

    pub fn has_pos_buf(&self) -> bool {
        !matches!(*self, Self::Static { .. })
    }
}

impl RoPEPosition<BufferRef> {
    pub fn pos_buf(&self) -> Option<BufferRef> {
        match *self {
            Self::Static { .. } => None,
            Self::DynamicOffset { pos_buf, .. } | Self::PerRow { pos_buf } => Some(pos_buf),
        }
    }
}

/// Neighbour-reading epilogue stage executed after the pre-scatter
/// [`PointwiseDAG`] and before output scatter, parameterized over buffer handle
/// `B` (`BufferRef` in plans, `()` in pipeline keys).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NeighbourStage<B = BufferRef> {
    /// Half-split per-head Rotary Position Embedding coupling
    /// `(head * head_dim + d, head * head_dim + d + head_dim / 2)`.
    /// When `inverse` is true, applies the transpose rotation (`RoPEGrad`).
    RoPE {
        head_dim: u32,
        theta_bits: u32,
        position: RoPEPosition<B>,
        #[serde(default)]
        inverse: bool,
    },
}

impl<B> NeighbourStage<B> {
    /// Tile-local coordinate footprint required by this stage.
    pub const fn footprint(&self) -> Footprint {
        match *self {
            Self::RoPE { head_dim, .. } => Footprint {
                row_group: 1,
                col_group: head_dim,
            },
        }
    }

    /// Head dimension (column group width) for RoPE stages.
    pub const fn head_dim(&self) -> u32 {
        match *self {
            Self::RoPE { head_dim, .. } => head_dim,
        }
    }

    /// Strip buffer handles to produce the pipeline-key form `NeighbourStage<()>`.
    pub fn key(&self) -> NeighbourStage<()> {
        match *self {
            Self::RoPE {
                head_dim,
                theta_bits,
                ref position,
                inverse,
            } => NeighbourStage::RoPE {
                head_dim,
                theta_bits,
                position: position.strip_buffers(),
                inverse,
            },
        }
    }

    /// Re-map buffer handles (e.g. `()` -> `BufferRef(0)` for codegen).
    pub fn map_buf<B2>(&self, f: impl FnOnce(&B) -> B2) -> NeighbourStage<B2> {
        match *self {
            Self::RoPE {
                head_dim,
                theta_bits,
                ref position,
                inverse,
            } => NeighbourStage::RoPE {
                head_dim,
                theta_bits,
                position: position.map_buf(f),
                inverse,
            },
        }
    }

    pub fn has_pos_buf(&self) -> bool {
        match *self {
            Self::RoPE { ref position, .. } => position.has_pos_buf(),
        }
    }
}

impl NeighbourStage<BufferRef> {
    /// Optional `u32` position buffer read by this stage.
    pub fn pos_buf(&self) -> Option<BufferRef> {
        match *self {
            Self::RoPE { ref position, .. } => position.pos_buf(),
        }
    }
}

/// One extra input buffer bound to a load or store slot, paired with its
/// canonical [`IndexMap`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlotInput<B = BufferRef> {
    pub buf: B,
    pub map: IndexMap<()>,
}

/// Input-gather transform on a contraction's primary A operand: an [`IndexMap`]
/// computing the source address from logical coordinates, plus an optional
/// `paired_offset` when two lanes are loaded from the same primary buffer
/// (e.g. concatenated gate+up for SwiGLU/GeGLU).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(bound(serialize = "B: Serialize", deserialize = "B: Deserialize<'de>"))]
pub struct LoadGather<B = BufferRef> {
    pub map: IndexMap<B>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_offset: Option<u32>,
}

impl<B> LoadGather<B> {
    pub fn new(map: IndexMap<B>) -> Self {
        Self {
            map,
            paired_offset: None,
        }
    }

    pub fn paired(stride: u32, offset: u32) -> Self {
        Self {
            map: IndexMap::paired_slice(stride, 0),
            paired_offset: Some(offset),
        }
    }

    pub fn key(&self) -> LoadGather<()> {
        LoadGather {
            map: self.map.canonical_key(),
            paired_offset: self.paired_offset,
        }
    }

    pub fn map_buf<B2>(&self, f: impl FnOnce(&B) -> B2) -> LoadGather<B2> {
        LoadGather {
            map: self.map.map_buf(f),
            paired_offset: self.paired_offset,
        }
    }
}

/// Unified load-slot attachment (`load(operand, coords)`): optional input
/// gather, extra factor/input buffers with [`IndexMap`]s, and optional
/// [`PointwiseDAG`] (when `dag` is `None`, all extra inputs multiply the loaded
/// operand).
///
/// Parameterized by `B`: `LoadSlot<BufferRef>` lives on [`Dispatch`], while
/// `LoadSlot<()>` is the canonical pipeline key (no separate mirror struct).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(bound(serialize = "B: Serialize", deserialize = "B: Deserialize<'de>"))]
pub struct LoadSlot<B = BufferRef> {
    pub inputs: Vec<SlotInput<B>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dag: Option<PointwiseDAG>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gather: Option<LoadGather<B>>,
}

impl<B> LoadSlot<B> {
    /// Canonical pipeline key with buffer handles stripped and maps normalized.
    pub fn key(&self) -> LoadSlot<()> {
        LoadSlot {
            inputs: self
                .inputs
                .iter()
                .map(|inp| SlotInput {
                    buf: (),
                    map: inp.map.canonical_key(),
                })
                .collect(),
            dag: self.dag.clone(),
            gather: self.gather.as_ref().map(LoadGather::key),
        }
    }

    /// Extra storage buffers bound by this load slot (`inputs` + optional
    /// indirect gather buffer).
    pub fn storage_buffer_count(&self) -> usize {
        self.inputs.len()
            + usize::from(
                self.gather
                    .as_ref()
                    .is_some_and(|g| g.map.indirect_buf().is_some()),
            )
    }

    /// True when this load slot only multiplies by `PerRow`/`PerKCol` factors
    /// (no DAG, no gather — supported by `CooperativeTiled`).
    pub fn is_simple_multiplicative(&self) -> bool {
        self.dag.is_none()
            && self.gather.is_none()
            && self.inputs.iter().all(|inp| inp.map.is_simple_row_or_k())
    }
}

impl LoadSlot<BufferRef> {
    /// Optional indirect gather index buffer read by this load slot.
    pub fn gather_indices_buf(&self) -> Option<BufferRef> {
        self.gather
            .as_ref()
            .and_then(|g| g.map.indirect_buf().copied())
    }
}

impl LoadSlot<()> {
    /// Materialize a placeholder-buffer `LoadSlot<BufferRef>` for codegen
    /// helpers that don't inspect buffer IDs.
    pub(crate) fn to_placeholder(&self) -> LoadSlot<BufferRef> {
        LoadSlot {
            inputs: self
                .inputs
                .iter()
                .map(|inp| SlotInput {
                    buf: BufferRef(0),
                    map: inp.map.clone(),
                })
                .collect(),
            dag: self.dag.clone(),
            gather: self.gather.as_ref().map(|g| g.map_buf(|_| BufferRef(0))),
        }
    }
}

/// Secondary output write emitted alongside a [`StoreSlot`]'s primary store
/// at `out_idx + offset`, evaluating `dag` over the same `LoadInput(0)`
/// (pre-epilogue contraction accumulator) and `StoreSlot::inputs` (`LoadInput(1+)`).
///
/// Dual of [`LoadGather::paired_offset`]: fuses 1-to-2 paired-half backward
/// ops such as `SwiGLUConcatGrad` and `GeGLUConcatGrad` into the preceding
/// contraction without bespoke kernel logic.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PairedStore {
    pub dag: PointwiseDAG,
    pub offset: u32,
}

/// Unified store-slot attachment (`store(coords, value)`): a [`PointwiseDAG`]
/// over `LoadInput(0)` (accumulator) + `inputs` (`LoadInput(1+)`), an optional
/// [`NeighbourStage`] (e.g. RoPE), an optional scatter [`IndexMap`], and an
/// optional [`PairedStore`] secondary write.
///
/// Parameterized by `B`: `StoreSlot<BufferRef>` lives on [`Dispatch`], while
/// `StoreSlot<()>` is the canonical pipeline key (no separate mirror struct).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(bound(serialize = "B: Serialize", deserialize = "B: Deserialize<'de>"))]
pub struct StoreSlot<B = BufferRef> {
    pub dag: PointwiseDAG,
    pub inputs: Vec<SlotInput<B>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neighbour: Option<NeighbourStage<B>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scatter: Option<IndexMap<B>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired: Option<PairedStore>,
}

impl<B> StoreSlot<B> {
    /// Canonical pipeline key with buffer handles stripped and maps normalized.
    pub fn key(&self) -> StoreSlot<()> {
        StoreSlot {
            dag: self.dag.clone(),
            inputs: self
                .inputs
                .iter()
                .map(|inp| SlotInput {
                    buf: (),
                    map: inp.map.canonical_key(),
                })
                .collect(),
            neighbour: self.neighbour.as_ref().map(NeighbourStage::key),
            scatter: self.scatter.as_ref().map(IndexMap::canonical_key),
            paired: self.paired.clone(),
        }
    }

    /// Extra storage buffers bound by this store slot (`inputs`, optional
    /// neighbour position buffer, optional scatter index buffer).
    pub fn storage_buffer_count(&self) -> usize {
        self.inputs.len()
            + usize::from(
                self.neighbour
                    .as_ref()
                    .is_some_and(NeighbourStage::has_pos_buf),
            )
            + usize::from(
                self.scatter
                    .as_ref()
                    .is_some_and(|s| s.indirect_buf().is_some()),
            )
    }

    /// True when `dag` is the bare identity `LoadInput(0)` with no extra inputs.
    pub fn is_identity_dag(&self) -> bool {
        self.inputs.is_empty()
            && self.dag.ops.len() == 1
            && self.dag.ops[0] == Pw::LoadInput(0)
            && self.dag.output == 0
    }

    /// Required tile-local neighbour footprint, if any.
    pub fn neighbour_footprint(&self) -> Option<Footprint> {
        self.neighbour.as_ref().map(NeighbourStage::footprint)
    }
}

impl StoreSlot<BufferRef> {
    /// Optional `u32` position buffer read by `neighbour`.
    pub fn neighbour_pos_buf(&self) -> Option<BufferRef> {
        self.neighbour.as_ref().and_then(NeighbourStage::pos_buf)
    }

    /// Optional `u32` index buffer read by `scatter` (e.g. `CacheWriteRow`).
    pub fn scatter_pos_buf(&self) -> Option<BufferRef> {
        self.scatter
            .as_ref()
            .and_then(|s| s.indirect_buf().copied())
    }
}

impl StoreSlot<()> {
    /// Materialize a placeholder-buffer `StoreSlot<BufferRef>` for codegen.
    pub(crate) fn to_placeholder(&self) -> StoreSlot<BufferRef> {
        StoreSlot {
            dag: self.dag.clone(),
            inputs: self
                .inputs
                .iter()
                .map(|inp| SlotInput {
                    buf: BufferRef(0),
                    map: inp.map.clone(),
                })
                .collect(),
            neighbour: self.neighbour.as_ref().map(|n| n.map_buf(|_| BufferRef(0))),
            scatter: self.scatter.as_ref().map(|s| s.map_buf(|_| BufferRef(0))),
            paired: self.paired.clone(),
        }
    }
}

/// Summary of fusion attachments carried by a dispatch or `Code` key.
///
/// Embedded in each kernel family's `Problem` so `kernels::Family::admits` and
/// `validate_code` evaluate one shared [`SlotCapabilities`] declaration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AttachmentSummary {
    /// Load slot carries any prologue factors, DAG, or gather.
    pub has_load: bool,
    /// Load slot includes a pointwise transform DAG (`dag.is_some()`).
    pub has_load_dag: bool,
    /// Load slot includes an input gather (`IndexMap` / `PairedSlice` / `Embedding`).
    pub has_load_gather: bool,
    /// Load slot is strictly simple multiplicative `PerRow`/`PerKCol` factors.
    pub simple_multiplicative_load: bool,
    /// GEMV folded RmsNorm is attached (`gemv_rmsnorm`).
    pub has_gemv_rmsnorm: bool,
    /// Store slot carries any epilogue DAG, neighbour stage, or scatter.
    pub has_store: bool,
    /// Store slot includes an output scatter [`IndexMap`].
    pub has_store_scatter: bool,
    /// Store slot includes a [`PairedStore`] secondary write.
    pub has_paired_store: bool,
    /// Store slot includes a neighbour-reading stage with this tile footprint.
    pub neighbour_footprint: Option<Footprint>,
}

impl AttachmentSummary {
    /// Summarize attachments from a [`Dispatch`].
    pub fn of(dispatch: &Dispatch) -> Self {
        Self::from_slots(
            dispatch.matmul_prologue.as_ref(),
            dispatch.matmul_epilogue.as_ref(),
            dispatch.gemv_rmsnorm.is_some(),
        )
    }

    /// Summarize attachments from typed load/store slots (either plan or `Code` form).
    pub fn from_slots<B>(
        load: Option<&LoadSlot<B>>,
        store: Option<&StoreSlot<B>>,
        has_gemv_rmsnorm: bool,
    ) -> Self {
        Self {
            has_load: load.is_some(),
            has_load_dag: load.is_some_and(|p| p.dag.is_some()),
            has_load_gather: load.is_some_and(|p| p.gather.is_some()),
            simple_multiplicative_load: load.is_some_and(LoadSlot::is_simple_multiplicative),
            has_gemv_rmsnorm,
            has_store: store.is_some(),
            has_store_scatter: store.is_some_and(|e| e.scatter.is_some()),
            has_paired_store: store.is_some_and(|e| e.paired.is_some()),
            neighbour_footprint: store.and_then(StoreSlot::neighbour_footprint),
        }
    }

    /// Convenience column group width for a neighbour stage (e.g. RoPE `head_dim`).
    pub const fn neighbour_col_group(&self) -> Option<u32> {
        match self.neighbour_footprint {
            Some(fp) => Some(fp.col_group),
            None => None,
        }
    }
}

/// Declared fusion-slot capabilities of a kernel path or implementation.
///
/// Checked in both `kernels::Family::admits` and `validate_code`, turning every
/// unsupported slot or neighbour footprint into an explicit, uniform rejection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotCapabilities {
    pub load_prologue: bool,
    pub load_dag: bool,
    pub load_gather: bool,
    pub load_simple_multiplicative_only: bool,
    pub store_epilogue: bool,
    pub store_scatter: bool,
    pub store_neighbour: bool,
    pub store_paired: bool,
}

impl SlotCapabilities {
    /// Supports no load or store fusion attachments.
    pub const NONE: Self = Self {
        load_prologue: false,
        load_dag: false,
        load_gather: false,
        load_simple_multiplicative_only: false,
        store_epilogue: false,
        store_scatter: false,
        store_neighbour: false,
        store_paired: false,
    };

    /// Supports store epilogues and scatters, but no load prologues, neighbour stages,
    /// or paired writes.
    pub const STORE_ONLY: Self = Self {
        load_prologue: false,
        load_dag: false,
        load_gather: false,
        load_simple_multiplicative_only: false,
        store_epilogue: true,
        store_scatter: true,
        store_neighbour: false,
        store_paired: false,
    };

    /// Supports full load prologues/gathers and store epilogues/scatters/neighbours/paired writes.
    pub const FULL: Self = Self {
        load_prologue: true,
        load_dag: true,
        load_gather: true,
        load_simple_multiplicative_only: false,
        store_epilogue: true,
        store_scatter: true,
        store_neighbour: true,
        store_paired: true,
    };

    /// Check whether `attachments` are admitted by these capabilities and
    /// optional output tile `[tile_rows, tile_cols]`.
    pub const fn check(
        self,
        attachments: &AttachmentSummary,
        tile: Option<[u32; 2]>,
    ) -> Result<(), &'static str> {
        if attachments.has_load {
            if !self.load_prologue {
                return Err("kernel does not support load-slot prologues");
            }
            if attachments.has_load_dag && !self.load_dag {
                return Err("kernel does not support load-slot pointwise DAG prologues");
            }
            if attachments.has_load_gather && !self.load_gather {
                return Err("kernel does not support load-slot input gathers");
            }
            if self.load_simple_multiplicative_only && !attachments.simple_multiplicative_load {
                return Err("kernel only supports simple multiplicative load-slot prologues");
            }
        }
        if attachments.has_store {
            if !self.store_epilogue {
                return Err("kernel does not support store-slot epilogues");
            }
            if attachments.has_store_scatter && !self.store_scatter {
                return Err("kernel does not support store-slot output scatters");
            }
            if attachments.has_paired_store && !self.store_paired {
                return Err("kernel does not support paired store epilogues");
            }
            if let Some(fp) = attachments.neighbour_footprint {
                if !self.store_neighbour {
                    return Err("kernel does not support store-slot neighbour stages");
                }
                if let Some([rows, cols]) = tile
                    && !fp.fits_tile(rows, cols)
                {
                    return Err("store-slot neighbour footprint does not fit output tile");
                }
            }
        }
        Ok(())
    }
}

/// Which fusion slot a pass attaches to on a contraction dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotSite {
    /// Input-side load hook (`load(operand, coords)`).
    Load,
    /// Output-side store hook (`store(coords, value)`).
    Store,
}

/// Shared storage-binding budget check used by load-slot, store-slot, and
/// two-phase norm fusion passes.
pub(crate) fn slot_fits_binding_budget(dispatch: &Dispatch, extra_storage: usize) -> bool {
    dispatch.storage_binding_count() + extra_storage <= super::MAX_STORAGE_BINDINGS
}

/// Attach a prepared two-phase producer's apply-DAG (`LoadSlot`) to every
/// consumer dispatch's load hook, rewiring each consumer's primary input to
/// `raw_input` and propagating provenance.
pub(crate) fn attach_load_slot_to_consumers(
    dispatches: &mut [Dispatch],
    consumers: &[usize],
    raw_input: BufferRef,
    load_slot: &LoadSlot<BufferRef>,
    origin: &[u32],
) {
    for &ci in consumers {
        let d = &mut dispatches[ci];
        d.input_buffers[0] = raw_input;
        d.origin.extend(origin.iter().copied());
        d.matmul_prologue = Some(load_slot.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalize_drops_unit_axes_and_merges_contiguous_runs() {
        // Identity 4D permute collapses to plain Flat.
        let id = IndexMap::<()>::permute(&[2, 3, 4, 5], &[60, 20, 5, 1]);
        assert!(id.is_identity_flat(), "expected identity Flat, got {id:?}");

        // Permute with leading unit axis and contiguous inner pair [1, 2, 3, 4] -> [1, 3*4, 2].
        let p1 = IndexMap::<()>::permute(&[1, 2, 3, 4], &[24, 1, 8, 2]);
        let p2 = IndexMap::<()>::permute(&[1, 2, 12], &[24, 1, 2]);
        assert_eq!(p1.canonical_key(), p2.canonical_key());

        // Outermost batch dimension does not leak into the canonical key.
        let b4 = IndexMap::<()>::permute(&[4, 2, 8], &[16, 1, 2]);
        let b32 = IndexMap::<()>::permute(&[32, 2, 8], &[16, 1, 2]);
        assert_eq!(b4.canonical_key(), b32.canonical_key());

        // Unit broadcast collapses to constant 0.
        let bcast1 = IndexMap::<()>::broadcast(7, 1);
        assert_eq!(bcast1, IndexMap::constant(0));
    }

    #[test]
    fn wgsl_emission_covers_all_affine_and_indirect_modes() {
        let env = CoordEnv {
            batch: "n",
            row: "row",
            col: "col",
            k: "tc",
            flat: "idx",
            scattered_flat: "out_idx",
            batch_row: "batch_row",
            plane_base: "0u",
            in_h: "ih",
            in_w: "iw",
            m: "params.m",
            n: "params.n",
            k_dim: "params.k",
            indirection_buf: "gather_indices",
        };
        assert_eq!(IndexMap::<()>::per_col().emit_wgsl(&env), "col");
        assert_eq!(IndexMap::<()>::per_row().emit_wgsl(&env), "row");
        assert_eq!(IndexMap::<()>::per_element().emit_wgsl(&env), "idx");
        assert_eq!(IndexMap::<()>::per_batch_row().emit_wgsl(&env), "batch_row");
        assert_eq!(
            IndexMap::<()>::broadcast(8, 64).emit_wgsl(&env),
            "((idx / 8u) % 64u)"
        );
        assert_eq!(
            IndexMap::<()>::broadcast_scattered(1, 32).emit_wgsl(&env),
            "(out_idx % 32u)"
        );
        assert_eq!(
            IndexMap::<()>::transpose_2d().emit_wgsl(&env),
            "row + col * params.m"
        );
        assert_eq!(
            IndexMap::<()>::paired_slice(128, 64).emit_wgsl(&env),
            "row * 128u + tc + 64u"
        );
        assert_eq!(
            IndexMap::embedding(BufferRef(7), 1024).emit_wgsl(&env),
            "tc + (min(gather_indices[row], 1023u)) * params.k"
        );
        let cache = IndexMap::cache_write_row(BufferRef(9), 256);
        let cache_env = CoordEnv {
            indirection_buf: "scatter_pos_buf",
            ..env
        };
        assert_eq!(
            cache.emit_wgsl(&cache_env),
            "col + (scatter_pos_buf[0u]) * params.n"
        );
        assert_eq!(
            cache.emit_guard(&cache_env).as_deref(),
            Some("scatter_pos_buf[0u] < 256u")
        );
        let up = IndexMap::<()>::upsample_2x(8, 16);
        assert_eq!(
            up.emit_wgsl(&env),
            "batch_row * 128u + (ih / 2u) * 16u + (iw / 2u)"
        );
    }

    #[test]
    fn footprint_and_capabilities_enforce_tile_and_slot_rules() {
        let rope64 = Footprint {
            row_group: 1,
            col_group: 64,
        };
        assert!(rope64.fits_tile(64, 64));
        assert!(rope64.fits_tile(16, 128));
        assert!(!rope64.fits_tile(32, 32));
        assert!(!rope64.fits_tile(64, 96));

        let with_load = AttachmentSummary {
            has_load: true,
            ..Default::default()
        };
        assert!(
            SlotCapabilities::STORE_ONLY
                .check(&with_load, None)
                .is_err()
        );
        assert!(SlotCapabilities::FULL.check(&with_load, None).is_ok());

        let with_rope64 = AttachmentSummary {
            has_store: true,
            neighbour_footprint: Some(rope64),
            ..Default::default()
        };
        assert!(
            SlotCapabilities::STORE_ONLY
                .check(&with_rope64, Some([64, 64]))
                .is_err()
        );
        assert!(
            SlotCapabilities::FULL
                .check(&with_rope64, Some([32, 32]))
                .is_err()
        );
        assert!(
            SlotCapabilities::FULL
                .check(&with_rope64, Some([64, 64]))
                .is_ok()
        );

        // Paired store capability and row_strided_col WGSL emission.
        let with_paired = AttachmentSummary {
            has_store: true,
            has_store_scatter: true,
            has_paired_store: true,
            ..Default::default()
        };
        assert!(
            SlotCapabilities::STORE_ONLY
                .check(&with_paired, None)
                .is_err()
        );
        assert!(SlotCapabilities::FULL.check(&with_paired, None).is_ok());

        let left = IndexMap::<()>::row_strided_col(128, 0);
        let right = IndexMap::<()>::row_strided_col(128, 64);
        assert_eq!(left.emit_wgsl(&CoordEnv::STORE_DEFAULT), "row * 128u + col");
        assert_eq!(
            right.emit_wgsl(&CoordEnv::STORE_DEFAULT),
            "row * 128u + col + 64u"
        );

        // Strict cache_write_rows rejects non-zero base or extra terms.
        let canonical_cache = IndexMap::cache_write_row(BufferRef(1), 64);
        assert_eq!(canonical_cache.cache_write_rows(), Some(64));
        let mut shifted_cache = canonical_cache.clone();
        shifted_cache.base = 4;
        assert_eq!(shifted_cache.cache_write_rows(), None);

        // Raw vs canonicalized IndexMap evaluation agrees at every element.
        fn eval_raw(map: &IndexMap<()>, flat: u32) -> u32 {
            let mut sum = map.base;
            for t in &map.terms {
                assert_eq!(t.coord, Coord::Flat);
                let mut v = flat / t.div.max(1);
                if t.modulus > 0 {
                    v %= t.modulus;
                }
                let Stride::Const(s) = t.stride else {
                    panic!("expected constant stride");
                };
                sum += v * s;
            }
            sum
        }
        let raw_cases = [
            // Contiguous inner+middle run on a 3D permute with a unit axis:
            IndexMap::<()>::from_raw_for_test(
                vec![
                    AffineTerm {
                        coord: Coord::Flat,
                        div: 24,
                        modulus: 2,
                        stride: Stride::Const(1),
                    },
                    AffineTerm {
                        coord: Coord::Flat,
                        div: 24,
                        modulus: 1,
                        stride: Stride::Const(99),
                    },
                    AffineTerm {
                        coord: Coord::Flat,
                        div: 6,
                        modulus: 4,
                        stride: Stride::Const(12),
                    },
                    AffineTerm {
                        coord: Coord::Flat,
                        div: 1,
                        modulus: 6,
                        stride: Stride::Const(2),
                    },
                ],
                3,
            ),
            // Identity decomposition of 3x4x5 into flat:
            IndexMap::<()>::from_raw_for_test(
                vec![
                    AffineTerm {
                        coord: Coord::Flat,
                        div: 20,
                        modulus: 3,
                        stride: Stride::Const(20),
                    },
                    AffineTerm {
                        coord: Coord::Flat,
                        div: 5,
                        modulus: 4,
                        stride: Stride::Const(5),
                    },
                    AffineTerm {
                        coord: Coord::Flat,
                        div: 1,
                        modulus: 5,
                        stride: Stride::Const(1),
                    },
                ],
                0,
            ),
        ];
        for raw in raw_cases {
            let mut canon = raw.clone();
            canon.canonicalize();
            for flat in 0..60u32 {
                assert_eq!(
                    eval_raw(&raw, flat),
                    eval_raw(&canon, flat),
                    "canonicalization diverged at flat={flat}: raw={raw:?} canon={canon:?}"
                );
            }
        }
    }

    impl IndexMap<()> {
        fn from_raw_for_test(terms: Vec<AffineTerm>, base: u32) -> Self {
            Self {
                terms,
                base,
                indirection: None,
            }
        }
    }
}
