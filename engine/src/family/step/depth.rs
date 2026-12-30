//! The depth-attention residual site ([`Site::DepthAttention`](super::recipe::Site)): attention
//! residuals over depth, kept on the device.
//!
//! Each of the chunk's `n` rows owns one state of `1 + capacity` rows of `width` floats. Each state
//! holds its current row and then its sealed rows, each stored RMS-normed. Every row of a chunk
//! crosses the same visits, so all states hold the same number of sealed rows. That count at each
//! visit is a fact of the layer list ([`blocks`]). The launches take that count as an argument
//! and keep no count of their own. Thus a recorded step replays them as recorded.
//!
//! A read mixes the sealed rows and the normed current row of every state under a learned query
//! ([`Depth::mix`]). The mixer half's branch adds onto the current row. At a sealing visit, it
//! instead seals the old current row and becomes the new current row ([`Depth::apply`]). The
//! forward half's branch adds. A range of layers visited more than once marks the states at its
//! first visit. It rewinds those states at each later pass's first visit ([`Depth::mark`],
//! [`Depth::rewind`]). A model whose later passes read the pass before (its bank) gives a second
//! plane of states. A rewind writes the mark into the other plane, and the walk continues there.
//! Thus the plane it leaves still holds the last pass ([`planes`], [`Depth::bank`]). Each
//! state's launches are a block per state, so a chunk row has the bits of a one-row step of the
//! same inputs.

use super::recipe::{Layer, Repeat, Site};
use super::rows::{DefaultDevice, Device};
use super::walk::Half;
use crate::EngError;

const F32: usize = size_of::<f32>();
const MAX_MIX_JOBS: usize = 8;

/// `rows` stream states, each placed `stride` rows of the width after the previous one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DepthStates {
    pub(crate) rows: usize,
    pub(crate) stride: usize,
}

/// The shape of a multi-state depth-attention mix launch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DepthMixShape {
    pub(crate) first_block: usize,
    pub(crate) blocks: usize,
    pub(crate) width: usize,
    pub(crate) out_stride: usize,
    pub(crate) mix_eps: f32,
    pub(crate) norm_eps: f32,
}

/// The shape of a depth-attention seal launch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DepthStreamShape {
    pub(crate) blocks: usize,
    pub(crate) width: usize,
    pub(crate) eps: f32,
}

/// One independent mix job of a batched bank/role read.
pub(crate) struct DepthMixJob<'s, 'r, D: Device = DefaultDevice> {
    pub(crate) state: D::Range<'s>,
    pub(crate) query: D::Range<'r>,
    pub(crate) out: D::Range<'r>,
    pub(crate) first_block: usize,
    pub(crate) blocks: usize,
}

/// The sealed rows every state holds at entry to each visit of `layers`, from no sealed rows. A
/// seal adds one after the visit's mixer half. A mark keeps the count, and a rewind returns to it.
/// A layer of another site keeps the count.
pub(crate) fn blocks(layers: &[Layer]) -> Vec<usize> {
    let (mut now, mut marked) = (0, 0);
    layers
        .iter()
        .map(|layer| {
            let Site::DepthAttention { seal, repeat, .. } = layer.site else {
                return now;
            };
            match repeat {
                Repeat::Mark => marked = now,
                Repeat::Rewind => now = marked,
                Repeat::Step | Repeat::Leave => {}
            }
            let at = now;
            now += usize::from(seal);
            at
        })
        .collect()
}

/// The plane of states each visit of `layers` reads and writes, for a site with `count` planes (1
/// or 2). With two planes, every rewind moves to the other plane. Thus the plane it leaves keeps
/// the pass before. A layer of another site keeps the plane.
pub(crate) fn planes(layers: &[Layer], count: usize) -> Vec<usize> {
    let mut plane = 0;
    layers
        .iter()
        .map(|layer| {
            if count == 2
                && let Site::DepthAttention {
                    repeat: Repeat::Rewind,
                    ..
                } = layer.site
            {
                plane ^= 1;
            }
            plane
        })
        .collect()
}

/// The depth site of a model: its states and the rows a read writes.
pub(crate) struct Depth<'a, D: Device = DefaultDevice> {
    pub(crate) width: usize,
    /// Sealed rows each state has room for.
    pub(crate) capacity: usize,
    /// The eps of the mix's current-row norm and of a seal's norm.
    pub(crate) eps: f32,
    /// Every row's state, `1 + capacity` rows apart: plane 0.
    pub(crate) states: &'a D::Buffer,
    /// Plane 1, the same shape, for a model that reads the pass before. It is `None` for one plane.
    pub(crate) bank: Option<&'a D::Buffer>,
    /// A copy of the states, as the mark left them. It is `None` for a model with no
    /// repeated range.
    pub(crate) mark: Option<&'a D::Buffer>,
    /// One float: left alone, or quiet NaN after a launch saw a value that was not finite.
    pub(crate) health: &'a D::Buffer,
}

/// The depth site a model gives the walk holds the site and the sealed rows at each visit
/// ([`blocks`] of its layers). It also holds the plane of each visit ([`planes`] for the site's
/// plane count). Finally, it holds the rows a read writes, `width` floats per chunk row.
pub(crate) struct DepthSite<'a, D: Device = DefaultDevice> {
    pub(crate) depth: Depth<'a, D>,
    pub(crate) blocks: &'a [usize],
    pub(crate) planes: &'a [usize],
    pub(crate) input: &'a D::Buffer,
}

/// What one mix reads besides the states, and where it writes.
pub(crate) struct Mix<'a, D: Device = DefaultDevice> {
    /// The depth query, `width` floats. Without a query, the output is the raw current row.
    pub(crate) query: Option<D::Range<'a>>,
    /// A norm weight and eps applied to the mix, fused into the same launch.
    pub(crate) norm: Option<(D::Range<'a>, f32)>,
    /// The first sealed row the mix reads.
    pub(crate) first_block: usize,
    /// Row `r` of the output is at offset `r * stride` floats into `out`.
    pub(crate) out: D::Range<'a>,
    pub(crate) stride: usize,
}

/// Bank-plane mixes a visit reads from the previous pass (`first_block..blocks` of the other
/// plane), each as `(query, out)`.
pub(crate) struct BankMix<'a, D: Device = DefaultDevice> {
    pub(crate) first_block: usize,
    pub(crate) blocks: usize,
    pub(crate) roles: Vec<(D::Range<'a>, D::Range<'a>)>,
}

/// Extra mixes batched with a depth-attention half's read on one token: previous-pass bank
/// controller messages and any additional role queries against the active depth plane.
pub(crate) struct BankRead<'a, D: Device = DefaultDevice> {
    pub(crate) bank: Option<BankMix<'a, D>>,
    pub(crate) extra_roles: Vec<(D::Range<'a>, D::Range<'a>)>,
}

/// Launches a batched depth-attention mix over `extra` (optional bank-plane roles + extra
/// current-plane roles) and an optional primary `(query, out)` on the active plane on
/// [`DefaultDevice`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_bank_jobs<'s, 'r>(
    ctx: &<DefaultDevice as Device>::Context,
    stream: &<DefaultDevice as Device>::Stream,
    depth_state: <DefaultDevice as Device>::Range<'s>,
    bank_state: Option<<DefaultDevice as Device>::Range<'s>>,
    primary: Option<(
        <DefaultDevice as Device>::Range<'r>,
        <DefaultDevice as Device>::Range<'r>,
    )>,
    extra: Option<BankRead<'r, DefaultDevice>>,
    shape: (usize, usize, f32),
    health: <DefaultDevice as Device>::Range<'_>,
) -> Result<(), EngError> {
    mix_bank_jobs_on::<DefaultDevice>(
        ctx,
        stream,
        depth_state,
        bank_state,
        primary,
        extra,
        shape,
        health,
    )
}

/// Launches a batched depth-attention mix over `extra` and an optional primary `(query, out)` on
/// device `D`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_bank_jobs_on<'s, 'r, D: Device>(
    ctx: &D::Context,
    stream: &D::Stream,
    depth_state: D::Range<'s>,
    bank_state: Option<D::Range<'s>>,
    primary: Option<(D::Range<'r>, D::Range<'r>)>,
    extra: Option<BankRead<'r, D>>,
    (blocks, width, eps): (usize, usize, f32),
    health: D::Range<'_>,
) -> Result<(), EngError> {
    let mut jobs = Vec::with_capacity(MAX_MIX_JOBS);
    if let Some(extra) = extra {
        if let Some(bm) = extra.bank.filter(|bm| !bm.roles.is_empty()) {
            let state = bank_state
                .ok_or_else(|| EngError::BadRequest("the depth site has no bank plane".into()))?;
            for (query, out) in bm.roles {
                jobs.push(DepthMixJob {
                    state,
                    query,
                    out,
                    first_block: bm.first_block,
                    blocks: bm.blocks,
                });
            }
        }
        for (query, out) in extra.extra_roles {
            jobs.push(DepthMixJob {
                state: depth_state,
                query,
                out,
                first_block: 0,
                blocks,
            });
        }
    }
    if let Some((query, out)) = primary {
        jobs.push(DepthMixJob {
            state: depth_state,
            query,
            out,
            first_block: 0,
            blocks,
        });
    }
    if !jobs.is_empty() {
        D::depth_mix_jobs(ctx, stream, &jobs, health, width, eps)?;
    }
    Ok(())
}

impl<'a, D: Device> Depth<'a, D> {
    fn states_of(&self, n: usize) -> DepthStates {
        DepthStates {
            rows: n,
            stride: 1 + self.capacity,
        }
    }

    /// The planes of states this site has: 1, or 2 with a bank.
    pub(crate) fn plane_count(&self) -> usize {
        1 + usize::from(self.bank.is_some())
    }

    /// Plane `plane` of the states.
    pub(crate) fn plane(&self, plane: usize) -> Result<&'a D::Buffer, EngError> {
        match (plane, self.bank) {
            (0, _) => Ok(self.states),
            (1, Some(bank)) => Ok(bank),
            _ => Err(EngError::BadRequest(format!(
                "the depth site has {} planes of states and a visit reads plane {plane}",
                self.plane_count()
            ))),
        }
    }

    /// The plane a visit on `plane` does not write: after a rewind, the pass before.
    pub(crate) fn bank(&self, plane: usize) -> Result<&'a D::Buffer, EngError> {
        self.bank
            .ok_or_else(|| EngError::BadRequest("the depth site has no bank plane".into()))?;
        self.plane(plane ^ 1)
    }

    /// The states of `n` rows of `plane` through `used` rows of the last one: the exact range a
    /// launch takes.
    fn used(&self, plane: usize, n: usize, used: usize) -> Result<D::Range<'a>, EngError> {
        let rows = (n - 1) * (1 + self.capacity) + used;
        D::buffer_range(self.plane(plane)?, 0, rows * self.width * F32)
    }

    /// The whole states of `n` rows.
    fn whole<'b>(&self, buffer: &'b D::Buffer, n: usize) -> Result<D::Range<'b>, EngError> {
        D::buffer_range(buffer, 0, n * (1 + self.capacity) * self.width * F32)
    }

    fn health(&self) -> Result<D::Range<'a>, EngError> {
        D::buffer_range(self.health, 0, F32)
    }

    /// The mix of every one of `n` states of `plane` holding `blocks` sealed rows. For `n == 1`,
    /// this method batches any previous-pass bank mixes and extra role queries.
    pub(crate) fn mix_read<'r>(
        &self,
        ctx: &D::Context,
        stream: &D::Stream,
        (query, out): (Option<D::Range<'r>>, D::Range<'r>),
        extra: Option<BankRead<'r, D>>,
        (plane, blocks): (usize, usize),
        n: usize,
    ) -> Result<(), EngError> {
        if let Some(extra) = extra {
            let has_bank = extra.bank.as_ref().is_some_and(|b| !b.roles.is_empty());
            if has_bank || !extra.extra_roles.is_empty() {
                if n != 1 {
                    return Err(EngError::BadRequest(
                        "batched depth-bank reads serve one row at a time".into(),
                    ));
                }
                let bank_state = extra
                    .bank
                    .as_ref()
                    .filter(|bm| !bm.roles.is_empty())
                    .map(|bm| {
                        D::buffer_range(self.bank(plane)?, 0, (bm.blocks + 1) * self.width * F32)
                    })
                    .transpose()?;
                mix_bank_jobs_on::<D>(
                    ctx,
                    stream,
                    self.used(plane, 1, blocks + 1)?,
                    bank_state,
                    query.map(|q| (q, out)),
                    Some(extra),
                    (blocks, self.width, self.eps),
                    self.health()?,
                )?;
                if query.is_none() {
                    return self.mix(
                        ctx,
                        stream,
                        Mix {
                            query: None,
                            norm: None,
                            first_block: 0,
                            out,
                            stride: self.width,
                        },
                        (plane, blocks),
                        1,
                    );
                }
                return Ok(());
            }
        }
        self.mix(
            ctx,
            stream,
            Mix {
                query,
                norm: None,
                first_block: 0,
                out,
                stride: self.width,
            },
            (plane, blocks),
            n,
        )
    }

    /// Seeds row 0 of `n` empty states (`blocks == 0`) on `plane` from `n` packed raw rows
    /// (`[n][width]`). It optionally fuses RMS norm `(gamma, norm_eps)` into the same launch.
    /// Before reusing states, callers must zero the sealed-row capacity and `health`.
    pub(crate) fn seed_rows<'r>(
        &self,
        ctx: &D::Context,
        stream: &D::Stream,
        raw_rows: D::Range<'r>,
        norm: Option<(D::Range<'r>, f32)>,
        plane: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let (gamma, norm_eps) = norm.unzip();
        D::depth_mix_states(
            ctx,
            stream,
            raw_rows,
            None,
            gamma,
            self.used(plane, n, 1)?,
            self.health()?,
            DepthMixShape {
                first_block: 0,
                blocks: 0,
                width: self.width,
                out_stride: (1 + self.capacity) * self.width,
                mix_eps: self.eps,
                norm_eps: norm_eps.unwrap_or(1.0),
            },
            DepthStates { rows: n, stride: 1 },
        )
    }

    /// The mix of every one of `n` states of `plane` holding `blocks` sealed rows.
    pub(crate) fn mix(
        &self,
        ctx: &D::Context,
        stream: &D::Stream,
        mix: Mix<'_, D>,
        (plane, blocks): (usize, usize),
        n: usize,
    ) -> Result<(), EngError> {
        let (gamma, norm_eps) = mix.norm.unzip();
        D::depth_mix_states(
            ctx,
            stream,
            self.used(plane, n, blocks + 1)?,
            mix.query,
            gamma,
            mix.out,
            self.health()?,
            DepthMixShape {
                first_block: mix.first_block,
                blocks,
                width: self.width,
                out_stride: mix.stride,
                mix_eps: self.eps,
                norm_eps: norm_eps.unwrap_or(1.0),
            },
            self.states_of(n),
        )
    }

    /// The branch rows `branch` (one row per state, packed) of `half` return to `n` states of
    /// `plane` holding `blocks` sealed rows. They add onto the current rows.
    /// At a sealing mixer half, the operation instead seals the current rows,
    /// and the branch rows become the current rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        &self,
        ctx: &D::Context,
        stream: &D::Stream,
        half: Half,
        seal: bool,
        branch: D::Range<'_>,
        (plane, blocks): (usize, usize),
        n: usize,
    ) -> Result<(), EngError> {
        if !(seal && half == Half::Mixer) {
            return D::depth_add_states(
                ctx,
                stream,
                self.used(plane, n, 1)?,
                branch,
                self.health()?,
                self.width,
                self.states_of(n),
            );
        }
        if blocks >= self.capacity {
            return Err(EngError::BadRequest(format!(
                "the depth site has room for {} sealed rows and a visit seals row {blocks}",
                self.capacity
            )));
        }
        D::depth_seal_states(
            ctx,
            stream,
            self.used(plane, n, blocks + 2)?,
            branch,
            self.health()?,
            DepthStreamShape {
                blocks,
                width: self.width,
                eps: self.eps,
            },
            self.states_of(n),
        )
    }

    fn marked(&self) -> Result<&'a D::Buffer, EngError> {
        self.mark.ok_or_else(|| {
            EngError::BadRequest("a depth site with no mark buffer meets a repeat".into())
        })
    }

    /// The states of `n` rows of `plane` are copied to the mark.
    pub(crate) fn mark(
        &self,
        ctx: &D::Context,
        stream: &D::Stream,
        plane: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let mark = self.marked()?;
        let states = self.plane(plane)?;
        D::copy_device(ctx, stream, self.whole(states, n)?, self.whole(mark, n)?)
    }

    /// The mark of `n` rows is written into `plane`: the states again, or with a bank the
    /// plane the next pass runs on.
    pub(crate) fn rewind(
        &self,
        ctx: &D::Context,
        stream: &D::Stream,
        plane: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let mark = self.marked()?;
        let states = self.plane(plane)?;
        D::copy_device(ctx, stream, self.whole(mark, n)?, self.whole(states, n)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::step::recipe::{Forward, Mixer};

    fn layer(seal: bool, repeat: Repeat) -> Layer {
        Layer {
            norms: [None, None],
            site: Site::DepthAttention {
                queries: [None, Some("q".into())],
                seal,
                repeat,
            },
            mixer: Mixer::relative(0),
            forward: Forward::StackedRouted,
        }
    }

    #[test]
    fn blocks_count_seals_and_return_to_the_mark() {
        use Repeat::{Leave, Mark, Rewind, Step};
        // A sealing prelude visit, two passes of a sealing and a plain visit, a sealing coda.
        let layers = [
            layer(true, Step),
            layer(true, Mark),
            layer(false, Step),
            layer(true, Rewind),
            layer(false, Step),
            layer(true, Leave),
        ];
        assert_eq!(blocks(&layers), [0, 1, 2, 1, 2, 2]);
        let plain = Layer {
            site: Site::Plain,
            ..layer(false, Step)
        };
        assert_eq!(
            blocks(&[layer(true, Step), plain, layer(false, Step)]),
            [0, 1, 1]
        );
    }

    #[test]
    fn planes_alternate_at_each_rewind_only_with_a_bank() {
        use Repeat::{Leave, Mark, Rewind, Step};
        let layers = [
            layer(true, Mark),
            layer(false, Step),
            layer(true, Rewind),
            layer(false, Step),
            layer(true, Rewind),
            layer(true, Leave),
        ];
        assert_eq!(planes(&layers, 2), [0, 0, 1, 1, 0, 0]);
        assert_eq!(planes(&layers, 1), [0; 6]);
    }
}
