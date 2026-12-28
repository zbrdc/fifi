//! Re-export of the shared in-graph section-timing algebra in [`crate::family::step::section_timing`].
//!
//! Qwen3.6 reuses the engine-wide `MarkedGroup`, `FineSplit`, `SectionPlan`, `SectionTimes`, and
//! `section_plan` definitions so host planning and validation live in one authoritative module.

pub(super) use crate::family::step::section_timing::{
    FineSplit, MarkedGroup, SectionPlan, SectionTimes, section_plan,
};
