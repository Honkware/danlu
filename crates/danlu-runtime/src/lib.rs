pub mod arena;
pub mod backend;
pub mod cluster;
pub mod decode_driver;
pub mod disk_checkpoint;
pub mod engine;
pub mod hybrid_state;
pub mod loop_guard;
pub mod metal;
pub mod moe_residency;
pub mod overlap;
pub mod placement;
pub mod prefix_cache;
pub mod qwen4;
pub mod sampling;
pub mod speculative;
pub mod suffix_spec;
pub mod trace;
pub mod unified;
pub mod vision;

pub use backend::BackendPreference;
pub use decode_driver::{
    DecodeDriverBackend, DecodeDriverConfig, GuardedStreamOutcome, run_guarded_stream,
};
pub use disk_checkpoint::{
    CheckpointMeta, CheckpointSalt, DiskCheckpointStore, DiskCheckpointSummary,
    SlotCheckpointPayload,
};
pub use engine::{LoadedModel, RuntimeError, StepResult, StepTimingsNs, StreamGuardReport};
pub use loop_guard::{
    GuardAction, LoopEvent, LoopGuard, LoopGuardConfig, ThinkingTags, detect_thinking_tags,
    prompt_opens_thinking,
};
pub use metal::UnifiedMetalEngine;
pub use prefix_cache::{PrefixMatch, PrefixSnapshotStore};
pub use qwen4::{
    DenseQuantMode, GdnStateMode, KvCacheMode, LmHeadMode, Qwen4Engine, Qwen4Options, Qwen4Profile,
    Qwen4RunStats, SpecMode,
};
pub use sampling::SamplingParams;
pub use danlu_sched::spec::DraftPolicyKind;
pub use speculative::{
    SpeculativeRunStats, generate_speculative_stream, generate_speculative_stream_deferred,
    generate_speculative_stream_deferred_with_policy, generate_speculative_stream_with_policy,
};
pub use trace::TraceRecorder;
pub use unified::{UnifiedEngine, UnifiedKvCacheMode, UnifiedOptions, UnifiedQuantPref};
pub use vision::{VisionGridConfig, VisionProjectorKind};
