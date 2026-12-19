//! Zero-overhead cold-wire pass hook registry (Section 4.5).
//!
//! When no hooks are registered (default at startup), [`has_hooks`] performs a
//! single `Relaxed` atomic load returning `false` so hot recording paths skip
//! hook dispatch at zero cost.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::scene::FgSceneHandles;
use crate::tags::FgPassTag;

/// Opaque custom compute/graphics dispatch specification returned by a hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FgCustomDispatch {
    /// Human-readable diagnostic label for PIX/F10 pass tracing.
    pub label: &'static str,
    /// Optional shader or pipeline key understood by the host executor.
    pub pipeline_key: u64,
    /// Threadgroup grid `[x, y, z]`.
    pub groups: [u32; 3],
    /// Inline root constants forwarded to the custom dispatch.
    pub root_constants: Vec<u32>,
}

/// Decision returned by an [`FgPassHook`] when intercepting a tagged pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookAction {
    /// Execute the original title pass unmodified.
    Keep,
    /// Skip executing the original title pass.
    Suppress,
    /// Execute the original title pass, then run the custom dispatch immediately after.
    InjectAfter(FgCustomDispatch),
    /// Replace the original title pass with the custom dispatch.
    ReplaceWith(FgCustomDispatch),
    /// Swap the bound host pipeline for a plug-in-selected variant ID before binding/dispatching.
    SwapPipelineVariant(u32),
}

/// Trait implemented by future frame-graph extensions to inspect, suppress,
/// augment, or replace semantically tagged GPU passes.
pub trait FgPassHook: Send + Sync + 'static {
    /// Short identifier for logging and diagnostics.
    fn name(&self) -> &'static str;

    /// Called when a pass tagged `tag` is about to be recorded with current
    /// `scene` handles and optional primary `shader_hash`.
    fn on_pass(
        &self,
        tag: FgPassTag,
        shader_hash: Option<&str>,
        scene: &FgSceneHandles,
    ) -> HookAction;
}

/// Handle identifying a registered hook for later removal via [`unregister_hook`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HookId(u64);

struct HookEntry {
    id: HookId,
    hook: Arc<dyn FgPassHook>,
}

struct HookRegistry {
    count: AtomicUsize,
    next_id: AtomicU64,
    entries: RwLock<Vec<HookEntry>>,
}

impl HookRegistry {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            next_id: AtomicU64::new(1),
            entries: RwLock::new(Vec::new()),
        }
    }

    #[inline(always)]
    fn has_hooks(&self) -> bool {
        self.count.load(Ordering::Relaxed) != 0
    }

    #[inline]
    fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    fn register(&self, hook: Arc<dyn FgPassHook>) -> HookId {
        let id = HookId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
        guard.push(HookEntry { id, hook });
        self.count.store(guard.len(), Ordering::Release);
        id
    }

    fn unregister(&self, id: HookId) -> bool {
        let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
        let before = guard.len();
        guard.retain(|e| e.id != id);
        let removed = guard.len() != before;
        if removed {
            self.count.store(guard.len(), Ordering::Release);
        }
        removed
    }

    fn clear(&self) {
        let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
        guard.clear();
        self.count.store(0, Ordering::Release);
    }

    /// Evaluates registered hooks in registration order; returns the first
    /// non-`Keep` action, or [`HookAction::Keep`] if all hooks keep the pass.
    fn evaluate(
        &self,
        tag: FgPassTag,
        shader_hash: Option<&str>,
        scene: &FgSceneHandles,
    ) -> HookAction {
        if !self.has_hooks() {
            return HookAction::Keep;
        }
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        for entry in guard.iter() {
            let action = entry.hook.on_pass(tag, shader_hash, scene);
            if !matches!(action, HookAction::Keep) {
                return action;
            }
        }
        HookAction::Keep
    }
}

static GLOBAL_HOOKS: HookRegistry = HookRegistry::new();

/// Fast-path check (`AtomicUsize` load) returning `false` at zero overhead when
/// no pass hooks are installed.
#[inline(always)]
pub fn has_hooks() -> bool {
    GLOBAL_HOOKS.has_hooks()
}

/// Returns the number of currently registered pass hooks.
#[inline]
pub fn hook_count() -> usize {
    GLOBAL_HOOKS.len()
}

/// Registers a pass hook and returns its removal [`HookId`].
pub fn register_hook(hook: Arc<dyn FgPassHook>) -> HookId {
    GLOBAL_HOOKS.register(hook)
}

/// Unregisters a previously registered pass hook. Returns `true` if found.
pub fn unregister_hook(id: HookId) -> bool {
    GLOBAL_HOOKS.unregister(id)
}

/// Removes every registered pass hook.
pub fn clear_hooks() {
    GLOBAL_HOOKS.clear();
}

/// Evaluates registered hooks for `(tag, shader_hash, scene)`.
#[inline]
pub fn evaluate_hooks(
    tag: FgPassTag,
    shader_hash: Option<&str>,
    scene: &FgSceneHandles,
) -> HookAction {
    GLOBAL_HOOKS.evaluate(tag, shader_hash, scene)
}

#[cfg(test)]
pub(crate) static TEST_GLOBAL_HOOK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    struct SuppressTag(FgPassTag);

    impl FgPassHook for SuppressTag {
        fn name(&self) -> &'static str {
            "suppress_tag"
        }

        fn on_pass(
            &self,
            tag: FgPassTag,
            _shader_hash: Option<&str>,
            _scene: &FgSceneHandles,
        ) -> HookAction {
            if tag == self.0 {
                HookAction::Suppress
            } else {
                HookAction::Keep
            }
        }
    }

    struct InjectAfterPost;

    impl FgPassHook for InjectAfterPost {
        fn name(&self) -> &'static str {
            "inject_after_post"
        }

        fn on_pass(
            &self,
            tag: FgPassTag,
            _shader_hash: Option<&str>,
            _scene: &FgSceneHandles,
        ) -> HookAction {
            if tag == FgPassTag::PostTonemap {
                HookAction::InjectAfter(FgCustomDispatch {
                    label: "custom_post",
                    pipeline_key: 42,
                    groups: [16, 9, 1],
                    root_constants: vec![1, 2, 3],
                })
            } else {
                HookAction::Keep
            }
        }
    }

    #[test]
    fn isolated_registry_handles_lifecycle_and_precedence() {
        let reg = HookRegistry::new();
        let scene = FgSceneHandles::default();
        assert!(!reg.has_hooks());
        assert_eq!(reg.len(), 0);
        assert_eq!(
            reg.evaluate(FgPassTag::ShadowCsm, None, &scene),
            HookAction::Keep
        );

        let id1 = reg.register(Arc::new(SuppressTag(FgPassTag::ShadowCsm)));
        let id2 = reg.register(Arc::new(InjectAfterPost));
        assert!(reg.has_hooks());
        assert_eq!(reg.len(), 2);

        assert_eq!(
            reg.evaluate(FgPassTag::ShadowCsm, None, &scene),
            HookAction::Suppress
        );
        assert!(matches!(
            reg.evaluate(FgPassTag::PostTonemap, Some("7c649c422f6208e4"), &scene),
            HookAction::InjectAfter(d) if d.pipeline_key == 42 && d.groups == [16, 9, 1]
        ));
        assert_eq!(
            reg.evaluate(FgPassTag::GBufferOpaque, None, &scene),
            HookAction::Keep
        );

        assert!(reg.unregister(id1));
        assert!(!reg.unregister(id1));
        assert_eq!(reg.len(), 1);
        assert_eq!(
            reg.evaluate(FgPassTag::ShadowCsm, None, &scene),
            HookAction::Keep
        );

        assert!(reg.unregister(id2));
        assert!(!reg.has_hooks());
    }

    #[test]
    fn global_registry_starts_empty_and_cleans_up() {
        let _guard = TEST_GLOBAL_HOOK_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        struct Cleanup;
        impl Drop for Cleanup {
            fn drop(&mut self) {
                clear_hooks();
            }
        }
        let _cleanup = Cleanup;
        clear_hooks();
        assert!(!has_hooks());
        assert_eq!(hook_count(), 0);

        let id = register_hook(Arc::new(SuppressTag(FgPassTag::Upscale)));
        assert!(has_hooks());
        assert_eq!(hook_count(), 1);
        assert_eq!(
            evaluate_hooks(FgPassTag::Upscale, None, &FgSceneHandles::default()),
            HookAction::Suppress
        );
        assert!(unregister_hook(id));
        assert!(!has_hooks());
    }

    #[test]
    fn swap_pipeline_variant_action_dispatches_and_filters_by_reflection_kind() {
        struct WaterBudgetSwap;
        impl FgPassHook for WaterBudgetSwap {
            fn name(&self) -> &'static str {
                "water_budget_swap"
            }

            fn on_pass(
                &self,
                tag: FgPassTag,
                shader_hash: Option<&str>,
                scene: &FgSceneHandles,
            ) -> HookAction {
                if tag == FgPassTag::WaterReflections
                    && shader_hash == Some("03e3e26783a5799b")
                    && scene.reflection_kind == Some(2)
                {
                    HookAction::SwapPipelineVariant(2)
                } else {
                    HookAction::Keep
                }
            }
        }

        let reg = HookRegistry::new();
        let id = reg.register(Arc::new(WaterBudgetSwap));

        // Opaque (0), Alpha (1), and unset (None) stay Keep.
        for kind in [None, Some(0), Some(1)] {
            let scene = FgSceneHandles {
                reflection_kind: kind,
                ..Default::default()
            };
            assert_eq!(
                reg.evaluate(
                    FgPassTag::WaterReflections,
                    Some("03e3e26783a5799b"),
                    &scene
                ),
                HookAction::Keep
            );
        }
        // Water (2) selects SwapPipelineVariant(2).
        let water_scene = FgSceneHandles {
            reflection_kind: Some(2),
            ..Default::default()
        };
        assert_eq!(
            reg.evaluate(
                FgPassTag::WaterReflections,
                Some("03e3e26783a5799b"),
                &water_scene
            ),
            HookAction::SwapPipelineVariant(2)
        );
        assert!(reg.unregister(id));
        assert!(!reg.has_hooks());
    }
}
