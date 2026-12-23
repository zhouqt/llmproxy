//! In-memory cooldown cache for providers.
//!
//! Reference: litellm/router_utils/cooldown_cache.py

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::RwLock;

use crate::cooldown_hints::RecoveryHint;

#[derive(Debug, Clone)]
struct CooldownEntry {
    until: Instant,
    status: u16,
    /// Consecutive cooldownable failures since the last success. Kept even
    /// after `until` passes so the next failure continues the backoff
    /// sequence instead of restarting at the baseline TTL.
    consecutive_failures: u32,
}

/// Tracks per-provider cooldown windows.
#[derive(Clone)]
pub struct CooldownCache {
    inner: Arc<RwLock<HashMap<String, CooldownEntry>>>,
}

/// What kind of bench a failure writes into the cache.
enum CooldownWrite {
    /// Exponential backoff from the consecutive-failure count; an
    /// explicit recovery hint overrides the backoff and is never capped.
    Exponential {
        base_ttl: Duration,
        hint: Option<RecoveryHint>,
        max_backoff: Duration,
    },
    /// Fixed TTL (model-unsupported): does not advance the counter.
    Fixed(Duration),
}

/// Exponential backoff delay: `base_ttl * 2^(failures - 1)` capped at
/// `max_backoff`. `base_ttl` is a floor: a model whose configured
/// `cooldown_seconds` exceeds the global cap keeps its configured bench.
/// The exponent is clamped to avoid overflow on long failure streaks; a
/// saturated multiplication falls back to the cap.
fn exponential_delay(base_ttl: Duration, failures: u32, max_backoff: Duration) -> Duration {
    let exponent = failures.saturating_sub(1).min(31);
    let multiplier = 1u32 << exponent;
    let cap = max_backoff.max(base_ttl);
    base_ttl
        .checked_mul(multiplier)
        .map(|delay| delay.min(cap))
        .unwrap_or(cap)
}

impl CooldownCache {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub async fn is_cooling_down(&self, provider: &str) -> bool {
        let guard = self.inner.read().await;
        match guard.get(provider) {
            Some(entry) => Instant::now() < entry.until,
            None => false,
        }
    }

    /// Record a cooldownable failure and write the resulting bench.
    ///
    /// An explicit recovery hint wins outright (it is never truncated by
    /// `max_backoff`). Without a hint the delay is exponential in the
    /// provider's consecutive failure count, capped at `max_backoff`. An
    /// already-active cooldown is only ever extended, never shortened, and
    /// a failure that lands inside an active bench does not advance the
    /// counter: concurrent duplicates are the same outage.
    pub async fn record_failure(
        &self,
        provider: &str,
        status: u16,
        reason: &str,
        base_ttl: Duration,
        hint: Option<RecoveryHint>,
        max_backoff: Duration,
    ) {
        self.record_failure_inner(
            provider,
            status,
            reason,
            CooldownWrite::Exponential {
                base_ttl,
                hint,
                max_backoff,
            },
        )
        .await;
    }

    /// Fixed-TTL cooldown used by the model-unsupported rule and by
    /// tests that preset a cooldown. Fixed cooldowns do not advance the
    /// consecutive-failure counter: a model-unsupported 400 must not
    /// inflate the exponential backoff earned by a later 429.
    pub async fn mark_cooldown(
        &self,
        provider: &str,
        duration: Duration,
        status: u16,
        reason: &str,
    ) {
        self.record_failure_inner(provider, status, reason, CooldownWrite::Fixed(duration))
            .await;
    }

    async fn record_failure_inner(
        &self,
        provider: &str,
        status: u16,
        reason: &str,
        write: CooldownWrite,
    ) {
        let now = Instant::now();
        let mut guard = self.inner.write().await;
        let entry = guard
            .entry(provider.to_string())
            .or_insert(CooldownEntry {
                until: now,
                status,
                consecutive_failures: 0,
            });
        let already_cooling = now < entry.until;
        let (delay, source) = match write {
            CooldownWrite::Fixed(duration) => (duration, "backoff"),
            CooldownWrite::Exponential {
                base_ttl,
                hint,
                max_backoff,
            } => {
                if !already_cooling {
                    entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
                }
                let failures = entry.consecutive_failures;
                match hint {
                    Some(hint) => (hint.delay, hint.source.as_str()),
                    None => (exponential_delay(base_ttl, failures, max_backoff), "backoff"),
                }
            }
        };
        let candidate_until = now + delay;
        if candidate_until <= entry.until {
            // An active bench is never shortened or relabelled by a later,
            // shorter failure: keep the status paired with the deadline
            // that set it.
            return;
        }
        entry.until = candidate_until;
        entry.status = status;
        let failures = entry.consecutive_failures;
        let duration_secs = entry.until.saturating_duration_since(now).as_secs();
        // Some upstreams (e.g. DeepSeek on auth failure) return bodies
        // longer than a kilobyte. Emit the body in the cooldown warn
        // (truncated) so operator can see *why* a provider was cooled,
        // but do NOT keep the full body in the cache — there is no
        // reader for it. See issue #1.
        tracing::warn!(
            provider = provider,
            status = status,
            duration_secs = duration_secs,
            consecutive_failures = failures,
            cooldown_source = source,
            reason = %crate::util::summarize_for_log(reason, "<empty body>"),
            "provider marked cooldown"
        );
    }

    /// Record a successful upstream response for `provider`.
    ///
    /// Clears the consecutive-failure counter so the next failure starts
    /// again at the baseline TTL. An active cooldown is left untouched: a
    /// concurrent old request succeeding must not erase or shorten a bench
    /// another request just earned. An expired entry is removed (its
    /// counter is zeroed anyway).
    pub async fn mark_success(&self, provider: &str) {
        let now = Instant::now();
        let mut guard = self.inner.write().await;
        let expired = guard
            .get(provider)
            .is_some_and(|entry| entry.until <= now);
        if expired {
            guard.remove(provider);
        } else if let Some(entry) = guard.get_mut(provider) {
            entry.consecutive_failures = 0;
        }
    }

    /// Snapshot of currently-cooling providers for debugging/headers.
    pub async fn active(&self) -> Vec<(String, u16, Duration)> {
        let now = Instant::now();
        let guard = self.inner.read().await;
        guard
            .iter()
            .filter_map(|(k, v)| {
                if v.until > now {
                    Some((k.clone(), v.status, v.until - now))
                } else {
                    None
                }
            })
            .collect()
    }
}

impl Default for CooldownCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cooldown_hints::RecoverySource;

    const MAX_BACKOFF: Duration = Duration::from_secs(14_400);

    async fn failures(c: &CooldownCache, provider: &str) -> u32 {
        c.inner
            .read()
            .await
            .get(provider)
            .map_or(0, |entry| entry.consecutive_failures)
    }

    async fn remaining(c: &CooldownCache, provider: &str) -> Duration {
        c.active()
            .await
            .into_iter()
            .find(|(name, _, _)| name == provider)
            .map_or(Duration::ZERO, |(_, _, left)| left)
    }

    #[tokio::test]
    async fn mark_and_expire() {
        let c = CooldownCache::new();
        assert!(!c.is_cooling_down("p").await);
        c.mark_cooldown("p", Duration::from_millis(50), 429, "rate limit")
            .await;
        assert!(c.is_cooling_down("p").await);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!c.is_cooling_down("p").await);
    }

    #[tokio::test]
    async fn different_providers_independent() {
        let c = CooldownCache::new();
        c.mark_cooldown("a", Duration::from_secs(10), 429, "").await;
        assert!(c.is_cooling_down("a").await);
        assert!(!c.is_cooling_down("b").await);
    }

    #[tokio::test]
    async fn expired_entries_keep_failure_count() {
        let c = CooldownCache::new();
        let hint = RecoveryHint {
            delay: Duration::from_millis(10),
            source: RecoverySource::Header,
        };
        c.record_failure("a", 429, "", Duration::from_secs(300), Some(hint), MAX_BACKOFF)
            .await;
        assert_eq!(failures(&c, "a").await, 1);
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(c.active().await.is_empty());
        assert!(!c.is_cooling_down("a").await);
        assert_eq!(failures(&c, "a").await, 1);
    }

    #[tokio::test]
    async fn active_returns_empty_when_no_entries() {
        let c = CooldownCache::new();
        assert!(c.active().await.is_empty());
    }

    #[tokio::test]
    async fn ttl_at_exact_boundary_counts_as_expired() {
        let c = CooldownCache::new();
        c.mark_cooldown("boundary", Duration::from_millis(10), 503, "")
            .await;
        assert!(c.is_cooling_down("boundary").await);
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert!(!c.is_cooling_down("boundary").await);
        assert!(c.active().await.is_empty());
    }

    #[tokio::test]
    async fn active_skips_expired_entries() {
        // When every entry has expired, active() should return an empty
        // vec (the None branch of the filter_map closure runs).
        let c = CooldownCache::new();
        c.mark_cooldown("expired", Duration::from_millis(5), 429, "x")
            .await;
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert!(c.active().await.is_empty());
    }

    #[tokio::test]
    async fn concurrent_marks_converge() {
        let c = std::sync::Arc::new(CooldownCache::new());
        let mut handles = Vec::new();
        for i in 0..32 {
            let cache = c.clone();
            handles.push(tokio::spawn(async move {
                cache
                    .mark_cooldown(
                        "shared",
                        Duration::from_secs(60),
                        429,
                        &format!("attempt-{i}"),
                    )
                    .await;
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }

        assert!(c.is_cooling_down("shared").await);
        // The reason string is no longer cached — only one entry remains
        // after 32 concurrent writes. The reason is still consumed by
        // the warn log but is not stored in the cooldown entry itself.
        let snapshot = c.active().await;
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot[0].0, "shared");
        assert_eq!(snapshot[0].1, 429);
        // Fixed cooldowns do not advance the backoff counter.
        assert_eq!(failures(&c, "shared").await, 0);
    }

    #[tokio::test]
    async fn fixed_cooldown_does_not_advance_backoff_counter() {
        let c = CooldownCache::new();
        c.mark_cooldown("p", Duration::from_secs(60), 400, "model not supported")
            .await;
        assert_eq!(failures(&c, "p").await, 0);
        tokio::time::sleep(Duration::from_millis(15)).await;
        c.mark_cooldown("p", Duration::from_millis(5), 400, "")
            .await;
        assert_eq!(failures(&c, "p").await, 0);
        c.mark_success("p").await;
        assert_eq!(failures(&c, "p").await, 0);
    }

    #[test]
    fn exponential_sequence_and_cap() {
        let base = Duration::from_secs(300);
        let expected = [300u64, 600, 1200, 2400, 4800, 9600, 14_400, 14_400];
        for (index, want) in expected.into_iter().enumerate() {
            assert_eq!(
                exponential_delay(base, index as u32 + 1, MAX_BACKOFF),
                Duration::from_secs(want)
            );
        }
        let short = Duration::from_secs(5);
        let expected_short = [5u64, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10_240, 14_400];
        for (index, want) in expected_short.into_iter().enumerate() {
            assert_eq!(
                exponential_delay(short, index as u32 + 1, MAX_BACKOFF),
                Duration::from_secs(want)
            );
        }
        assert_eq!(
            exponential_delay(Duration::from_secs(60), 0, MAX_BACKOFF),
            Duration::from_secs(60)
        );
        // A configured baseline above the global cap is a floor, not
        // truncated to the cap.
        let long_base = Duration::from_secs(86_400);
        assert_eq!(exponential_delay(long_base, 1, MAX_BACKOFF), long_base);
        assert_eq!(exponential_delay(long_base, 4, MAX_BACKOFF), long_base);
        // An overflowing baseline saturates at the floor (itself), never
        // wrapping or shrinking below the configured bench.
        assert_eq!(
            exponential_delay(Duration::MAX, 2, MAX_BACKOFF),
            Duration::MAX
        );
    }

    #[tokio::test]
    async fn record_failure_backs_off_and_hint_overrides_cap() {
        let c = CooldownCache::new();
        c.record_failure("p", 429, "body", Duration::from_secs(300), None, MAX_BACKOFF)
            .await;
        assert_eq!(failures(&c, "p").await, 1);
        let left = remaining(&c, "p").await;
        assert!(left > Duration::from_secs(299) && left <= Duration::from_secs(300));

        let hint = RecoveryHint {
            delay: Duration::from_secs(86_400),
            source: RecoverySource::Body,
        };
        c.record_failure("p", 429, "body", Duration::from_secs(300), Some(hint), MAX_BACKOFF)
            .await;
        // The hinted bench extends the active one; the counter does not
        // advance while a bench is active.
        assert_eq!(failures(&c, "p").await, 1);
        // Explicit hints are not truncated to the 4-hour backoff cap.
        let left = remaining(&c, "p").await;
        assert!(left > Duration::from_secs(86_390) && left <= Duration::from_secs(86_400));
    }

    #[tokio::test]
    async fn concurrent_failure_inside_active_bench_keeps_counter_and_status() {
        let c = CooldownCache::new();
        c.record_failure("p", 429, "first", Duration::from_secs(300), None, MAX_BACKOFF)
            .await;
        c.record_failure("p", 429, "second", Duration::from_secs(300), None, MAX_BACKOFF)
            .await;
        assert_eq!(failures(&c, "p").await, 1);
        let left = remaining(&c, "p").await;
        assert!(left > Duration::from_secs(299) && left <= Duration::from_secs(300));

        // A later shorter failure is ignored outright: the active bench
        // keeps both its deadline and the status that set it.
        c.record_failure("p", 503, "third", Duration::from_secs(5), None, MAX_BACKOFF)
            .await;
        let snapshot = c.active().await;
        assert_eq!(snapshot[0].1, 429);
        assert!(remaining(&c, "p").await > Duration::from_secs(299));
    }

    #[tokio::test]
    async fn failure_after_expiry_advances_the_backoff_counter() {
        let c = CooldownCache::new();
        c.record_failure("p", 429, "", Duration::from_millis(5), None, MAX_BACKOFF)
            .await;
        tokio::time::sleep(Duration::from_millis(15)).await;
        c.record_failure("p", 429, "", Duration::from_millis(5), None, MAX_BACKOFF)
            .await;
        assert_eq!(failures(&c, "p").await, 2);

        let c = CooldownCache::new();
        c.record_failure("p", 429, "", Duration::from_secs(5), None, MAX_BACKOFF)
            .await;
        c.inner.write().await.get_mut("p").unwrap().until =
            Instant::now() - Duration::from_millis(1);
        c.record_failure("p", 429, "", Duration::from_secs(5), None, MAX_BACKOFF)
            .await;
        assert_eq!(failures(&c, "p").await, 2);
        let left = remaining(&c, "p").await;
        assert!(left > Duration::from_secs(9) && left <= Duration::from_secs(10));
    }

    #[tokio::test]
    async fn active_until_is_never_shortened() {
        let c = CooldownCache::new();
        c.record_failure("p", 429, "", Duration::from_secs(300), None, MAX_BACKOFF)
            .await;
        let before = remaining(&c, "p").await;
        c.record_failure("p", 500, "", Duration::from_secs(5), None, MAX_BACKOFF)
            .await;
        let after = remaining(&c, "p").await;
        // Second failure's bench is shorter than the remaining first
        // bench, so neither the deadline nor the status changes.
        assert!(after > Duration::from_secs(298));
        assert!(before >= after);
        let snapshot = c.active().await;
        assert_eq!(snapshot[0].1, 429);
    }

    #[tokio::test]
    async fn mark_success_zeros_counter_but_keeps_active_until() {
        let c = CooldownCache::new();
        c.record_failure("p", 429, "", Duration::from_secs(300), None, MAX_BACKOFF)
            .await;
        let before = remaining(&c, "p").await;
        c.mark_success("p").await;
        assert_eq!(failures(&c, "p").await, 0);
        assert!(c.is_cooling_down("p").await);
        let after = remaining(&c, "p").await;
        assert!(after > Duration::from_secs(298));
        assert!(before >= after);

        // No entry: a success is a no-op.
        c.mark_success("never-seen").await;
        assert!(!c.is_cooling_down("never-seen").await);
    }

    #[tokio::test]
    async fn mark_success_removes_expired_entry() {
        let c = CooldownCache::new();
        c.record_failure("p", 429, "", Duration::from_millis(5), None, MAX_BACKOFF)
            .await;
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert_eq!(failures(&c, "p").await, 1);
        c.mark_success("p").await;
        assert!(c.inner.read().await.get("p").is_none());
        assert_eq!(failures(&c, "p").await, 0);
    }

    #[tokio::test]
    async fn expired_entry_success_and_fresh_failure_start_at_baseline() {
        let c = CooldownCache::new();
        c.record_failure("p", 429, "", Duration::from_secs(300), None, MAX_BACKOFF)
            .await;
        c.mark_success("p").await;
        assert_eq!(failures(&c, "p").await, 0);
        // Simulate expiry of the still-active entry without sleeping five
        // minutes: the next record increments to 1 only if we clear it.
        c.inner.write().await.remove("p");
        c.record_failure("p", 429, "", Duration::from_secs(300), None, MAX_BACKOFF)
            .await;
        assert_eq!(failures(&c, "p").await, 1);
    }

    #[test]
    fn default_impl_matches_new() {
        // Default must behave the same as new() so the type can be used in
        // struct initializers and Default-derive contexts.
        let default_cache = CooldownCache::default();
        let new_cache = CooldownCache::new();

        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            assert!(default_cache.active().await.is_empty());
            assert!(new_cache.active().await.is_empty());
            assert!(!default_cache.is_cooling_down("anything").await);
            assert!(!new_cache.is_cooling_down("anything").await);
        });
    }

    #[tokio::test]
    async fn mark_cooldown_does_not_cache_reason_body() {
        // After deleting the `reason` field on `CooldownEntry`, the cache
        // no longer holds the upstream body — `crate::util::summarize_for_log` is
        // still applied to the warn log. We can't easily intercept
        // `tracing::warn!` here without a subscriber; what we *can*
        // assert is that `active()` (the only remaining snapshot
        // interface) returns just (name, status, ttl) and never a body.
        let c = CooldownCache::new();
        c.mark_cooldown("p", Duration::from_secs(5), 503, "any body")
            .await;
        let snapshot = c.active().await;
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot[0].0, "p");
        assert_eq!(snapshot[0].1, 503);
        // Snapshot is a 3-tuple — no 4th element to leak body into.
        // (Type system enforces this; the comment is for readers.)
    }
}
