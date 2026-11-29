//! Bounded `#![no_std]` binary min-heap for delayed spike delivery.

/// A scheduled synaptic spike event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpikeEvent {
    pub deliver_us: u64,
    pub src: u16,
    pub dst: u16,
    pub synapse_idx: u32,
    pub weight: f32,
}

impl SpikeEvent {
    const EMPTY: Self = Self {
        deliver_us: u64::MAX,
        src: 0,
        dst: 0,
        synapse_idx: 0,
        weight: 0.0,
    };
}

/// Fixed-capacity binary min-heap ordered by earliest `deliver_us`.
///
/// Zero dynamic allocation; returns `false` on overflow instead of panicking.
pub struct EventQueue<const CAP: usize> {
    heap: [SpikeEvent; CAP],
    len: usize,
}

impl<const CAP: usize> Default for EventQueue<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> EventQueue<CAP> {
    pub const fn new() -> Self {
        Self {
            heap: [SpikeEvent::EMPTY; CAP],
            len: 0,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn peek_time(&self) -> Option<u64> {
        if self.len == 0 {
            None
        } else {
            Some(self.heap[0].deliver_us)
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Push a spike event onto the min-heap. Returns `false` if the queue is full.
    pub fn push(&mut self, ev: SpikeEvent) -> bool {
        if self.len >= CAP {
            return false;
        }
        let mut idx = self.len;
        self.heap[idx] = ev;
        self.len += 1;

        while idx > 0 {
            let parent = (idx - 1) / 2;
            if self.heap[idx].deliver_us < self.heap[parent].deliver_us {
                self.heap.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
        true
    }

    /// Pop the earliest spike event if its timestamp is `<= now_us`.
    pub fn pop_if_due(&mut self, now_us: u64) -> Option<SpikeEvent> {
        if self.len == 0 || self.heap[0].deliver_us > now_us {
            return None;
        }
        let top = self.heap[0];
        self.len -= 1;
        if self.len > 0 {
            self.heap[0] = self.heap[self.len];
            self.sift_down(0);
        }
        Some(top)
    }

    fn sift_down(&mut self, mut idx: usize) {
        loop {
            let left = idx * 2 + 1;
            if left >= self.len {
                break;
            }
            let right = left + 1;
            let smallest =
                if right < self.len && self.heap[right].deliver_us < self.heap[left].deliver_us {
                    right
                } else {
                    left
                };

            if self.heap[smallest].deliver_us < self.heap[idx].deliver_us {
                self.heap.swap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_heap_orders_by_deliver_time() {
        let mut q = EventQueue::<8>::new();
        for (i, t) in [50u64, 10, 30, 20, 40].into_iter().enumerate() {
            assert!(q.push(SpikeEvent {
                deliver_us: t,
                src: 0,
                dst: i as u16,
                synapse_idx: i as u32,
                weight: 0.5,
            }));
        }

        let mut out = [0u64; 5];
        for slot in &mut out {
            let ev = q.pop_if_due(100);
            assert!(ev.is_some());
            if let Some(e) = ev {
                *slot = e.deliver_us;
            }
        }
        assert_eq!(out, [10, 20, 30, 40, 50]);
        assert!(q.is_empty());
    }
}
