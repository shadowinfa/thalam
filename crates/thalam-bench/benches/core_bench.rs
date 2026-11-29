use criterion::{Criterion, black_box, criterion_group, criterion_main};
use thalam_hv::HyperVec;
use thalam_liquid::LiquidNetwork;
use thalam_memory::{AssociativeMemory, BitSlicedSlot, DEFAULT_OOD_THRESHOLD};

fn bench_thalam_core(c: &mut Criterion) {
    let a = HyperVec::from_seed(1);
    let b = HyperVec::from_seed(2);

    c.bench_function("HyperVec::bind (10240b XOR)", |bencher| {
        bencher.iter(|| black_box(black_box(&a).bind(black_box(&b))))
    });

    c.bench_function("HyperVec::hamming_bits (10240b POPCNT)", |bencher| {
        bencher.iter(|| black_box(black_box(&a).hamming_bits(black_box(&b))))
    });

    c.bench_function("HyperVec::permute (shift=37)", |bencher| {
        bencher.iter(|| black_box(black_box(&a).permute(black_box(37))))
    });

    let mut slot = BitSlicedSlot::new_inactive(0, 0x1234);
    c.bench_function("BitSlicedSlot::bundle_unit (4-bit 64-wide)", |bencher| {
        bencher.iter(|| {
            slot.bundle_unit(black_box(&a));
            black_box(slot.prototype());
        })
    });

    let mut mem = Box::new(AssociativeMemory::<64>::new(DEFAULT_OOD_THRESHOLD));
    for i in 0..64u16 {
        let hv = HyperVec::from_seed(10_000 + u64::from(i));
        mem.learn(i, &hv, 2);
    }
    c.bench_function("AssociativeMemory::query (64 classes)", |bencher| {
        bencher.iter(|| black_box(mem.query(black_box(&a))))
    });

    let mut net = Box::new(LiquidNetwork::<128, 4096, 1024>::from_seed_topology(
        42, 32, 0.80, 500, 100,
    ));
    let mut t = 1_000u64;
    c.bench_function("sLTC propagate_spike (fan-out 32)", |bencher| {
        bencher.iter(|| {
            net.queue.clear();
            t = t.wrapping_add(1_000);
            let res = net.propagate_spike(0, black_box(t));
            black_box(res)
        })
    });
}

criterion_group!(benches, bench_thalam_core);
criterion_main!(benches);
