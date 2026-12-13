//! Reverse-mode AD turns each slice of a tensor into a zero pad of its
//! cotangent and adds the pads: `n` slices of one tensor (the parameters of a
//! model cut out of one vector) would cost `n` full-size additions. The
//! program freeze replays a sum of disjoint pads as one concatenation.

use tenferro_ad::AdContext;
use tenferro_runtime::program::{CoreSemanticOp, SemanticOpRef};
use tenferro_runtime::{DType, GraphCompiler, Runtime, SliceConfig, TraceContext, TracedTensor};

fn count(program: &tenferro_runtime::CompiledGraph, f: impl Fn(&CoreSemanticOp) -> bool) -> usize {
    program
        .program()
        .operations()
        .filter(|operation| matches!(operation.op(), SemanticOpRef::Core(op) if f(op)))
        .count()
}

fn slice(x: &TracedTensor, shape: &[usize], axis: usize, start: usize, end: usize) -> TracedTensor {
    let mut starts = vec![0; shape.len()];
    let mut limits = shape.to_vec();
    starts[axis] = start;
    limits[axis] = end;
    x.slice(SliceConfig {
        starts,
        limits,
        strides: vec![1; shape.len()],
    })
    .unwrap()
}

/// Gradient of `sum_k sum(exp(x[ranges_k]))` by `x`, compiled and run.
fn gradient(
    shape: &[usize],
    axis: usize,
    ranges: &[(usize, usize)],
    x: &[f64],
) -> (Vec<f64>, usize, usize) {
    let trace = TraceContext::new();
    let xt = trace.input_concrete_shape(DType::F64, shape).unwrap();
    let mut loss: Option<TracedTensor> = None;
    for &(start, end) in ranges {
        let s = slice(&xt, shape, axis, start, end);
        let term = s.exp().unwrap().reduce_sum(None).unwrap();
        loss = Some(match loss {
            None => term,
            Some(l) => l.add(&term).unwrap(),
        });
    }
    let ad = AdContext::builder().build().unwrap();
    let g = ad.grad(&loss.unwrap(), &xt).unwrap();
    let program = GraphCompiler::new()
        .compile_with_inputs(&[&g], &[&xt])
        .unwrap();
    let full_adds = count(&program, |op| matches!(op, CoreSemanticOp::Add));
    let concats = count(&program, |op| {
        matches!(op, CoreSemanticOp::Concatenate { .. })
    });

    let mut engine = tenferro_cpu::CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();
    let input = tenferro_runtime::Tensor::from_vec_col_major(shape.to_vec(), x.to_vec()).unwrap();
    let read = tenferro_tensor::TensorRead::from_tensor(&input);
    let target = tenferro_runtime::ExecutionEngine::target(&engine);
    let prepared = runtime
        .prepare(&program, &[read.clone()], &[target])
        .unwrap();
    let outputs = runtime.run(&mut [&mut engine], &prepared, &[read]).unwrap();
    let values = outputs
        .into_iter()
        .next()
        .unwrap()
        .into_owned()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec();
    (values, full_adds, concats)
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-14 * w.abs(), "{got:?} vs {want:?}");
    }
}

/// The expected gradient: `exp(x)` times how often an element is covered.
fn expected(shape: &[usize], axis: usize, ranges: &[(usize, usize)], x: &[f64]) -> Vec<f64> {
    // column-major: the index along `axis` of flat element `i`
    let stride: usize = shape[..axis].iter().product();
    x.iter()
        .enumerate()
        .map(|(i, v)| {
            let along = (i / stride) % shape[axis];
            let covered = ranges
                .iter()
                .filter(|(s, e)| (*s..*e).contains(&along))
                .count();
            v.exp() * covered as f64
        })
        .collect()
}

#[test]
fn disjoint_slice_cotangents_are_one_concatenation() {
    let shape = [10];
    let ranges = [(3, 6), (0, 2), (6, 9)]; // a gap at 2, a tail at 9
    let x: Vec<f64> = (0..10).map(|i| 0.3 * i as f64 - 1.0).collect();
    let (got, adds, concats) = gradient(&shape, 0, &ranges, &x);
    assert_close(&got, &expected(&shape, 0, &ranges, &x));
    assert_eq!(adds, 0, "the pads are still added"); // (no other additions: d exp = exp)
    assert_eq!(concats, 1);
}

#[test]
fn disjoint_slices_along_an_inner_axis() {
    let shape = [3, 8, 2];
    let ranges = [(0, 3), (5, 8), (3, 4)];
    let x: Vec<f64> = (0..48).map(|i| (i as f64 * 0.37).sin()).collect();
    let (got, adds, concats) = gradient(&shape, 1, &ranges, &x);
    assert_close(&got, &expected(&shape, 1, &ranges, &x));
    assert_eq!(adds, 0, "the pads are still added"); // (no other additions: d exp = exp)
    assert_eq!(concats, 1);
}

#[test]
fn overlapping_slices_are_still_added() {
    let shape = [8];
    let ranges = [(0, 4), (2, 6), (6, 8)];
    let x: Vec<f64> = (0..8).map(|i| 1.0 + i as f64).collect();
    let (got, _, _) = gradient(&shape, 0, &ranges, &x);
    assert_close(&got, &expected(&shape, 0, &ranges, &x));
}

#[test]
fn more_pieces_than_one_operation_takes() {
    // 300 pieces of one vector: concatenated in blocks of at most 255 inputs
    let shape = [601];
    let ranges: Vec<(usize, usize)> = (0..300).map(|k| (2 * k, 2 * k + 1)).collect();
    let x: Vec<f64> = (0..601).map(|i| (i as f64 * 0.01).cos()).collect();
    let (got, adds, concats) = gradient(&shape, 0, &ranges, &x);
    assert_close(&got, &expected(&shape, 0, &ranges, &x));
    assert_eq!(adds, 0);
    assert_eq!(concats, 3);
}
