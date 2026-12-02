//! Reverse-mode AD imports the primal operations a gradient needs next to the
//! ones the forward trace already holds. Compiled together, a value and its
//! gradient must evaluate the shared forward pass once: the program freeze
//! merges operations with the same op and the same inputs.

use tenferro_ad::AdContext;
use tenferro_runtime::program::{CoreSemanticOp, SemanticOpRef};
use tenferro_runtime::{DType, GraphCompiler, Runtime, TraceContext};

fn tanh_count(program: &tenferro_runtime::CompiledGraph) -> usize {
    program
        .program()
        .operations()
        .filter(|operation| matches!(operation.op(), SemanticOpRef::Core(CoreSemanticOp::Tanh)))
        .count()
}

#[test]
fn value_and_gradient_share_the_forward_pass() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
    let y = x.tanh().unwrap().mul(&x).unwrap().reduce_sum(None).unwrap();
    let ad = AdContext::builder().build().unwrap();
    let g = ad.grad(&y, &x).unwrap();

    let value = GraphCompiler::new()
        .compile_with_inputs(&[&y], &[&x])
        .unwrap();
    let gradient = GraphCompiler::new()
        .compile_with_inputs(&[&g], &[&x])
        .unwrap();
    let both = GraphCompiler::new()
        .compile_with_inputs(&[&y, &g], &[&x])
        .unwrap();
    assert_eq!(tanh_count(&value), 1);
    assert_eq!(tanh_count(&gradient), 1);
    assert_eq!(tanh_count(&both), 1, "the forward pass is evaluated twice");

    // and the merged program computes the same numbers
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();
    let input =
        tenferro_runtime::Tensor::from_vec_col_major(vec![4], vec![0.1_f64, -0.4, 1.3, 2.0])
            .unwrap();
    let read = tenferro_tensor::TensorRead::from_tensor(&input);
    let target = tenferro_runtime::ExecutionEngine::target(&engine);
    let prepared = runtime.prepare(&both, &[read.clone()], &[target]).unwrap();
    let outputs = runtime.run(&mut [&mut engine], &prepared, &[read]).unwrap();
    let values: Vec<Vec<f64>> = outputs
        .into_iter()
        .map(|output| {
            output
                .into_owned()
                .unwrap()
                .as_slice::<f64>()
                .unwrap()
                .to_vec()
        })
        .collect();
    let xs = [0.1_f64, -0.4, 1.3, 2.0];
    let want_y: f64 = xs.iter().map(|v| v * v.tanh()).sum();
    assert!((values[0][0] - want_y).abs() < 1e-14);
    for (got, v) in values[1].iter().zip(xs) {
        let want = v.tanh() + v * (1.0 - v.tanh() * v.tanh());
        assert!((got - want).abs() < 1e-14);
    }
}

#[test]
fn identical_operations_on_the_same_inputs_are_merged() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let a = x.tanh().unwrap();
    let b = x.tanh().unwrap();
    let c = x.exp().unwrap().tanh().unwrap();
    let out = a.add(&b).unwrap().add(&c).unwrap();
    let program = GraphCompiler::new()
        .compile_with_inputs(&[&out], &[&x])
        .unwrap();
    // tanh(x) once, tanh(exp(x)) once: different inputs are not merged
    assert_eq!(tanh_count(&program), 2);
}
