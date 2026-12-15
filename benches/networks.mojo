# Temporary solution for performance regressions, see usage in pixi.toml

from std.benchmark import Bench, BenchConfig, BenchId
from std.os import abort

from mograd import Tensor, Device
import mograd.nn as nn
from mograd.nn import Module, Parameter
from examples.mnist.model import MLP
from examples.tinyshakespear.model import TinyTransformer

comptime VOCAB = 65
comptime BATCH = 32
comptime SEQ = 256
comptime D_MODEL = 512
comptime HEADS = 8


struct SwiGLUBlock(Module):
    var norm1: nn.LayerNorm
    var norm2: nn.LayerNorm
    var qkv: List[nn.Linear]
    var out: nn.Linear
    var gate: nn.Linear
    var up: nn.Linear
    var down: nn.Linear

    def __init__(out self):
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.norm2 = nn.LayerNorm(D_MODEL)
        self.qkv = List[nn.Linear]()
        for _ in range(3):
            self.qkv.append(nn.Linear(D_MODEL, D_MODEL, bias=False))
        self.out = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.gate = nn.Linear(D_MODEL, 1536, bias=False)
        self.up = nn.Linear(D_MODEL, 1536, bias=False)
        self.down = nn.Linear(1536, D_MODEL, bias=False)

    def __call__(mut self, x: Tensor) raises -> Tensor:
        var h = self.norm1(x)
        var heads = List[Tensor]()
        for i in range(3):
            var p = self.qkv[i](h).reshape((x.shape(0), x.shape(1), HEADS, D_MODEL // HEADS))
            heads.append(p.cast(DType.float16).transpose(1, 2))
        var attn = heads[0].scaled_dot_product_attention(heads[1], heads[2], is_causal=True)
        h = x + self.out(attn.transpose(1, 2).reshape((x.shape(0), x.shape(1), D_MODEL)).cast(DType.float32))

        var n = self.norm2(h)
        var g = self.gate(n)
        var silu = g / (g.neg().exp() + Float32(1.0))
        return h + self.down(silu * self.up(n))

    def parameters(mut self) -> List[Parameter]:
        var ps = self.norm1.parameters()
        ps += self.norm2.parameters()
        for i in range(3):
            ps += self.qkv[i].parameters()
        ps += self.out.parameters()
        ps += self.gate.parameters()
        ps += self.up.parameters()
        ps += self.down.parameters()
        return ps^


def realize(t: Tensor) raises -> Tensor:
    return Tensor.from_buffer(t.device.value(), t.op.layout().copy(), t.value())


def bench_step[StepFn: def() raises -> None](mut m: Bench, device: Device, name: String, mut step: StepFn) raises:
    def run() {mut step, imm device}:
        try:
            step()
            device.ctx.synchronize()
        except e:
            abort(String(e))

    m.bench_function(run, BenchId(name))


def bench_mnist_train(mut m: Bench, device: Device) raises:
    var model = MLP()
    var opt = nn.SGD(model.parameters(), lr=Float32(0.01))
    var x = realize(Tensor.uniform(device, (32, 784), seed=1))
    var y = realize(Tensor.randint(device, (32,), 0, 10, seed=2).one_hot(10).cast(DType.float32))

    def step() raises {mut}:
        var loss = model(x).cross_entropy(y)
        opt.step(loss.gradient(opt.parameters()))

    bench_step(m, device, "mnist_train", step)


def bench_decoder_train(mut m: Bench, device: Device) raises:
    var model = TinyTransformer(VOCAB, D_MODEL, 2048, 6, HEADS)
    var opt = nn.AdamW(model.parameters(), lr=Float32(3e-4))
    var x = realize(Tensor.randint(device, (BATCH, SEQ), 0, VOCAB, seed=1))
    var y = realize(Tensor.randint(device, (BATCH * SEQ,), 0, VOCAB, seed=2).one_hot(VOCAB).cast(DType.float32))

    def step() raises {mut}:
        var loss = model(x).reshape((-1, VOCAB)).cross_entropy(y)
        opt.step(loss.gradient(opt.parameters()))

    bench_step(m, device, "decoder_train", step)


def bench_decoder_infer(mut m: Bench, device: Device) raises:
    var model = TinyTransformer(VOCAB, D_MODEL, 2048, 6, HEADS)
    var x = realize(Tensor.randint(device, (BATCH, SEQ), 0, VOCAB, seed=1))

    def step() raises {mut}:
        _ = model(x).argmax(axis=-1).value()

    bench_step(m, device, "decoder_infer", step)


def bench_swiglu_train(mut m: Bench, device: Device) raises:
    var model = SwiGLUBlock()
    var opt = nn.AdamW(model.parameters(), lr=Float32(3e-4))
    var x = realize(Tensor.randn(device, (BATCH, SEQ, D_MODEL), seed=1))

    def step() raises {mut}:
        opt.step(model(x).mean().gradient(opt.parameters()))

    bench_step(m, device, "swiglu_train", step)


def main() raises:
    var m = Bench(BenchConfig(max_iters=1000, min_runtime_secs=2, max_runtime_secs=5))
    var device = Device()

    bench_decoder_train(m, device)
    bench_decoder_infer(m, device)
    bench_swiglu_train(m, device)
    bench_mnist_train(m, device)

    m.dump_report()
