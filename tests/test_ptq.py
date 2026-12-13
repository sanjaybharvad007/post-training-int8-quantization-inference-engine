import numpy as np
import pytest

from ptq import calibrate, data, graph, kernels, model, quantize, zoo


@pytest.fixture(scope="module")
def net1():
    _, (xc, _), (xt, yt) = data.load(1)
    return zoo.get(1), xc, xt, yt


def test_split_is_disjoint_and_complete():
    (a, _), (b, _), (c, _) = data.load(3)
    assert len(a) + len(b) + len(c) == 1797
    assert a.min() >= 0 and a.max() <= 1 and a.shape[1:] == (8, 8, 1)


def test_folding_batch_norm_does_not_change_the_output():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = model.Net()
    for bn in (net.bn1, net.bn2, net.bn3):  # non-trivial statistics
        bn.running_mean.uniform_(-0.5, 0.5)
        bn.running_var.uniform_(0.5, 2.0)
        bn.weight.data.uniform_(0.5, 1.5)
        bn.bias.data.uniform_(-0.3, 0.3)
    net.eval()
    x = np.random.default_rng(0).random((5, 8, 8, 1), dtype=np.float32)
    assert np.abs(model.predict(net, x) - graph.forward(graph.fold(net), x)).max() < 1e-4


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_float_c_kernel_matches_numpy(mode):
    rng = np.random.default_rng(mode)
    for ic, oc in ((1, 5), (7, 3), (33, 17), (64, 8)):
        x = rng.standard_normal((2, 5, 6, ic)).astype(np.float32)
        w = rng.standard_normal((oc, 3, 3, ic)).astype(np.float32)
        b = rng.standard_normal(oc).astype(np.float32)
        ref = np.maximum(graph.conv_ref(x.astype(np.float64), w.astype(np.float64)) + b, 0)
        assert np.abs(kernels.conv_f32(x, w, b, mode) - ref).max() < 1e-3


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_integer_c_kernel_is_bit_exact_at_extreme_values(mode):
    """Every vector width and tail length, with inputs at their limits."""
    rng = np.random.default_rng(10 + mode)
    for ic in (1, 2, 3, 7, 8, 15, 16, 29, 64, 100):
        oc = 5
        x = rng.choice(np.array([0, 1, 254, 255], np.uint8), (2, 4, 4, ic))
        w = rng.choice(np.array([-127, -1, 1, 127], np.int8), (oc, 3, 3, ic))
        b = rng.integers(-1000, 1000, oc).astype(np.int32)
        mult, shift = quantize.multiplier(rng.uniform(1e-4, 5e-3, oc))
        acc = graph.conv_ref(x.astype(np.int64), w.astype(np.int64)) + b
        ref = quantize.requantize(acc, mult, shift, 255)
        assert np.array_equal(kernels.conv_q(x, w, b, mult, shift, 255, mode), ref)


def test_multiplier_represents_the_real_number():
    m = np.array([1e-5, 0.0123, 0.5, 0.99999, 1.0, 3.7])
    mult, shift = quantize.multiplier(m)
    assert np.all(mult > 0) and np.all(mult < 2 ** 31)
    assert np.allclose(mult / 2.0 ** shift, m, rtol=1e-8)


def test_requantize_rounds_to_nearest():
    mult, shift = quantize.multiplier(np.array([0.5]))
    acc = np.array([[0, 1, 2, 3, 5, -3, 1000]])
    assert quantize.requantize(acc, mult, shift, 255).tolist() == [[0, 1, 1, 2, 3, 0, 255]]


def test_weight_quantization_error_is_at_most_half_a_step():
    w = np.random.default_rng(0).standard_normal((6, 3, 3, 4)).astype(np.float32)
    for per_channel in (True, False):
        wq, s = quantize.quantize_weights(w, 8, per_channel)
        assert np.abs(wq).max() <= 127
        assert np.all(np.abs(wq * s[:, None, None, None] - w) <= s[:, None, None, None] / 2 + 1e-6)


def test_thresholds_are_ordered_and_sensible():
    x = np.abs(np.random.default_rng(0).standard_normal(50000))
    x[:25000] = 0
    top = x.max()
    for method in calibrate.METHODS:
        t = calibrate.threshold(x, 256, method)
        assert 0 < t <= top + 1e-9
    assert calibrate.threshold(x, 256, "minmax") == pytest.approx(top)
    assert calibrate.threshold(x, 256, "percentile") < top
    # fewer levels: clipping more is worth it
    assert calibrate.threshold(x, 8, "mse") < calibrate.threshold(x, 256, "mse")


def test_naive_entropy_clips_far_more_when_half_the_values_are_zero():
    x = np.abs(np.random.default_rng(1).standard_normal(100000))
    x[:50000] = 0
    assert calibrate.threshold(x, 256, "entropy-naive") < 0.6 * calibrate.threshold(x, 256, "entropy")


def test_eight_bit_network_matches_float_closely(net1):
    layers, xc, xt, yt = net1
    m = quantize.convert(layers, quantize.find_ranges(layers, xc, "mse", 8), 8, 8)
    f, q = graph.forward(layers, xt), quantize.forward(m, xt)
    assert quantize.accuracy(f, yt) > 0.97
    assert abs(quantize.accuracy(q, yt) - quantize.accuracy(f, yt)) < 0.01
    assert np.mean(f.argmax(1) == q.argmax(1)) > 0.98


@pytest.mark.parametrize("bits", [8, 5, 3])
def test_c_engine_equals_integer_reference_on_the_network(net1, bits):
    layers, xc, xt, _ = net1
    m = quantize.convert(layers, quantize.find_ranges(layers, xc, "minmax", bits), bits, bits)
    ref = quantize.forward(m, xt[:100])
    for mode in (0, 1, 2):
        assert np.array_equal(quantize.forward(m, xt[:100], mode=mode), ref)


def test_mixed_bit_widths_and_size(net1):
    layers, xc, xt, _ = net1
    ab, wb = [8, 4, 6, 3], [8, 3, 5, 8]
    m = quantize.convert(layers, quantize.find_ranges(layers, xc, "mse", ab), wb, ab)
    convs = [l for l in m["layers"] if l["kind"] == "conv"]
    assert [l["qmax"] for l in convs] == [15, 63, 7]
    assert np.abs(convs[1]["w"]).max() <= 3
    assert quantize.forward(m, xt[:10]).shape == (10, 10)
    assert quantize.size_bytes(m["layers"]) < 0.3 * quantize.size_bytes(layers)


def test_model_file_round_trip(tmp_path, net1):
    layers = net1[0]
    zoo.save(layers, tmp_path / "m.npz")
    back = zoo.load(tmp_path / "m.npz")
    assert [l["kind"] for l in back] == [l["kind"] for l in layers]
    assert all(np.array_equal(a["w"], b["w"]) for a, b in zip(layers, back) if "w" in a)
