import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import embedder_preproc as ep  # noqa: E402


def tiny_onnx(path, sub, mul, flip):
    """input -> Sub -> Mul -> (Gather [2,1,0]) -> per-channel mean: what a converted model does."""
    nodes = [
        helper.make_node("Sub", ["input", "sub"], ["a"], name="Sub_0"),
        helper.make_node("Mul", ["a", "mul"], ["b"], name="Mul_0"),
    ]
    last = "b"
    inits = [
        numpy_helper.from_array(np.array(sub, np.float32).reshape(1, 3, 1, 1), "sub"),
        numpy_helper.from_array(np.array(mul, np.float32).reshape(1, 3, 1, 1), "mul"),
    ]
    if flip:
        inits.append(numpy_helper.from_array(np.array([2, 1, 0], np.int64), "idx"))
        nodes.append(helper.make_node("Gather", [last, "idx"], ["c"], axis=1, name="Gather_0"))
        last = "c"
    nodes += [
        helper.make_node("ReduceMean", [last], ["m"], axes=[2, 3], keepdims=0),
    ]
    g = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 4, 4])],
        [helper.make_tensor_value_info("m", TensorProto.FLOAT, ["batch", 3])],
        inits,
    )
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]), str(path))


@pytest.mark.parametrize("flip", [False, True])
def test_baked_net_sees_exactly_the_requested_tensor(tmp_path, flip):
    tiny_onnx(tmp_path / "m.onnx", [10.0, 20.0, 30.0], [0.5, 0.25, 0.125], flip)
    b = ep.Baked(tmp_path / "m.onnx")
    assert b.flips == flip
    z = np.random.default_rng(0).normal(size=(2, 3, 4, 4))
    got = b.net(z)
    # what follows the baked Sub/Mul (and Gather) is z itself, whatever is baked in front of it
    assert np.allclose(got, z.mean(axis=(2, 3)), atol=1e-4)


def test_net_input_channel_order_and_normalisation():
    face = np.zeros((1, 2, 2, 3), np.uint8)
    face[..., 0], face[..., 1], face[..., 2] = 10, 20, 30  # BGR image
    bgr = ep.net_input(face, "bgr", "01")
    rgb = ep.net_input(face, "rgb", "01")
    assert bgr[0, :, 0, 0].tolist() == pytest.approx([10 / 255, 20 / 255, 30 / 255])
    assert rgb[0, :, 0, 0].tolist() == pytest.approx([30 / 255, 20 / 255, 10 / 255])
    pm1 = ep.net_input(face, "rgb", "pm1")
    assert pm1[0, 0, 0, 0] == pytest.approx((30 - 127.5) / 127.5)
    repo = ep.net_input(face, "rgb", "repo")
    assert repo[0, 0, 0, 0] == pytest.approx((30 / 255 - 0.5312) / 0.2873)


def test_auc_separates_identities():
    rng = np.random.default_rng(1)
    centres = rng.normal(size=(4, 16))
    labels = np.repeat(np.arange(4).astype(str), 5)
    good = centres[np.repeat(np.arange(4), 5)] + 0.1 * rng.normal(size=(20, 16))
    assert ep.auc(good, labels)[0] > 0.99
    assert ep.auc(rng.normal(size=(20, 16)), labels)[0] < 0.8
