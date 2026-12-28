import pytest
import torch

from aremdunet.config import ModelConfig
from aremdunet.losses import segmentation_loss
from aremdunet.models.network import VARIANTS, build_model

SMALL = ModelConfig(features=[4, 4, 4, 8, 8, 8], attention_filters=4)


def test_layer_sizes_match_table_2():
    net = build_model("AREmdU-Net", ModelConfig()).eval()
    path = net.paths[0]
    layers = [*net.enc, path.base, *path.blocks, path.out]
    expected = [(25, 96), (50, 48), (100, 24), (200, 12), (400, 6), (800, 3), (400, 3),
                (200, 6), (100, 12), (50, 24), (25, 48), (13, 96), (2, 96)]
    seen = []
    for layer in layers:
        layer.register_forward_hook(lambda _m, _i, out: seen.append(tuple(out.shape[1:])))
    with torch.inference_mode():
        assert net(torch.zeros(1, 4, 96, 96, 96)).shape == (1, 3, 2, 96, 96, 96)
    assert seen == [(c, s, s, s) for c, s in expected]


@pytest.mark.parametrize("name", VARIANTS)
def test_every_parameter_learns(name):
    net = build_model(name, SMALL)
    y = torch.randint(0, 4, (1, 64, 64, 64))
    segmentation_loss(net(torch.randn(1, 4, 64, 64, 64)), y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_checkpointing_gives_the_same_gradients():
    torch.manual_seed(0)
    plain, saving = build_model("AREmdU-Net", SMALL), build_model("AREmdU-Net", SMALL, True)
    saving.load_state_dict(plain.state_dict())
    x, y = torch.randn(1, 4, 64, 64, 64), torch.randint(0, 4, (1, 64, 64, 64))
    for net in (plain, saving):
        segmentation_loss(net(x), y).backward()
    for a, b in zip(plain.parameters(), saving.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)
