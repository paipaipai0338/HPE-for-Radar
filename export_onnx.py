"""Export and verify the pose network from a training checkpoint."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from run.utils.build_model import build_model



def gather(features, indices):
    flat = indices.long().reshape(indices.shape[0], -1)
    result = features.gather(2, flat[:, None].expand(-1, features.shape[1], -1))
    return result.reshape(features.shape[0], features.shape[1], *indices.shape[1:])


def fps(xyz, count):
    count = int(count)
    size = int(xyz.shape[1])
    threads = 2 ** (size.bit_length() - 1)
    bits = threads.bit_length() - 1
    # Match CUDA's reduction tie order, including each thread's strided scan.
    order = [int(f'{i:0{bits}b}'[::-1], 2) for i in range(threads)]
    order = [j for i in order for j in range(i, size, threads)]
    order = torch.tensor(order, device=xyz.device)
    distances = torch.full_like(xyz[..., 0], 1e10)
    valid = xyz.square().sum(-1) > 1e-3
    current = torch.zeros(xyz.shape[0], 1, dtype=torch.long, device=xyz.device)
    selected = [current]
    for _ in range(1, count):
        anchor = xyz.gather(1, current[..., None].expand(-1, -1, 3))
        distances = torch.minimum(distances, (xyz - anchor).square().sum(-1))
        ranked = torch.where(valid, distances, -torch.ones_like(distances))[:, order]
        current = order[ranked.argmax(-1)].unsqueeze(-1)
        selected.append(current)
    return torch.cat(selected, dim=1)


def ball_query(radius, count, xyz, anchors):
    size = int(xyz.shape[1])
    distances = (anchors[:, :, None] - xyz[:, None]).square().sum(-1)
    indices = torch.arange(size, device=xyz.device).expand_as(distances)
    indices = torch.where(distances < radius * radius, indices, size)
    indices = indices.topk(count, dim=-1, largest=False, sorted=True).values
    first = torch.where(indices[..., :1] < size, indices[..., :1], 0)
    return torch.where(indices < size, indices, first)


class ExportModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, points, mask):
        return self.model({'input': points, 'mask': mask})['pose']


class SpectrumPose(torch.nn.Module):
    """One complete DPK spectrum and one valid person box per invocation."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spectrum, bbox):
        mask = torch.ones_like(bbox[..., 0], dtype=torch.bool)
        return self.model({'input': spectrum, 'bbox': bbox, 'bbox_mask': mask})['pose']


def main():
    import onnx
    import onnxruntime as ort
    import tempfile

    parser = argparse.ArgumentParser(description="Export a train.py checkpoint and check ONNX Runtime parity.")
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = checkpoint['segmented_config']
    architecture = checkpoint['segmented_model_config']
    name = cfg['model']['name']
    model = build_model(name, **architecture)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    dynamic_axes = None
    replacements = nullcontext()
    if name == 'P4Transformer':
        from models.P4Transformer import pointnet2_utils
        wrapper = ExportModel(model)
        inputs = ['points', 'mask']
        def sample(batch):
            shape = (batch, cfg['data']['T'], cfg['data']['person_max_points'])
            points = torch.randn(*shape, 3 + architecture['feat_dim'])
            points[..., 0] += 2
            mask = torch.rand(shape) > 0.15
            return points.masked_fill(~mask[..., None], 0), mask
        cases = [sample(1), sample(3)]
        dynamic_axes = {key: {0: 'batch'} for key in [*inputs, 'pose']}
        replacements = patch.multiple(pointnet2_utils, furthest_point_sample=fps,
                                      gather_operation=gather, grouping_operation=gather,
                                      ball_query=ball_query)
    elif name == 'ResNet3D':
        wrapper = SpectrumPose(model)
        inputs = ['spectrum', 'bbox']
        spectrum = torch.rand(1, cfg['data']['T'], architecture['inchannels'], *cfg['data']['cube_size'])
        cases = [(spectrum, torch.tensor(box).reshape(1, 1, 1, 6)) for box in
                 ([1., -1., -1., 3., 1., 1.], [2., -0.4, -0.8, 3.2, 0.5, 0.9])]
    else:
        raise ValueError(f'Unsupported model {name}')
    wrapper.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp, replacements, torch.inference_mode():
        graph = Path(tmp) / 'model.onnx'
        torch.onnx.export(wrapper, cases[0], str(graph), opset_version=20, dynamo=False,
                          input_names=inputs, output_names=['pose'], dynamic_axes=dynamic_axes)
        onnx.checker.check_model(str(graph))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(graph), options, providers=['CPUExecutionProvider'])
        for values in cases:
            expected = wrapper(*values).numpy()
            actual, = session.run(['pose'], dict(zip(inputs, [v.numpy() for v in values])))
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, equal_nan=False)
        graph.replace(args.output)
    print(f'Validated {name}: {args.output}')


if __name__ == '__main__':
    main()
