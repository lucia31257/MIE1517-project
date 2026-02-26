"""
compare_models.py
-----------------
Runs the original SuperPoint and the Sobel-augmented variant on the same
image and produces a side-by-side visualisation.

Usage:
    python compare_models.py --image your_image.jpg
    python compare_models.py --image your_image.jpg --weights_original superpoint_v1.pth
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from collections import OrderedDict
from types import SimpleNamespace


# ============================================================
# Helpers (copy of utilities from superpoint.py)
# ============================================================

def sample_descriptors(keypoints, descriptors, s: int = 8):
    b, c, h, w = descriptors.shape
    keypoints = (keypoints + 0.5) / (keypoints.new_tensor([w, h]) * s)
    keypoints = keypoints * 2 - 1
    descriptors = torch.nn.functional.grid_sample(
        descriptors, keypoints.view(b, 1, -1, 2),
        mode="bilinear", align_corners=False
    )
    descriptors = torch.nn.functional.normalize(
        descriptors.reshape(b, c, -1), p=2, dim=1
    )
    return descriptors


def batched_nms(scores, nms_radius: int):
    assert nms_radius >= 0
    def max_pool(x):
        return torch.nn.functional.max_pool2d(
            x, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius
        )
    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)


def select_top_k_keypoints(keypoints, scores, k):
    if k >= len(keypoints):
        return keypoints, scores
    scores, indices = torch.topk(scores, k, dim=0, sorted=True)
    return keypoints[indices], scores


# ============================================================
# VGGBlock
# ============================================================

class VGGBlock(nn.Sequential):
    def __init__(self, c_in, c_out, kernel_size, relu=True):
        padding = (kernel_size - 1) // 2
        conv = nn.Conv2d(c_in, c_out, kernel_size=kernel_size,
                         stride=1, padding=padding)
        activation = nn.ReLU(inplace=True) if relu else nn.Identity()
        bn = nn.BatchNorm2d(c_out, eps=0.001)
        super().__init__(OrderedDict([
            ("conv", conv),
            ("activation", activation),
            ("bn", bn),
        ]))


# ============================================================
# Original SuperPoint
# ============================================================

class SuperPoint(nn.Module):
    default_conf = {
        "nms_radius": 4,
        "max_num_keypoints": None,
        "detection_threshold": 0.005,
        "remove_borders": 4,
        "descriptor_dim": 256,
        "channels": [64, 64, 128, 128, 256],
    }

    def __init__(self, **conf):
        super().__init__()
        conf = {**self.default_conf, **conf}
        self.conf = SimpleNamespace(**conf)
        self.stride = 2 ** (len(self.conf.channels) - 2)
        channels = [1, *self.conf.channels[:-1]]

        backbone = []
        for i, c in enumerate(channels[1:], 1):
            layers = [VGGBlock(channels[i - 1], c, 3), VGGBlock(c, c, 3)]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            backbone.append(nn.Sequential(*layers))
        self.backbone = nn.Sequential(*backbone)

        c = self.conf.channels[-1]
        self.detector = nn.Sequential(
            VGGBlock(channels[-1], c, 3),
            VGGBlock(c, self.stride ** 2 + 1, 1, relu=False),
        )
        self.descriptor = nn.Sequential(
            VGGBlock(channels[-1], c, 3),
            VGGBlock(c, self.conf.descriptor_dim, 1, relu=False),
        )

    def forward(self, data):
        image = data["image"]
        if image.shape[1] == 3:
            scale = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            image = (image * scale).sum(1, keepdim=True)

        features = self.backbone(image)
        descriptors_dense = torch.nn.functional.normalize(
            self.descriptor(features), p=2, dim=1
        )

        scores = self.detector(features)
        scores = torch.nn.functional.softmax(scores, 1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, self.stride, self.stride)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * self.stride, w * self.stride)
        scores = batched_nms(scores, self.conf.nms_radius)

        if self.conf.remove_borders:
            pad = self.conf.remove_borders
            scores[:, :pad] = -1
            scores[:, :, :pad] = -1
            scores[:, -pad:] = -1
            scores[:, :, -pad:] = -1

        if b > 1:
            idxs = torch.where(scores > self.conf.detection_threshold)
            mask = idxs[0] == torch.arange(b, device=scores.device)[:, None]
        else:
            scores = scores.squeeze(0)
            idxs = torch.where(scores > self.conf.detection_threshold)

        keypoints_all = torch.stack(idxs[-2:], dim=-1).flip(1).float()
        scores_all = scores[idxs]

        keypoints, scores_out, descriptors = [], [], []
        for i in range(b):
            if b > 1:
                k = keypoints_all[mask[i]]
                s = scores_all[mask[i]]
            else:
                k = keypoints_all
                s = scores_all
            if self.conf.max_num_keypoints is not None:
                k, s = select_top_k_keypoints(k, s, self.conf.max_num_keypoints)
            d = sample_descriptors(k[None], descriptors_dense[i, None], self.stride)
            keypoints.append(k)
            scores_out.append(s)
            descriptors.append(d.squeeze(0).transpose(0, 1))

        return {"keypoints": keypoints, "keypoint_scores": scores_out,
                "descriptors": descriptors}


# ============================================================
# Sobel filter module
# ============================================================

class SobelFilter(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([
            [-1., 0., 1.],
            [-2., 0., 2.],
            [-1., 0., 1.]
        ]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([
            [-1., -2., -1.],
            [ 0.,  0.,  0.],
            [ 1.,  2.,  1.]
        ]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, image):
        edge_x = nn.functional.conv2d(image, self.sobel_x, padding=1)
        edge_y = nn.functional.conv2d(image, self.sobel_y, padding=1)
        # Normalise to [0, 1] range so magnitudes don't dominate
        edge_x = torch.clamp(edge_x / 4.0, -1., 1.)
        edge_y = torch.clamp(edge_y / 4.0, -1., 1.)
        return edge_x, edge_y


# ============================================================
# SuperPoint + Sobel variant
# ============================================================

class SuperPointSobel(SuperPoint):
    """SuperPoint with Sobel edge maps concatenated to the input."""

    def __init__(self, **conf):
        super().__init__(**conf)
        self.sobel = SobelFilter()

        # Replace the very first conv layer to accept 3 channels instead of 1
        # All other layers stay identical
        first_block = self.backbone[0]
        old_conv = first_block[0].conv
        new_conv = nn.Conv2d(
            3, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
        )
        # Copy original weights for the grayscale channel, init edge channels to zero
        with torch.no_grad():
            new_conv.weight[:, 0:1] = old_conv.weight  # grayscale channel
            nn.init.zeros_(new_conv.weight[:, 1:])      # sobel channels start at 0
            new_conv.bias = old_conv.bias
        first_block[0].conv = new_conv

    def forward(self, data):
        image = data["image"]
        if image.shape[1] == 3:
            scale = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            image = (image * scale).sum(1, keepdim=True)

        # Compute and concatenate Sobel edges
        edge_x, edge_y = self.sobel(image)
        image = torch.cat([image, edge_x, edge_y], dim=1)  # (B, 3, H, W)

        # Rest is identical to the parent forward pass
        data = {**data, "image": image}

        features = self.backbone(image)
        descriptors_dense = torch.nn.functional.normalize(
            self.descriptor(features), p=2, dim=1
        )

        scores = self.detector(features)
        scores = torch.nn.functional.softmax(scores, 1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, self.stride, self.stride)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * self.stride, w * self.stride)
        scores = batched_nms(scores, self.conf.nms_radius)

        if self.conf.remove_borders:
            pad = self.conf.remove_borders
            scores[:, :pad] = -1
            scores[:, :, :pad] = -1
            scores[:, -pad:] = -1
            scores[:, :, -pad:] = -1

        if b > 1:
            idxs = torch.where(scores > self.conf.detection_threshold)
            mask = idxs[0] == torch.arange(b, device=scores.device)[:, None]
        else:
            scores = scores.squeeze(0)
            idxs = torch.where(scores > self.conf.detection_threshold)

        keypoints_all = torch.stack(idxs[-2:], dim=-1).flip(1).float()
        scores_all = scores[idxs]

        keypoints, scores_out, descriptors = [], [], []
        for i in range(b):
            if b > 1:
                k = keypoints_all[mask[i]]
                s = scores_all[mask[i]]
            else:
                k = keypoints_all
                s = scores_all
            if self.conf.max_num_keypoints is not None:
                k, s = select_top_k_keypoints(k, s, self.conf.max_num_keypoints)
            d = sample_descriptors(k[None], descriptors_dense[i, None], self.stride)
            keypoints.append(k)
            scores_out.append(s)
            descriptors.append(d.squeeze(0).transpose(0, 1))

        return {"keypoints": keypoints, "keypoint_scores": scores_out,
                "descriptors": descriptors}


# ============================================================
# Visualisation helpers
# ============================================================

def load_image(path):
    """Load an image and return both the display version and the tensor."""
    img = Image.open(path).convert('RGB')
    img_np = np.array(img, dtype=np.float32) / 255.0
    img_tensor = torch.tensor(img_np).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    return img_np, img_tensor


def run_model(model, img_tensor, device):
    model.eval()
    with torch.no_grad():
        out = model({'image': img_tensor.to(device)})
    kp = out['keypoints'][0].cpu().numpy()
    sc = out['keypoint_scores'][0].cpu().numpy()
    return kp, sc


def plot_keypoints(ax, img, keypoints, scores, title):
    ax.imshow(img)
    sc = ax.scatter(keypoints[:, 0], keypoints[:, 1],
                    c=scores, cmap='viridis', s=6, linewidths=0)
    ax.set_title(f'{title}\n{len(keypoints)} keypoints', fontsize=11)
    ax.axis('off')
    return sc


def plot_score_histogram(ax, scores_orig, scores_sobel):
    ax.hist(scores_orig,  bins=50, alpha=0.6, color='steelblue', label='Original')
    ax.hist(scores_sobel, bins=50, alpha=0.6, color='tomato',    label='Sobel')
    ax.set_xlabel('Keypoint score')
    ax.set_ylabel('Count')
    ax.set_title('Score distribution')
    ax.legend()


def plot_sobel_maps(ax_x, ax_y, img_tensor, sobel: SobelFilter):
    """Show the raw Sobel edge maps for reference."""
    with torch.no_grad():
        gray = img_tensor.mean(dim=1, keepdim=True)
        ex, ey = sobel(gray)
    ex = ex.squeeze().cpu().numpy()
    ey = ey.squeeze().cpu().numpy()
    ax_x.imshow(ex, cmap='RdBu', vmin=-1, vmax=1)
    ax_x.set_title('Sobel X', fontsize=10)
    ax_x.axis('off')
    ax_y.imshow(ey, cmap='RdBu', vmin=-1, vmax=1)
    ax_y.set_title('Sobel Y', fontsize=10)
    ax_y.axis('off')


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--weights_original', default=None,
                        help='Path to pretrained SuperPoint weights (.pth)')
    parser.add_argument('--max_keypoints', type=int, default=500)
    parser.add_argument('--threshold', type=float, default=0.005)
    parser.add_argument('--output', default='comparison.png')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # --- Load image ---
    img_np, img_tensor = load_image(args.image)
    print(f'Image shape: {img_tensor.shape}')

    # --- Build models ---
    conf = dict(max_num_keypoints=args.max_keypoints,
                detection_threshold=args.threshold)

    model_orig  = SuperPoint(**conf).to(device)
    model_sobel = SuperPointSobel(**conf).to(device)

    if args.weights_original:
        state = torch.load(args.weights_original, map_location=device)
        model_orig.load_state_dict(state)
        print('Loaded pretrained weights into original model.')
        # NOTE: Sobel model intentionally uses random weights for a fair
        # from-scratch comparison. To warm-start it, you could call
        # model_sobel.load_state_dict(state, strict=False) instead.

    # --- Run inference ---
    kp_orig,  sc_orig  = run_model(model_orig,  img_tensor, device)
    kp_sobel, sc_sobel = run_model(model_sobel, img_tensor, device)

    print(f'Original  → {len(kp_orig):4d} keypoints  '
          f'| mean score {sc_orig.mean():.4f}')
    print(f'Sobel     → {len(kp_sobel):4d} keypoints  '
          f'| mean score {sc_sobel.mean():.4f}')

    # --- Plot ---
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.25)

    ax_orig  = fig.add_subplot(gs[0, :2])
    ax_sobel = fig.add_subplot(gs[0, 2:])
    ax_hist  = fig.add_subplot(gs[1, :2])
    ax_sx    = fig.add_subplot(gs[1, 2])
    ax_sy    = fig.add_subplot(gs[1, 3])

    sc1 = plot_keypoints(ax_orig,  img_np, kp_orig,  sc_orig,  'Original SuperPoint')
    sc2 = plot_keypoints(ax_sobel, img_np, kp_sobel, sc_sobel, 'SuperPoint + Sobel')
    plt.colorbar(sc1, ax=ax_orig,  label='score', fraction=0.03)
    plt.colorbar(sc2, ax=ax_sobel, label='score', fraction=0.03)

    plot_score_histogram(ax_hist, sc_orig, sc_sobel)
    plot_sobel_maps(ax_sx, ax_sy, img_tensor, SobelFilter())

    fig.suptitle('SuperPoint: Original vs Sobel-augmented', fontsize=14, y=1.01)
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f'Saved comparison to {args.output}')
    plt.show()


if __name__ == '__main__':
    main()