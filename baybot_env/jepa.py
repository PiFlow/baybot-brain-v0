"""Action-conditioned JEPA world model components for Baybot.

This module is intentionally compact enough for experimentation while keeping
the core ingredients explicit: a ViT-S/16 style encoder, a transformer
predictor, VICReg regularization, and an EMA target encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class VICRegLoss(nn.Module):
    """VICReg loss for predicted and target latent embeddings."""

    def __init__(
        self,
        inv_coeff: float = 25.0,
        var_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.inv_coeff = inv_coeff
        self.var_coeff = var_coeff
        self.cov_coeff = cov_coeff
        self.eps = eps

    def forward(self, z_pred: Tensor, z_target: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Return total loss and detached component metrics."""

        if z_pred.shape != z_target.shape:
            raise ValueError(f"Embedding shapes must match, got {z_pred.shape} and {z_target.shape}.")
        if z_pred.ndim != 2:
            raise ValueError(f"Expected flattened embeddings with shape (batch, dim), got {z_pred.shape}.")

        inv_loss = F.mse_loss(z_pred, z_target)
        var_loss = 0.5 * (_variance_loss(z_pred, self.eps) + _variance_loss(z_target, self.eps))
        cov_loss = 0.5 * (_covariance_loss(z_pred) + _covariance_loss(z_target))

        total = self.inv_coeff * inv_loss + self.var_coeff * var_loss + self.cov_coeff * cov_loss
        metrics = {
            "loss": total.detach(),
            "inv_loss": inv_loss.detach(),
            "var_loss": var_loss.detach(),
            "cov_loss": cov_loss.detach(),
        }
        return total, metrics


def _variance_loss(z: Tensor, eps: float) -> Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(1.0 - std))


def _covariance_loss(z: Tensor) -> Tensor:
    batch_size, dim = z.shape
    if batch_size <= 1:
        return z.new_zeros(())

    z = z - z.mean(dim=0)
    cov = (z.T @ z) / (batch_size - 1)
    off_diag = cov.flatten()[:-1].view(dim - 1, dim + 1)[:, 1:].flatten()
    return off_diag.pow(2).sum() / dim


class ViTS16Encoder(nn.Module):
    """Small ViT encoder using 16x16 patches and a 384-dim latent."""

    def __init__(
        self,
        image_channels: int = 1,
        latent_dim: int = 384,
        patch_size: int = 16,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_patches: int = 256,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.latent_dim = latent_dim
        self.max_patches = max_patches

        self.patch_embed = nn.Conv2d(
            image_channels,
            latent_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, latent_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches + 1, latent_dim))
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=int(latent_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(latent_dim)
        self._init_weights()

    def forward(self, images: Tensor) -> Tensor:
        """Encode images into one latent vector per image."""

        images = _normalize_images(images)
        images = _pad_to_patch_size(images, self.patch_size)
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)

        if patches.shape[1] > self.max_patches:
            raise ValueError(
                f"Input creates {patches.shape[1]} patches, but max_patches is {self.max_patches}."
            )

        cls = self.cls_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat([cls, patches], dim=1)
        tokens = tokens + self.pos_embed[:, : tokens.shape[1]]
        tokens = self.dropout(tokens)
        tokens = self.blocks(tokens)
        tokens = self.norm(tokens)
        return tokens[:, 0]

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


class ActionTransformerPredictor(nn.Module):
    """Predict next latent state from current latent state and action vector."""

    def __init__(
        self,
        latent_dim: int = 384,
        action_dim: int = 4,
        depth: int = 3,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.action_projection = nn.Sequential(
            nn.Linear(action_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.state_type = nn.Parameter(torch.zeros(1, 1, latent_dim))
        self.action_type = nn.Parameter(torch.zeros(1, 1, latent_dim))

        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=int(latent_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(latent_dim)
        self.head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        nn.init.trunc_normal_(self.state_type, std=0.02)
        nn.init.trunc_normal_(self.action_type, std=0.02)

    def forward(self, latent_state: Tensor, action_vector: Tensor) -> Tensor:
        if latent_state.ndim != 2:
            raise ValueError(f"Expected latent_state shape (batch, dim), got {latent_state.shape}.")
        if action_vector.ndim != 2:
            raise ValueError(f"Expected action_vector shape (batch, action_dim), got {action_vector.shape}.")

        state_token = latent_state.unsqueeze(1) + self.state_type
        action_token = self.action_projection(action_vector).unsqueeze(1) + self.action_type
        tokens = torch.cat([state_token, action_token], dim=1)
        tokens = self.norm(self.blocks(tokens))
        return self.head(tokens[:, 0])


class ActionConditionedJEPA(nn.Module):
    """Baybot JEPA with online encoder, EMA target encoder, and action predictor."""

    def __init__(
        self,
        latent_dim: int = 384,
        action_dim: int = 4,
        image_channels: int = 1,
        encoder_depth: int = 12,
        predictor_depth: int = 3,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.encoder_q = ViTS16Encoder(
            image_channels=image_channels,
            latent_dim=latent_dim,
            depth=encoder_depth,
        )
        self.encoder_k = ViTS16Encoder(
            image_channels=image_channels,
            latent_dim=latent_dim,
            depth=encoder_depth,
        )
        self.predictor = ActionTransformerPredictor(
            latent_dim=latent_dim,
            action_dim=action_dim,
            depth=predictor_depth,
        )
        self.reset_target_encoder()

    def forward(self, context_images: Tensor, actions: Tensor) -> Tensor:
        z_context = self.encoder_q(context_images)
        action_vectors = self.actions_to_vectors(actions)
        return self.predictor(z_context, action_vectors)

    @torch.no_grad()
    def encode_target(self, target_images: Tensor) -> Tensor:
        return self.encoder_k(target_images)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.99) -> None:
        if not 0.0 <= momentum <= 1.0:
            raise ValueError("EMA momentum must be between 0 and 1.")
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.mul_(momentum).add_(param_q.data, alpha=1.0 - momentum)

    @torch.no_grad()
    def reset_target_encoder(self) -> None:
        self.encoder_k.load_state_dict(self.encoder_q.state_dict())
        for param in self.encoder_k.parameters():
            param.requires_grad = False

    def actions_to_vectors(self, actions: Tensor) -> Tensor:
        if actions.ndim == 1:
            return F.one_hot(actions.long(), num_classes=self.action_dim).float()
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected action vectors with last dimension {self.action_dim}, got {actions.shape}.")
        return actions.float()


@dataclass(frozen=True)
class CEMConfig:
    horizon: int = 12
    num_samples: int = 500
    elite_fraction: float = 0.1
    iterations: int = 4
    temperature: float = 1.0
    action_low: float = -1.0
    action_high: float = 1.0


@torch.no_grad()
def plan_action_cem(
    model: ActionConditionedJEPA,
    current_image: Tensor,
    goal_image: Tensor,
    config: CEMConfig | None = None,
    device: torch.device | str | None = None,
) -> tuple[int, Tensor]:
    """Choose the first discrete action using latent-space CEM planning."""

    cfg = config or CEMConfig()
    if cfg.horizon <= 0 or cfg.num_samples <= 0:
        raise ValueError("CEM horizon and num_samples must be positive.")

    model_device = device or next(model.parameters()).device
    model.eval()
    current_image = current_image.to(model_device)
    goal_image = goal_image.to(model_device)

    current_latent = model.encoder_q(_ensure_batch(current_image))
    goal_latent = model.encoder_q(_ensure_batch(goal_image))
    logits = torch.zeros(cfg.horizon, model.action_dim, device=model_device)
    elite_count = max(1, int(cfg.num_samples * cfg.elite_fraction))
    best_sequence = torch.zeros(cfg.horizon, dtype=torch.long, device=model_device)

    for _ in range(cfg.iterations):
        probs = torch.softmax(logits / cfg.temperature, dim=-1)
        sequences = torch.stack(
            [torch.multinomial(probs[t], cfg.num_samples, replacement=True) for t in range(cfg.horizon)],
            dim=1,
        )

        latent = current_latent.repeat(cfg.num_samples, 1)
        for t in range(cfg.horizon):
            action_vectors = model.actions_to_vectors(sequences[:, t]).to(model_device)
            latent = model.predictor(latent, action_vectors)

        scores = torch.cdist(latent, goal_latent).squeeze(1)
        elite_idx = scores.topk(elite_count, largest=False).indices
        elites = sequences[elite_idx]
        best_sequence = sequences[scores.argmin()]

        logits.fill_(-4.0)
        for t in range(cfg.horizon):
            counts = torch.bincount(elites[:, t], minlength=model.action_dim).float()
            logits[t] = torch.log(counts + 1.0)

    return int(best_sequence[0].item()), best_sequence.cpu()


@torch.no_grad()
def plan_continuous_action_cem(
    model: ActionConditionedJEPA,
    current_image: Tensor,
    goal_image: Tensor,
    config: CEMConfig | None = None,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Choose the first continuous wheel-speed action using latent-space CEM."""

    cfg = config or CEMConfig()
    if cfg.horizon <= 0 or cfg.num_samples <= 0:
        raise ValueError("CEM horizon and num_samples must be positive.")

    model_device = device or next(model.parameters()).device
    model.eval()
    current_image = current_image.to(model_device)
    goal_image = goal_image.to(model_device)

    current_latent = model.encoder_q(_ensure_batch(current_image))
    goal_latent = model.encoder_q(_ensure_batch(goal_image))
    elite_count = max(1, int(cfg.num_samples * cfg.elite_fraction))

    mean = torch.zeros(cfg.horizon, model.action_dim, device=model_device)
    std = torch.ones_like(mean) * ((cfg.action_high - cfg.action_low) / 2.0)
    best_sequence = torch.zeros_like(mean)

    for _ in range(cfg.iterations):
        noise = torch.randn(cfg.num_samples, cfg.horizon, model.action_dim, device=model_device)
        sequences = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(cfg.action_low, cfg.action_high)

        latent = current_latent.repeat(cfg.num_samples, 1)
        for t in range(cfg.horizon):
            latent = model.predictor(latent, sequences[:, t])

        scores = torch.cdist(latent, goal_latent).squeeze(1)
        elite_idx = scores.topk(elite_count, largest=False).indices
        elites = sequences[elite_idx]
        best_sequence = sequences[scores.argmin()]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0, unbiased=False).clamp_min(0.05)

    return best_sequence[0].cpu(), best_sequence.cpu()


def collect_trainable_parameters(model: ActionConditionedJEPA) -> Iterable[nn.Parameter]:
    """Return parameters optimized during JEPA training."""

    return list(model.encoder_q.parameters()) + list(model.predictor.parameters())


def _normalize_images(images: Tensor) -> Tensor:
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.ndim != 4:
        raise ValueError(f"Expected image tensor with shape (batch, H, W, C) or (batch, C, H, W), got {images.shape}.")
    if images.shape[1] not in (1, 3, 4):
        images = images.permute(0, 3, 1, 2)
    images = images.float()
    if images.max() > 2.0:
        images = images / 255.0
    return images


def _pad_to_patch_size(images: Tensor, patch_size: int) -> Tensor:
    _, _, height, width = images.shape
    pad_h = (patch_size - height % patch_size) % patch_size
    pad_w = (patch_size - width % patch_size) % patch_size
    if pad_h == 0 and pad_w == 0:
        return images
    return F.pad(images, (0, pad_w, 0, pad_h), mode="replicate")


def _ensure_batch(image: Tensor) -> Tensor:
    if image.ndim == 3:
        return image.unsqueeze(0)
    return image
