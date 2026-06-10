import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class StateMatrix(nn.Module):
    def __init__(self, d_model, n_states=4, temperature=1.0, hard=False,
                 per_timestep=True, proj_dim=0):
        super().__init__()
        self.d_model = d_model
        self.n_states = n_states
        self.temperature = temperature
        self.hard = hard
        self.per_timestep = per_timestep
        self.proj_dim = proj_dim

        if proj_dim > 0:
            self.proj = nn.Linear(d_model, proj_dim)
            self.prototypes = nn.Parameter(torch.randn(n_states, proj_dim))
        else:
            self.proj = None
            self.prototypes = nn.Parameter(torch.randn(n_states, d_model))

        self._init_prototypes()

    def _init_prototypes(self):
        nn.init.normal_(self.prototypes, mean=0, std=0.02)

    def assign(self, h):
        B, T, D = h.shape
        z = self.proj(h) if self.proj is not None else h
        norm_z = F.normalize(z, dim=-1)
        norm_p = F.normalize(self.prototypes, dim=-1)

        scores = torch.matmul(norm_z, norm_p.transpose(0, 1))

        if self.per_timestep:
            if self.hard:
                weights = F.gumbel_softmax(scores, tau=self.temperature, hard=True, dim=-1)
            else:
                weights = F.softmax(scores / self.temperature, dim=-1)
        else:
            scores_pooled = scores.mean(dim=1)
            if self.hard:
                weights = F.gumbel_softmax(scores_pooled, tau=self.temperature, hard=True, dim=-1)
            else:
                weights = F.softmax(scores_pooled / self.temperature, dim=-1)

        return weights, scores

    def get_regularization_loss(self, weights, scores):
        reg_loss = 0.0

        proto_norm = F.normalize(self.prototypes, dim=-1)
        sim = proto_norm @ proto_norm.transpose(0, 1)
        mask = 1 - torch.eye(self.n_states, device=sim.device)
        diversity = (sim * mask).pow(2).sum() / (self.n_states * (self.n_states - 1))

        prob = weights.clamp(min=1e-8)
        entropy = -(prob * prob.log()).sum(dim=-1).mean()

        if self.per_timestep:
            load = weights.mean(dim=1)
        else:
            load = weights
        load_balanced = load.mean(dim=0).clamp(min=1e-8)
        load_entropy = -(load_balanced * load_balanced.log()).sum()

        return {
            'diversity': diversity,
            'entropy': entropy,
            'load_entropy': load_entropy,
            'reg_loss': reg_loss,
        }


class EEGMambaStateClassifier(nn.Module):
    def __init__(
        self,
        n_channels=62,
        n_freqs=129,
        d_model=256,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank='auto',
        n_layers=4,
        n_classes=3,
        dropout=0.3,
        use_channel_attn=False,
        n_states=4,
        temperature=1.0,
        hard=False,
        per_timestep=True,
        proj_dim=0,
        shared_hidden=128,
    ):
        super().__init__()
        self.input_dim = n_channels * n_freqs
        self.d_model = d_model
        self.n_states = n_states
        self.use_channel_attn = use_channel_attn

        if use_channel_attn:
            from .mamba_model import ChannelAttention
            self.channel_attn = ChannelAttention(n_channels)

        self.input_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, d_model),
        )

        from .mamba_model import MambaBlock
        self.mamba_blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand, dt_rank)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.state_matrix = StateMatrix(
            d_model=d_model,
            n_states=n_states,
            temperature=temperature,
            hard=hard,
            per_timestep=per_timestep,
            proj_dim=proj_dim,
        )

        self.fc_shared = nn.Sequential(
            nn.Linear(d_model, shared_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fc_heads = nn.ModuleList([
            nn.Linear(shared_hidden, n_classes) for _ in range(n_states)
        ])

    def log_normalize(self, spec):
        x = (spec + 1e-8).log()
        eps = x.mean(dim=(1, 2, 3), keepdim=True)
        s = x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        return (x - eps) / s

    def encode(self, spec):
        B, C, F, T = spec.shape
        x = self.log_normalize(spec)
        if self.use_channel_attn:
            x = self.channel_attn(x)
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F)
        x = self.input_proj(x)
        for block in self.mamba_blocks:
            x = block(x)
        x = self.norm(x)
        return x

    def forward(self, x, return_state_stats=False):
        h = self.encode(x)
        B, T, D = h.shape

        weights, scores = self.state_matrix.assign(h)

        shared = self.fc_shared(h)

        if self.state_matrix.per_timestep:
            weighted_logits = 0
            for k in range(self.n_states):
                logits_k = self.fc_heads[k](shared)
                weighted_logits += weights[:, :, k:k+1] * logits_k
            logits = weighted_logits.mean(dim=1)
        else:
            shared_pooled = shared.mean(dim=1)
            weighted_logits = 0
            for k in range(self.n_states):
                logits_k = self.fc_heads[k](shared_pooled)
                weighted_logits += weights[:, k:k+1] * logits_k
            logits = weighted_logits

        if return_state_stats:
            reg_info = self.state_matrix.get_regularization_loss(weights, scores)
            return logits, weights, reg_info

        return logits
