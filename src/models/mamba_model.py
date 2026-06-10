import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveScanFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, u, delta, A, B_in, C, D):
        B_batch, L, Di = u.shape
        Ds = A.shape[-1]
        dtype = u.dtype

        deltaA = torch.exp(delta.unsqueeze(-1) * A)
        deltaB = delta.unsqueeze(-1) * B_in.unsqueeze(2)

        h = torch.zeros(B_batch, Di, Ds, device=u.device, dtype=dtype)
        hs = torch.zeros(B_batch, L, Di, Ds, device=u.device, dtype=dtype)
        ys = []

        for t in range(L):
            h = deltaA[:, t] * h + deltaB[:, t] * u[:, t].unsqueeze(-1)
            hs[:, t] = h
            ys.append((h * C[:, t].unsqueeze(1)).sum(dim=-1))

        y = torch.stack(ys, dim=1)
        y_out = y + D.unsqueeze(0).unsqueeze(0) * u

        ctx.save_for_backward(u, delta, A, B_in, C, D, deltaA, hs)
        return y_out

    @staticmethod
    def backward(ctx, grad_y):
        u, delta, A, B_in, C, D, deltaA, hs = ctx.saved_tensors
        B_batch, L, Di = u.shape
        Ds = A.shape[-1]

        grad_u = torch.zeros_like(u)
        grad_delta = torch.zeros_like(delta)
        grad_A = torch.zeros_like(A)
        grad_B = torch.zeros_like(B_in)
        grad_C = torch.zeros_like(C)
        grad_D = (grad_y * u).sum(dim=(0, 1))

        grad_h = torch.zeros(B_batch, Di, Ds, device=u.device, dtype=u.dtype)
        for t in range(L - 1, -1, -1):
            g_y = grad_y[:, t]
            h_t = hs[:, t]
            a_t = deltaA[:, t]

            grad_h_in = g_y.unsqueeze(-1) * C[:, t].unsqueeze(1)
            grad_h = grad_h_in + a_t * grad_h

            grad_C[:, t] = (g_y.unsqueeze(-1) * h_t).sum(dim=1)

            grad_a_t = grad_h * (hs[:, t - 1] if t > 0 else torch.zeros_like(h_t))
            grad_b_t = grad_h

            grad_dt_A = grad_a_t * a_t
            grad_A = grad_A + (delta[:, t].unsqueeze(-1) * grad_dt_A).sum(dim=0)
            grad_delta_a = (grad_dt_A * A).sum(dim=-1)
            grad_delta_b = (grad_b_t * B_in[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)).sum(dim=-1)
            grad_delta[:, t] = grad_delta_a + grad_delta_b

            grad_u[:, t] = (grad_b_t * (delta[:, t].unsqueeze(-1) * B_in[:, t].unsqueeze(1))).sum(dim=-1)
            grad_u[:, t] = grad_u[:, t] + g_y * D

            grad_B[:, t] = (grad_b_t * delta[:, t].unsqueeze(-1) * u[:, t].unsqueeze(-1)).sum(dim=1)

        return grad_u, grad_delta, grad_A, grad_B, grad_C, grad_D


selective_scan = SelectiveScanFn.apply


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank='auto'):
        super().__init__()
        d_inner = d_model * expand
        self.d_state = d_state

        if dt_rank == 'auto':
            dt_rank = math.ceil(d_inner / 16)
        self.dt_rank = dt_rank

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, d_conv,
            padding=d_conv - 1,
            groups=d_inner,
        )

        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state)
        self.dt_proj = nn.Linear(dt_rank, d_inner)

        dt_init_std = dt_rank ** -0.5 * 0.1
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        )
        self.dt_proj.bias.data = torch.log(torch.exp(dt) - 1)

        self.A_log = nn.Parameter(torch.randn(d_inner, d_state))
        self.D = nn.Parameter(torch.randn(d_inner))

        self.out_proj = nn.Linear(d_inner, d_model)

    def forward(self, x):
        residual = x
        x = self.norm(x)

        x_proj = self.in_proj(x)
        x_in, z = x_proj.chunk(2, dim=-1)

        x_conv = x_in.transpose(1, 2)
        orig_len = x_conv.shape[-1]
        x_conv = self.conv1d(x_conv)
        x_conv = x_conv[..., :orig_len]
        x_act = F.silu(x_conv).transpose(1, 2)

        x_params = self.x_proj(x_act)
        delta, B, C_ssm = torch.split(
            x_params, [self.dt_rank, self.d_state, self.d_state], dim=-1,
        )
        delta = F.softplus(self.dt_proj(delta))
        A = -torch.exp(self.A_log)

        y = selective_scan(x_act, delta, A, B, C_ssm, self.D)

        y = y * F.silu(z)
        return self.out_proj(y) + residual


class ChannelAttention(nn.Module):
    def __init__(self, n_channels=32, reduction=4):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(n_channels, n_channels // reduction),
            nn.ReLU(),
            nn.Linear(n_channels // reduction, n_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.gap(x).squeeze(-1).squeeze(-1)
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w


class EEGMambaClassifier(nn.Module):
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
    ):
        super().__init__()
        self.input_dim = n_channels * n_freqs
        self.d_model = d_model
        self.use_channel_attn = use_channel_attn

        if use_channel_attn:
            self.channel_attn = ChannelAttention(n_channels)

        self.input_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, d_model),
        )
        self.mamba_blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand, dt_rank)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes),
        )

    def forward(self, x):
        B, C, F, T = x.shape
        x = (x + 1e-8).log()
        eps = x.mean(dim=(1, 2, 3), keepdim=True)
        s = x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        x = (x - eps) / s
        if self.use_channel_attn:
            x = self.channel_attn(x)
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F)
        x = self.input_proj(x)
        for block in self.mamba_blocks:
            x = block(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.classifier(x)

    def log_normalize(self, spec):
        x = (spec + 1e-8).log()
        eps = x.mean(dim=(1, 2, 3), keepdim=True)
        s = x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        return (x - eps) / s


class EEGMambaForPretrain(nn.Module):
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
        dropout=0.3,
        use_channel_attn=False,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_freqs = n_freqs
        self.input_dim = n_channels * n_freqs
        self.d_model = d_model

        if use_channel_attn:
            self.channel_attn = ChannelAttention(n_channels)
        else:
            self.channel_attn = None

        self.input_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, d_model),
        )
        self.mamba_blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand, dt_rank)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.reconstruction_head = nn.Linear(d_model, self.input_dim)

    def log_normalize(self, spec):
        x = (spec + 1e-8).log()
        eps = x.mean(dim=(1, 2, 3), keepdim=True)
        s = x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        return (x - eps) / s

    def encode(self, spec):
        B, C, F, T = spec.shape
        x = self.log_normalize(spec)
        if self.channel_attn is not None:
            x = self.channel_attn(x)
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F)
        x = self.input_proj(x)
        for block in self.mamba_blocks:
            x = block(x)
        x = self.norm(x)
        return x

    def reconstruct(self, spec):
        h = self.encode(spec)
        return self.reconstruction_head(h)

    def forward(self, spec):
        return self.reconstruct(spec)



