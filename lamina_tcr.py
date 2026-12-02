"""Core LAMINA-TCR architecture, tokenization, Smooth-AP loss, and scoring.

Implements the multi-track length-normalized bilinear motif interaction model described in the LAMINA-TCR manuscript.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

AA_TO_ID = {aa: i + 4 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWYOU")}


def strip_cf(seq: str) -> str:
    """Remove conserved flanking C and F only when both are present."""
    seq = str(seq).strip().upper()
    if seq.startswith("C") and seq.endswith("F"):
        seq = seq[1:-1]
    if not seq:
        raise ValueError("CDR3 sequence became empty after strip-cf")
    return seq


def encode(sequences: list[str], width: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Right-pad amino-acid sequences with 0 (PAD); unknown residues map to 3."""
    out = np.zeros((len(sequences), width), dtype=np.int64)
    for i, seq in enumerate(sequences):
        if not isinstance(seq, str) or not seq or len(seq) > width:
            raise ValueError(f"Invalid or overlong sequence at row {i}: {seq!r} (max width {width})")
        out[i, : len(seq)] = [AA_TO_ID.get(ch, 3) for ch in seq]
    return torch.from_numpy(out).to(device)


class Lamina(nn.Module):
    """Multi-track latent motif interaction model for single- or paired-chain TCR recognition."""

    def __init__(
        self,
        max_position: int,
        motifs: int = 4,
        kernel_size: int = 16,
        embedding_size: int = 256,
        motif_features: int = 32,
        separate_alpha: bool = False,
    ) -> None:
        super().__init__()
        self.motifs = motifs
        self.kernel_size = kernel_size
        self.motif_features = motif_features
        self.separate_alpha = separate_alpha

        self.token_embedding = nn.Embedding(26, embedding_size)
        self.position_embedding = nn.Embedding(max_position, embedding_size)

        def make_bank() -> nn.ModuleList:
            return nn.ModuleList(
                nn.Conv1d(embedding_size, motifs * motif_features, k, bias=False)
                for k in range(1, kernel_size + 1)
            )

        self.tcr_convs = make_bank()
        self.peptide_convs = make_bank()
        self.hla_convs = make_bank()
        if separate_alpha:
            self.alpha_convs = make_bank()

        pairs = ("tcr_pep", "pep_hla", "tcr_hla")
        if separate_alpha:
            pairs += ("alpha_pep", "alpha_hla", "alpha_tcr")
        n_groups = motifs * kernel_size
        self.pair_weights = nn.ParameterDict(
            {name: nn.Parameter(torch.ones(n_groups, n_groups)) for name in pairs}
        )
        self.bias = nn.Parameter(torch.zeros(()))

    def encode_track(self, ids: torch.Tensor, convs: nn.ModuleList) -> tuple[torch.Tensor, torch.Tensor]:
        """Project a padded token batch into position-summed motif banks and valid-window counts.

        Algebraically projects the small 26-token vocabulary through each motif filter before
        applying Conv1d to one-hot indicators, matching the exact manuscript training path.
        """
        batch_size, width = ids.shape
        dtype = (
            torch.get_autocast_dtype("cuda")
            if ids.is_cuda and torch.is_autocast_enabled("cuda")
            else self.token_embedding.weight.dtype
        )
        onehot = F.one_hot(ids, 32).to(dtype).transpose(1, 2).contiguous()
        tokens = F.pad(self.token_embedding.weight, (0, 0, 0, 6))
        positions = self.position_embedding.weight[:width].T[None]

        groups = []
        valid_counts = torch.zeros(batch_size, dtype=torch.long, device=ids.device)
        for k, conv in enumerate(convs, start=1):
            if k > width:
                groups.append(
                    torch.zeros(batch_size, self.motifs, self.motif_features, dtype=torch.float32, device=ids.device)
                )
                continue
            weights = torch.einsum("oek,ve->ovk", conv.weight, tokens)
            feat = F.conv1d(onehot, weights) + F.conv1d(positions, conv.weight)
            feat = feat.transpose(1, 2).reshape(batch_size, -1, self.motifs, self.motif_features)
            mask = ids.ne(0).unfold(1, k, 1).all(dim=-1)
            groups.append((feat * mask[:, :, None, None]).sum(dim=1, dtype=torch.float32))
            valid_counts += mask.sum(dim=1) * self.motifs

        return torch.cat(groups, dim=1), valid_counts

    def forward(
        self,
        beta: torch.Tensor,
        peptide: torch.Tensor,
        hla: torch.Tensor,
        alpha: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute raw recognition logits.

        For paired-chain checkpoints (separate_alpha=True), passing alpha=None evaluates
        only the three beta-side branches plus bias, which is algebraically identical to
        passing an all-padding alpha tensor.
        """
        b = self.encode_track(beta, self.tcr_convs)
        p = self.encode_track(peptide, self.peptide_convs)
        unique_hla, inverse = torch.unique(hla, dim=0, return_inverse=True)
        h_u = self.encode_track(unique_hla, self.hla_convs)
        h = (h_u[0][inverse], h_u[1][inverse])
        a = self.encode_track(alpha, self.alpha_convs) if (self.separate_alpha and alpha is not None) else None

        with torch.autocast(device_type=beta.device.type, enabled=False):
            def branch(left, right, weight):
                return (
                    torch.matmul(left[0].float().transpose(1, 2), weight.float())
                    * right[0].float().transpose(1, 2)
                ).sum(dim=(1, 2)) / (left[1] * right[1]).clamp_min(1)

            scores = [
                branch(b, p, self.pair_weights["tcr_pep"]),
                branch(p, h, self.pair_weights["pep_hla"]),
                branch(b, h, self.pair_weights["tcr_hla"]),
            ]
            if a is not None:
                scores += [
                    branch(a, p, self.pair_weights["alpha_pep"]),
                    branch(a, h, self.pair_weights["alpha_hla"]),
                    branch(a, b, self.pair_weights["alpha_tcr"]),
                ]
            return torch.stack(scores, dim=1).sum(dim=1) + self.bias.float()


class LaminaEnsemble(nn.Module):
    """Minimal ensemble wrapper holding M independent Lamina checkpoints as one module."""

    def __init__(self, models: list[Lamina]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(
        self,
        beta: torch.Tensor,
        peptide: torch.Tensor,
        hla: torch.Tensor,
        alpha: torch.Tensor | None = None,
        return_members: bool = False,
    ) -> torch.Tensor:
        logits = torch.stack([m(beta, peptide, hla, alpha=alpha) for m in self.models], dim=0)
        return logits if return_members else logits.mean(dim=0)


def smooth_ap(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.3,
    negative_weight: float = 5.0,
) -> torch.Tensor:
    """Smooth-AP ranking loss used alongside binary cross-entropy during training."""
    pos = labels == 1
    scores = logits.float()
    diff = torch.sigmoid((scores[None, :] - scores[pos, None]) / temperature)
    pos_idx = pos.nonzero(as_tuple=False).flatten()
    diff = diff.masked_fill(torch.arange(len(scores), device=scores.device)[None, :] == pos_idx[:, None], 0.0)
    pos_rank = 1.0 + diff[:, pos].sum(dim=1)
    neg_rank = diff[:, ~pos].sum(dim=1)
    return 1.0 - (pos_rank / (pos_rank + negative_weight * neg_rank)).mean()


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[Lamina | LaminaEnsemble, dict[str, int], dict]:
    """Load any saved LAMINA-TCR single or ensemble checkpoint and return (model, widths_by_track, checkpoint_dict)."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    state = ckpt["model"]
    n_models = ckpt.get("n_models")

    if n_models is not None:
        separate_alpha = "models.0.alpha_convs.0.weight" in state
        members = [
            Lamina(
                max_position=int(ckpt["max_position"]),
                motifs=int(cfg["motifs"]),
                kernel_size=int(cfg["kernel_size"]),
                embedding_size=int(cfg["embedding_size"]),
                motif_features=int(cfg["motif_features"]),
                separate_alpha=separate_alpha,
            )
            for _ in range(int(n_models))
        ]
        model: Lamina | LaminaEnsemble = LaminaEnsemble(members)
    else:
        separate_alpha = "alpha_convs.0.weight" in state
        model = Lamina(
            max_position=int(ckpt["max_position"]),
            motifs=int(cfg["motifs"]),
            kernel_size=int(cfg["kernel_size"]),
            embedding_size=int(cfg["embedding_size"]),
            motif_features=int(cfg["motif_features"]),
            separate_alpha=separate_alpha,
        )

    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    track_names = ("beta", "pep", "hla", "alpha") if separate_alpha else ("beta", "pep", "hla")
    widths = {name: int(w) for name, w in zip(track_names, ckpt["lengths"])}
    return model, widths, ckpt


@torch.inference_mode()
def encode_normalized_bank(
    model: Lamina,
    sequences: list[str],
    convs: nn.ModuleList,
    width: int,
    device: torch.device | str,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Encode unique sequences into length-normalized motif tensors [N, G, K] in float32."""
    chunks = []
    for start in range(0, len(sequences), batch_size):
        ids = encode(sequences[start : start + batch_size], width, device=device)
        motifs, counts = model.encode_track(ids, convs)
        chunks.append(motifs.float() / counts.clamp_min(1).float()[:, None, None])
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def precompute_beta_projections(
    model: Lamina,
    betas: list[str],
    width: int,
    device: torch.device | str,
    batch_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute bilinear projections of unique CDR3beta chains against peptide and HLA banks.

    Returns flattened float32 matrices (bp_proj, bh_proj), each of shape [N_beta, G * K],
    such that bp_proj @ H_pep.T + bh_proj @ H_hla.T + ph_score + bias is algebraically
    identical to model(beta, pep, hla, alpha=None).
    """
    b_norm = encode_normalized_bank(model, betas, model.tcr_convs, width, device=device, batch_size=batch_size)
    w_tp = model.pair_weights["tcr_pep"].float()
    w_th = model.pair_weights["tcr_hla"].float()
    bp_proj = torch.einsum("bgk,gh->bhk", b_norm, w_tp).reshape(len(betas), -1)
    bh_proj = torch.einsum("bgk,gh->bhk", b_norm, w_th).reshape(len(betas), -1)
    return bp_proj, bh_proj
