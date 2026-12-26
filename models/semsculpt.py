import math

import torch
from torch import nn
import torch.nn.functional as F

from .htm import HTMBlock


class AdaptiveDynamicGraphLearning(nn.Module):
    def __init__(self, num_rois=116, hidden_dim=32, graph_window_size=8,
                 dropout=0.1, alpha_init=0.1, return_adj=False,
                 allow_partial_windows=False):
        super().__init__()

        self.num_rois = num_rois
        self.hidden_dim = hidden_dim
        self.graph_window_size = graph_window_size
        self.return_adj = return_adj
        self.allow_partial_windows = allow_partial_windows

        self.node_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.roi_id_emb = nn.Parameter(torch.zeros(num_rois, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("alpha", torch.tensor(float(alpha_init)))

        nn.init.trunc_normal_(self.roi_id_emb, std=0.02)

    def forward(self, x):
        assert x.dim() == 3, "ADG expects x with shape (B, T, N)"
        assert x.size(-1) == self.num_rois, "ADG input ROI dimension does not match num_rois"

        batch_size, time_length, num_rois = x.shape
        if not self.allow_partial_windows:
            assert time_length % self.graph_window_size == 0, "Time length must be divisible by graph_window_size"

        signal_emb = self.node_encoder(x.unsqueeze(-1))
        roi_id_emb = self.roi_id_emb.view(1, 1, self.num_rois, self.hidden_dim)
        h = self.norm(signal_emb + roi_id_emb)
        h = self.dropout(h)

        if time_length % self.graph_window_size == 0:
            window_count = time_length // self.graph_window_size
            h_win_raw = h.reshape(batch_size, window_count, self.graph_window_size, num_rois, self.hidden_dim)
            h_win = h_win_raw.mean(dim=2)

            scores = torch.matmul(h_win, h_win.transpose(-1, -2)) / math.sqrt(self.hidden_dim)
            adj_win = torch.softmax(scores, dim=-1)

            x_win = x.reshape(batch_size, window_count, self.graph_window_size, num_rois)
            x_graph_win = torch.einsum("bkij,bkwj->bkwi", adj_win, x_win)
            x_graph = x_graph_win.reshape(batch_size, time_length, num_rois)
        else:
            h_wins = []
            x_graph_chunks = []
            for start in range(0, time_length, self.graph_window_size):
                end = min(start + self.graph_window_size, time_length)
                h_win = h[:, start:end].mean(dim=1)
                scores = torch.matmul(h_win, h_win.transpose(-1, -2)) / math.sqrt(self.hidden_dim)
                adj = torch.softmax(scores, dim=-1)
                x_chunk = x[:, start:end]
                x_graph_chunk = torch.einsum("bij,btj->bti", adj, x_chunk)
                h_wins.append(adj)
                x_graph_chunks.append(x_graph_chunk)

            adj_win = torch.stack(h_wins, dim=1)
            x_graph = torch.cat(x_graph_chunks, dim=1)
        enhanced_x = x + self.alpha * x_graph

        if self.return_adj:
            return enhanced_x, adj_win
        return enhanced_x


class DynamicROIEncoder(nn.Module):
    def __init__(self, time_length=128, roi_dim=64, hidden_dim=128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(time_length, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, roi_dim),
            nn.LayerNorm(roi_dim)
        )

    def forward(self, time_out):
        assert time_out.dim() == 3, "DynamicROIEncoder expects time_out with shape (B, T, N)"
        roi_time = time_out.permute(0, 2, 1)
        return self.encoder(roi_time)


class StructuredSemanticSupervision(nn.Module):
    def __init__(self, num_rois=116, time_length=128, roi_dim=64, hidden_dim=128,
                 projection_dim=64, text_dim=768, tau=0.07,
                 semantic_embedding_path=None):
        super().__init__()

        self.num_rois = num_rois
        self.tau = tau
        e_sem = self.load_semantic_embedding(
            semantic_embedding_path,
            num_rois,
            text_dim
        )
        self.register_buffer("E_sem", e_sem)

        self.dynamic_roi_encoder = DynamicROIEncoder(
            time_length=time_length,
            roi_dim=roi_dim,
            hidden_dim=hidden_dim
        )
        self.brain_projector = nn.Sequential(
            nn.Linear(roi_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, projection_dim)
        )
        self.text_projector = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, projection_dim)
        )

    @staticmethod
    def load_semantic_embedding(semantic_embedding_path, num_rois, text_dim):
        e_sem = torch.load(semantic_embedding_path, map_location="cpu")
        if isinstance(e_sem, list):
            e_sem = torch.stack(e_sem, dim=0)
        assert e_sem.dim() == 2, "Semantic embedding must have shape (N, D)"
        assert e_sem.size(0) == num_rois, "Semantic embedding ROI count does not match num_rois"
        assert e_sem.size(1) == text_dim, "Semantic embedding dim does not match text_dim"
        assert not torch.isnan(e_sem).any(), "Semantic embedding contains NaN"
        return e_sem.float()

    def forward(self, time_out):
        assert time_out.dim() == 3, "SSS expects time_out with shape (B, T, N)"
        assert time_out.size(-1) == self.num_rois, "SSS input ROI dimension does not match num_rois"

        batch_size = time_out.size(0)
        device = time_out.device

        h_cls = self.dynamic_roi_encoder(time_out)
        z_brain = F.normalize(self.brain_projector(h_cls), dim=-1)
        e_sem = self.E_sem
        assert e_sem.size(0) == self.num_rois, "Text embedding ROI count does not match num_rois"
        z_text = F.normalize(self.text_projector(e_sem), dim=-1)

        alignment_logits = torch.einsum("bnk,mk->bnm", z_brain, z_text) / self.tau
        target = torch.arange(self.num_rois, device=device).view(1, self.num_rois)
        target = target.expand(batch_size, self.num_rois)
        loss_sss = F.cross_entropy(
            alignment_logits.reshape(batch_size * self.num_rois, self.num_rois),
            target.reshape(batch_size * self.num_rois)
        )

        result = {
            "loss_sss": loss_sss,
            "dynamic_roi_features": h_cls,
            "brain_projection": z_brain,
            "semantic_projection": z_text
        }
        return result


class SemSculpt(nn.Module):
    def __init__(self, hyperParams, details):
        super().__init__()

        dim = hyperParams.dim
        nOfClasses = details.nOfClasses
        self.hyperParams = hyperParams

        self.htm_up_blocks = []
        self.htm_down_blocks = []
        self.use_odd_window_receptive_fix = getattr(hyperParams, "use_odd_window_receptive_fix", False)
        self.allow_partial_windows = getattr(hyperParams, "allow_partial_windows", False)

        for i, layer in enumerate(range(hyperParams.nOfLayers)):
            windowSize = hyperParams.windowSize * (2 ** layer)
            receptiveSize = self._get_receptive_size(windowSize)
            shiftSize = int(windowSize * hyperParams.shiftCoeff)
            print("HTM receptive size per window for up layer {} : {}".format(i, receptiveSize))

            self.htm_up_blocks.append(HTMBlock(
                dim=hyperParams.dim,
                numHeads=hyperParams.numHeads,
                headDim=hyperParams.headDim,
                windowSize=windowSize,
                receptiveSize=receptiveSize,
                shiftSize=shiftSize,
                mlpRatio=hyperParams.mlpRatio,
                attentionBias=hyperParams.attentionBias,
                drop=hyperParams.drop,
                attnDrop=hyperParams.attnDrop,
                allowPartialWindows=self.allow_partial_windows
            ))

        self.htm_up_blocks = nn.ModuleList(self.htm_up_blocks)

        for i, layer in enumerate(reversed(range(hyperParams.nOfLayers))):
            windowSize = hyperParams.windowSize * (2 ** layer)
            receptiveSize = self._get_receptive_size(windowSize)
            shiftSize = int(windowSize * hyperParams.shiftCoeff)
            print("HTM receptive size per window for down layer {} : {}".format(i, receptiveSize))

            self.htm_down_blocks.append(HTMBlock(
                dim=hyperParams.dim,
                numHeads=hyperParams.numHeads,
                headDim=hyperParams.headDim,
                windowSize=windowSize,
                receptiveSize=receptiveSize,
                shiftSize=shiftSize,
                mlpRatio=hyperParams.mlpRatio,
                attentionBias=hyperParams.attentionBias,
                drop=hyperParams.drop,
                attnDrop=hyperParams.attnDrop,
                allowPartialWindows=self.allow_partial_windows
            ))

        self.htm_down_blocks = nn.ModuleList(self.htm_down_blocks)

        self.use_adg = hyperParams.use_adg
        self.last_adjacency = None
        if self.use_adg:
            self.adg = AdaptiveDynamicGraphLearning(
                num_rois=dim,
                hidden_dim=hyperParams.adg_hidden_dim,
                graph_window_size=hyperParams.adg_window_size,
                dropout=hyperParams.adg_dropout,
                alpha_init=hyperParams.adg_alpha,
                return_adj=hyperParams.adg_return_adjacency,
                allow_partial_windows=self.allow_partial_windows
            )

        self.use_sss = hyperParams.use_sss
        if self.use_sss:
            self.sss = StructuredSemanticSupervision(
                num_rois=dim,
                time_length=details.dynamicLength,
                roi_dim=hyperParams.sss_roi_dim,
                hidden_dim=hyperParams.sss_hidden_dim,
                projection_dim=hyperParams.sss_projection_dim,
                text_dim=hyperParams.sss_text_dim,
                tau=hyperParams.sss_tau,
                semantic_embedding_path=hyperParams.sss_embedding_path
            )
        self.disease_classifier = nn.Linear(dim, nOfClasses)

    def _get_receptive_size(self, windowSize):
        if self.use_odd_window_receptive_fix and windowSize % 2 == 1:
            return windowSize * 2 - 1
        return windowSize * 2

    def forward(self, roiSignals, return_aux=False):
        roiSignals = roiSignals.permute((0, 2, 1))

        if self.use_adg:
            graph_output = self.adg(roiSignals)
            if self.adg.return_adj:
                roiSignals, self.last_adjacency = graph_output
            else:
                roiSignals = graph_output
                self.last_adjacency = None

        layer = 0
        roi_time = {}
        for block in self.htm_up_blocks:
            roiSignals = block(roiSignals)
            roi_time[layer] = roiSignals
            layer += 1

        for block in self.htm_down_blocks:
            layer -= 1
            roiSignals = block(roiSignals)
            roiSignals = roiSignals + roi_time[layer]

        aux = {}
        if self.use_sss and return_aux:
            aux = self.sss(roiSignals)

        logits = self.disease_classifier(roiSignals.mean(dim=1))

        if return_aux:
            return logits, aux
        return logits
