import torch
from torch import nn

from einops import rearrange, repeat
from timm.models.layers import trunc_normal_

def windowBoldSignal(boldSignal, windowLength, stride, allowPartial=False, returnStarts=False, starts=None):

    T = boldSignal.shape[2]

    windowedBoldSignals = []
    samplingEndPoints = []
    samplingStarts = []

    if starts is None:
        startPositions = [windowIndex * stride for windowIndex in range((T - windowLength)//stride + 1)]
        if allowPartial:
            if len(startPositions) == 0:
                startPositions = [0]
            nextStart = startPositions[-1] + stride
            if nextStart < T:
                startPositions.append(nextStart)
    else:
        startPositions = starts

    for start in startPositions:
        end = start + windowLength
        sampledWindow = boldSignal[:, :, start:min(end, T)]
        samplingEndPoints.append(end)
        samplingStarts.append(start)

        if sampledWindow.shape[-1] < windowLength:
            padLength = windowLength - sampledWindow.shape[-1]
            sampledWindow = torch.cat(
                [sampledWindow, torch.zeros(*sampledWindow.shape[:-1], padLength, device=boldSignal.device, dtype=boldSignal.dtype)],
                dim=-1
            )

        sampledWindow = torch.unsqueeze(sampledWindow, dim=1)
        windowedBoldSignals.append(sampledWindow)
        

    windowedBoldSignals = torch.cat(windowedBoldSignals, dim=1)

    if returnStarts:
        return windowedBoldSignals, samplingEndPoints, samplingStarts

    return windowedBoldSignals, samplingEndPoints


def max_neg_value(tensor):
    return -torch.finfo(tensor.dtype).max

class FeedForward(nn.Module):
    def __init__(
        self,
        dim,
        mult = 1,
        dropout = 0.,
    ):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = dim
        activation = nn.GELU()

        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim),
            activation
        )

        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out),
        )

    def forward(self, x):
        return self.net(x)


class WindowAttention(nn.Module):

    def __init__(self, dim, windowSize, receptiveSize, numHeads, headDim=20, attentionBias=True, qkvBias=True, attnDrop=0., projDrop=0.):

        super().__init__()
        self.dim = dim
        self.windowSize = windowSize
        self.receptiveSize = receptiveSize
        self.numHeads = numHeads
        head_dim = headDim
        self.scale = head_dim ** -0.5

        self.attentionBias = attentionBias

        maxDisparity = windowSize + (receptiveSize - windowSize)//2


        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(2*maxDisparity, numHeads))

        coords_x = torch.arange(self.windowSize)
        coords_x_ = torch.arange(self.receptiveSize) - (self.receptiveSize - self.windowSize)//2
        relative_coords = coords_x[:, None] - coords_x_[None, :]
        relative_coords[:, :] += maxDisparity
        relative_position_index = relative_coords
        self.register_buffer("relative_position_index", relative_position_index)

        self.q = nn.Linear(dim, head_dim * numHeads, bias=qkvBias)
        self.kv = nn.Linear(dim, 2 * head_dim * numHeads, bias=qkvBias)

        self.attnDrop = nn.Dropout(attnDrop)
        self.proj = nn.Linear(head_dim * numHeads, dim)

        self.projDrop = nn.Dropout(projDrop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, x_, mask, nW):

        B_, N, C = x.shape
        _, M, _ = x_.shape

        B = B_ // nW

        mask_left, mask_right = mask

        q = self.q(x)
        k, v = self.kv(x_).chunk(2, dim=-1)

        q = rearrange(q, "b n (h d) -> b h n d", h=self.numHeads)
        k = rearrange(k, "b m (h d) -> b h m d", h=self.numHeads)
        v = rearrange(v, "b m (h d) -> b h m d", h=self.numHeads)

        attn = torch.matmul(q , k.transpose(-1, -2)) * self.scale
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(N, M, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()

        if(self.attentionBias):
            attn[:, :, :, :] = attn[:, :, :, :] + relative_position_bias.unsqueeze(0)

        maskCount = mask_left.shape[0]
        mask_left = repeat(mask_left, "nM nn mm -> b nM h nn mm", b=B, h=self.numHeads)
        mask_right = repeat(mask_right, "nM nn mm -> b nM h nn mm", b=B, h=self.numHeads)

        mask_value = max_neg_value(attn) 


        attn = rearrange(attn, "(b nW) h n m -> b nW h n m", nW = nW)        
        
        maskCount = min(maskCount, attn.shape[1])
        mask_left = mask_left[:, :maskCount]
        mask_right = mask_right[:, -maskCount:]

        attn[:, :maskCount].masked_fill_(mask_left==1, mask_value)
        attn[:, -maskCount:].masked_fill_(mask_right==1, mask_value)
        attn = rearrange(attn, "b nW h n m -> (b nW) h n m")

        attn = self.softmax(attn)

        attn = self.attnDrop(attn)

        x = torch.matmul(attn, v)

        x = rearrange(x, 'b h n d -> b n (h d)')

        x = self.proj(x)
        x = self.projDrop(x)
        
        return x

class FusedWindowTransformer(nn.Module):

    def __init__(self, dim, windowSize, shiftSize, receptiveSize, numHeads, headDim, mlpRatio, attentionBias, drop, attnDrop):
        
        super().__init__()

        self.attention = WindowAttention(dim=dim, windowSize=windowSize, receptiveSize=receptiveSize, numHeads=numHeads, headDim=headDim, attentionBias=attentionBias, attnDrop=attnDrop, projDrop=drop)
        
        self.mlp = FeedForward(dim=dim, mult=mlpRatio, dropout=drop)

        self.attn_norm = nn.LayerNorm(dim)
        self.mlp_norm = nn.LayerNorm(dim)

        self.shiftSize = shiftSize

    def forward(self, x, windowX, windowX_, mask, nW, windowStarts=None):

        windowXTrans = self.attention(self.attn_norm(windowX), self.attn_norm(windowX_), mask, nW)
        xTrans = windowXTrans

        xTrans = rearrange(xTrans, "(b nW) l c -> b nW l c", nW=nW)

        xTrans = self.gatherWindows(xTrans, x.shape[1], self.shiftSize, windowStarts)
        
        xTrans = xTrans + x

        xTrans = xTrans + self.mlp(self.mlp_norm(xTrans))

        return xTrans

    def gatherWindows(self, windowedX, dynamicLength, shiftSize, windowStarts=None):

        batchSize = windowedX.shape[0]
        windowLength = windowedX.shape[2]
        nW = windowedX.shape[1]
        C = windowedX.shape[-1]
        
        device = windowedX.device

        destination = torch.zeros((batchSize, dynamicLength,  C)).to(device)
        scalerDestination = torch.zeros((batchSize, dynamicLength, C)).to(device)

        if windowStarts is None:
            indexes = torch.tensor([[j+(i*shiftSize) for j in range(windowLength)] for i in range(nW)]).to(device)
            validIndexes = torch.ones_like(indexes, dtype=windowedX.dtype)
        else:
            indexes = torch.tensor([[start+j for j in range(windowLength)] for start in windowStarts]).to(device)
            validIndexes = (indexes < dynamicLength).to(windowedX.dtype)
            indexes = indexes.clamp(max=dynamicLength-1)

        indexes = indexes[None, :, :, None].repeat((batchSize, 1, 1, C))
        validIndexes = validIndexes[None, :, :, None].repeat((batchSize, 1, 1, C))

        src = rearrange(windowedX * validIndexes, "b n w c -> b (n w) c")
        indexes = rearrange(indexes, "b n w c -> b (n w) c")

        destination.scatter_add_(dim=1, index=indexes, src=src)

        scalerSrc = torch.ones((windowLength)).to(device)[None, None, :, None].repeat(batchSize, nW, 1, C)
        scalerSrc = scalerSrc * validIndexes
        scalerSrc = rearrange(scalerSrc, "b n w c -> b (n w) c")

        scalerDestination.scatter_add_(dim=1, index=indexes, src=scalerSrc)

        destination = destination / scalerDestination.clamp_min(1.0)

        return destination

class HTMBlock(nn.Module):

    def __init__(self, dim, numHeads, headDim, windowSize, receptiveSize, shiftSize, mlpRatio=1.0, drop=0.0, attnDrop=0.0, attentionBias=True, allowPartialWindows=False):

        assert((receptiveSize-windowSize)%2 == 0)

        super().__init__()
        self.transformer = FusedWindowTransformer(dim=dim, windowSize=windowSize, shiftSize=shiftSize, receptiveSize=receptiveSize, numHeads=numHeads, headDim=headDim, mlpRatio=mlpRatio, attentionBias=attentionBias, drop=drop, attnDrop=attnDrop)

        self.windowSize = windowSize
        self.receptiveSize = receptiveSize
        self.shiftSize = shiftSize
        self.allowPartialWindows = allowPartialWindows

        self.remainder = (self.receptiveSize - self.windowSize) // 2

        maskCount = self.remainder // shiftSize + 1
        mask_left = torch.zeros(maskCount, self.windowSize, self.receptiveSize)
        mask_right = torch.zeros(maskCount, self.windowSize, self.receptiveSize)

        for i in range(maskCount):
            if(self.remainder > 0):
                mask_left[i, :, :self.remainder-shiftSize*i] = 1
                if((-self.remainder+shiftSize*i) < 0):
                    mask_right[maskCount-1-i, :, -self.remainder+shiftSize*i:] = 1

        self.register_buffer("mask_left", mask_left)
        self.register_buffer("mask_right", mask_right)
    
    def forward(self, x):

        B, Z, C = x.shape
        device = x.device

        x = x[:, :Z]

        x_ = torch.cat([torch.zeros((B, self.remainder,C),device=device), x, torch.zeros((B, self.remainder,C), device=device)], dim=1)

        usePartialWindows = (Z - self.windowSize) % self.shiftSize != 0
        if usePartialWindows and not self.allowPartialWindows:
            raise AssertionError("Time length must be fully covered by windowSize/shiftSize")

        if usePartialWindows:
            windowedX, _, windowStarts = windowBoldSignal(
                x.transpose(2,1),
                self.windowSize,
                self.shiftSize,
                allowPartial=True,
                returnStarts=True
            )
        else:
            windowedX, _ = windowBoldSignal(x.transpose(2,1), self.windowSize, self.shiftSize)
            windowStarts = None
        windowedX = windowedX.transpose(2,3)

        windowedX_, _ = windowBoldSignal(
            x_.transpose(2,1),
            self.receptiveSize,
            self.shiftSize,
            allowPartial=usePartialWindows,
            starts=windowStarts
        )
        windowedX_ = windowedX_.transpose(2,3)
	        
        nW = windowedX.shape[1]
	
        windowedX = rearrange(windowedX, "b nw l c -> (b nw) l c")
        windowedX_ = rearrange(windowedX_, "b nw l c -> (b nw) l c")

        masks = [self.mask_left, self.mask_right]

        fusedX_trans = self.transformer(x, windowedX, windowedX_, masks, nW, windowStarts)

        return fusedX_trans
