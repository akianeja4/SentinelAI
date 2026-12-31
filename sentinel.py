from pathlib import Path
import os
import cv2, numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

PROJECT_ROOT = Path(os.environ.get("SENTINEL_ROOT", r"E:\Main Project"))
DATA = PROJECT_ROOT / "Sentrion_data"
RAW, SPLITS = DATA / "Raw", DATA / "splits"
FEATURES, MODELS, RESULTS = DATA / "features_ft", DATA / "models", DATA / "results"
MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
CLASSES = ["Fighting", "Normal", "RoadAccidents", "Shooting", "Stealing", "Vandalism"]
NORMAL = CLASSES.index("Normal")
NUM_FRAMES, SAMPLE_FPS = 16, 8          # one clip = 2 seconds
SEC_PER_CLIP, MIN_CLIPS, MAX_CLIPS = 4, 16, 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- features ----------
def load_backbone(pretrained=True):
    weights = R2Plus1D_18_Weights.KINETICS400_V1
    model = r2plus1d_18(weights=weights if pretrained else None)
    model.fc = nn.Identity()
    if pretrained and (MODELS / "backbone_ft.pt").exists():
        model.load_state_dict(torch.load(MODELS / "backbone_ft.pt", map_location="cpu"))
    return model.eval().to(DEVICE), weights.transforms()

def read_clip(cap, start, fps):
    """16 RGB frames at 8 fps from frame `start` -> uint8 tensor [T,C,H,W]."""
    wanted = [start + int(round(i * fps / SAMPLE_FPS)) for i in range(NUM_FRAMES)]
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    pos, frames, last = start, [], None
    for w in wanted:
        while pos <= w:
            ok, f = cap.read()
            pos += 1
            if ok:
                last = f
        if last is None:
            return None
        frames.append(cv2.cvtColor(cv2.resize(last, (171, 128)), cv2.COLOR_BGR2RGB))
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)

def clip_starts(n_frames, fps):
    n = int(np.clip(n_frames / fps / SEC_PER_CLIP, MIN_CLIPS, MAX_CLIPS))
    span = int(NUM_FRAMES * fps / SAMPLE_FPS)
    return np.linspace(0, max(n_frames - span, 0), n).astype(int)

@torch.no_grad()
def encode(backbone, transform, clips):
    x = torch.stack([transform(c) for c in clips]).to(DEVICE)
    with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        return backbone(x).float().cpu()

def extract_video(path, backbone, transform, batch=8):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    feats, starts, clips = [], [], []
    for s in clip_starts(n, fps):
        clip = read_clip(cap, int(s), fps)
        if clip is None:
            continue
        clips.append(clip); starts.append(int(s))
        if len(clips) == batch:
            feats.append(encode(backbone, transform, clips)); clips = []
    cap.release()
    if clips:
        feats.append(encode(backbone, transform, clips))
    if not feats:
        raise RuntimeError(f"No frames read from {path}")
    return torch.cat(feats).numpy(), np.array(starts), n, fps

class FeatureSet(Dataset):
    def __init__(self, split):
        self.df = pd.read_csv(SPLITS / f"{split}.csv")
        self.items = []
        for r in self.df.itertuples():
            d = np.load(FEATURES / (Path(r.video_name).stem + ".npz"))
            self.items.append((torch.from_numpy(d["features"]), d["starts"],
                               int(d["n_frames"]), float(d["fps"])))
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        return self.items[i][0], CLASSES.index(row["class"])

# ---------- model and MIL ----------
class Head(nn.Module):
    """Clip classifier: MLP, offline BiLSTM, or causal Transformer attention."""
    def __init__(self, kind="mlp", hidden=256, max_len=128):
        super().__init__()
        if kind not in {"mlp", "bilstm", "attention"}:
            raise ValueError(f"Unknown head kind: {kind}")
        self.kind = kind
        self.proj = nn.Sequential(nn.Linear(512, hidden), nn.ReLU(), nn.Dropout(0.5))
        if kind == "bilstm":
            self.rnn = nn.LSTM(hidden, hidden // 2, batch_first=True, bidirectional=True)
        if kind == "attention":
            # Learnable positional embeddings preserve clip order.
            self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))
            nn.init.normal_(self.pos, mean=0.0, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden, nhead=4, dim_feedforward=hidden * 2,
                dropout=0.5, batch_first=True, norm_first=True
            )
            self.att = nn.TransformerEncoder(layer, num_layers=1,
                                             enable_nested_tensor=False)
        self.out = nn.Linear(hidden, len(CLASSES))

    def forward(self, x):                 # [T,512] -> [T,6]
        h = self.proj(x)
        if self.kind == "bilstm":
            h = self.rnn(h.unsqueeze(0))[0].squeeze(0)
        elif self.kind == "attention":
            length = h.shape[0]
            if length > self.pos.shape[1]:
                raise ValueError(f"Sequence length {length} exceeds max_len {self.pos.shape[1]}")
            h = h + self.pos[:, :length, :].squeeze(0)
            # True entries are masked: each clip can attend only to itself and earlier clips.
            causal_mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=h.device),
                diagonal=1
            )
            h = self.att(h.unsqueeze(0), mask=causal_mask).squeeze(0)
        return self.out(h)

def top_k(logits):
    """Indices of the clips that look least Normal."""
    score = 1 - logits.softmax(-1)[:, NORMAL]
    return score.topk(max(1, len(logits) // 8)).indices

def mil_loss(logits, label, weights):
    idx = top_k(logits)
    if label == NORMAL:                   # every clip of a normal video is normal
        t = torch.full((len(logits),), NORMAL, device=logits.device)
        loss = F.cross_entropy(logits, t) + F.cross_entropy(logits[idx], t[idx])
    else:                                 # only the suspicious clips carry the label
        t = torch.tensor([label], device=logits.device)
        loss = F.cross_entropy(logits[idx].mean(0, keepdim=True), t)
    return loss * weights[label]

def video_probs(logits):
    return logits[top_k(logits)].mean(0).softmax(-1)

def load_head(path=None):
    ck = torch.load(path or MODELS / "best.pt", map_location=DEVICE)
    head = Head(ck["kind"]).to(DEVICE)
    head.load_state_dict(ck["state"])
    return head.eval(), ck

# ---------- live detection ----------
class Detector:
    """Feed it frames; it returns (label, score, new_alert)."""
    def __init__(self, threshold=0.5, confirm=5, alpha=0.5, head_path=None):
        self.backbone, self.transform = load_backbone()
        self.head, ck = load_head(head_path)
        self.threshold = ck.get("threshold", 0.7) if threshold is None else threshold
        self.confirm, self.alpha = confirm, alpha
        self.frames, self.feats = [], []
        self.ema, self.hits, self.active = None, 0, False
        self.next_t, self.last_run = 0.0, None
        self.label, self.score = "Normal", 0.0

    @torch.no_grad()
    def update(self, frame, t):
        if t < self.next_t:
            return self.label, self.score, False
        self.next_t = max(self.next_t + 1 / SAMPLE_FPS, t)
        f = cv2.cvtColor(cv2.resize(frame, (171, 128)), cv2.COLOR_BGR2RGB)
        self.frames = (self.frames + [torch.from_numpy(f).permute(2, 0, 1)])[-NUM_FRAMES:]
        if len(self.frames) < NUM_FRAMES or (self.last_run is not None and t - self.last_run < 1):
            return self.label, self.score, False
        self.last_run = t
        self.feats = (self.feats + [encode(self.backbone, self.transform,
                                           [torch.stack(self.frames)])[0]])[-61:]
        # every 4th second-spaced feature, matching the spacing used in training
        seq = torch.stack(self.feats[::-1][::SEC_PER_CLIP][::-1]).to(DEVICE)
        p = self.head(seq)[-1].softmax(-1).cpu()
        self.ema = p if self.ema is None else self.alpha * p + (1 - self.alpha) * self.ema
        self.score = float(1 - self.ema[NORMAL])
        incident = self.ema.clone(); incident[NORMAL] = -1
        high = self.score >= self.threshold
        self.label = CLASSES[int(incident.argmax())] if high else "Normal"
        self.hits = self.hits + 1 if high else 0
        new = self.hits >= self.confirm and not self.active
        if new:
            self.active = True
        elif self.score < self.threshold * 0.7:
            self.active = False
        return self.label, self.score, new

def run_video(source, detector, max_seconds=None):
    """Yield (frame, t, label, score, new_alert) for a file, webcam index or RTSP URL."""
    import time
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {source}")
    is_file = isinstance(source, str) and Path(source).exists()
    fps, i, t0 = cap.get(cv2.CAP_PROP_FPS) or 30, 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps if is_file else time.time() - t0
            i += 1
            yield (frame, t, *detector.update(frame, t))
            if max_seconds and t > max_seconds:
                break
    finally:
        cap.release()
