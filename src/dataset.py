import cv2
import numpy as np
import torch

class FrameSampler: #This class is responsible for loading a video file, caching its frames as a tensor, and providing methods to sample points from the video for training a model. It also includes functionality to generate a grid of normalized coordinates for rendering
    def __init__(self, vid_path: str, w: int = 256, h: int = 192, dev: torch.device = torch.device("cpu")):
        self.w, self.h, self.dev = w, h, dev
        cap = cv2.VideoCapture(vid_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to load video: {vid_path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        buf = []
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
            buf.append((small > 127).astype(np.float32)) #Hard binary threshold for crisp edges
        cap.release()
        self.vid_tensor = torch.from_numpy(np.stack(buf, axis=0)).to(dev) #[T, H, W] cached in VRAM/unified mem
        self.n_frames = self.vid_tensor.shape[0]
        print(f"Cached {self.n_frames} frames ({w}x{h} @ {self.fps:.2f}fps) on {dev}")

    def draw_batch(self, idx: int, rad: int = 12, n_pts: int = 32768) -> tuple[torch.Tensor, torch.Tensor]: #This function samples a batch of random (x, y, t) coordinates from the video tensor, where t is the frame index. It allocates 60% of the points to the current frame for sharpness and 40% to past frames within a specified radius for temporal continuity. The sampled points are normalized to the range [-1, 1] for model input, and the corresponding pixel values are returned as targets for training
        n_cur = int(n_pts * 0.6) #Allocate 60% of batch to exact current frame for crisp edges
        n_past = n_pts - n_cur #Allocate remaining 40% to trailing history for wavy temporal wake
        t_cur = torch.full((n_cur,), idx, device=self.dev)
        t_past = torch.randint(max(0, idx - rad), idx + 1, (n_past,), device=self.dev)
        t_i = torch.cat([t_cur, t_past]) #Combine current and past frame indices
        y_i = torch.randint(0, self.h, (n_pts,), device=self.dev)
        x_i = torch.randint(0, self.w, (n_pts,), device=self.dev)
        x_n = (x_i.float() / (self.w - 1)) * 2.0 - 1.0 #Map pixel coordinates to [-1, 1] float32 for Metal/MPS
        y_n = (y_i.float() / (self.h - 1)) * 2.0 - 1.0
        t_n = (t_i.float() / max(1, self.n_frames - 1)) * 2.0 - 1.0
        pts = torch.stack([x_n, y_n, t_n], dim=-1)
        vals = self.vid_tensor[t_i, y_i, x_i].unsqueeze(-1)
        return pts, vals
    @torch.no_grad()

    def make_grid(self, idx: int, out_w: int = 640, out_h: int = 480) -> torch.Tensor: #This function generates a grid of normalized coordinates for the model to sample from, based on the current frame index and desired output dimensions
        xs = torch.linspace(-1.0, 1.0, out_w, device=self.dev, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, out_h, device=self.dev, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gt = torch.full_like(gx, (idx / max(1, self.n_frames - 1)) * 2.0 - 1.0)
        return torch.stack([gx, gy, gt], dim=-1).reshape(-1, 3) #Flatten to [N, 3] for model pass