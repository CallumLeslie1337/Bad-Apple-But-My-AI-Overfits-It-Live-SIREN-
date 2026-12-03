import imageio
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from src.dataset import FrameSampler

def render_live_fit( 
    model: nn.Module,
    sampler: FrameSampler,
    env: torch.Tensor,
    out_path: str,
    start_f: int = 0,
    end_f: int | None = None,
    steps: int = 15,
    rad: int = 30,
    batch_sz: int = 32768,
    base_lr: float = 1e-4,
    out_res: tuple[int, int] = (640, 480),
):
    end_f = end_f or sampler.n_frames #Default to full video length if no end frame is given
    opt = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=1e-4) #Weight decay anchors sine frequencies so weights do not drift into static over long runs
    loss_fn = nn.BCEWithLogitsLoss() #Logit-space binary cross-entropy avoids sigmoid saturation and gradient blowups
    out_w, out_h = out_res
    writer = imageio.get_writer(out_path, fps=sampler.fps, codec="libx264", quality=8) #Initialize h264 video stream matching source framerate
    model.train()
    for f in tqdm(range(start_f, end_f), desc="Fitting & rendering"):
        cur_lr = base_lr * (0.12 + 2.0 * float(env[f])) #Modulate learning rate with audio RMS so quiet parts trail and drops snap sharp without overshooting
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        for _ in range(steps): #Perform K live gradient descent steps on random points within the local time window
            pts, vals = sampler.draw_batch(idx=f, rad=rad, n_pts=batch_sz) #Sample random (x, y, t) coords around frame f
            opt.zero_grad(set_to_none=True) #Faster than zeroing tensors in memory
            pred_vals = model(pts) #Predict raw brightness logits at sampled coordinates
            loss = loss_fn(pred_vals, vals)
            loss.backward() #Compute gradients with respect to sine weights
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) #Clamp gradient spikes on loud beat drops
            opt.step() #Update weights in-place so the network overfits live
        with torch.no_grad(): #Render current frame by evaluating the continuous network across a full 2D grid
            grid = sampler.make_grid(idx=f, out_w=out_w, out_h=out_h) #Dense (x, y, t_f) grid at target output resolution
            pred = torch.sigmoid(model(grid)).reshape(out_h, out_w).cpu().numpy() #Convert logits to [0, 1] probabilities and pull frame back to CPU RAM
            frame_u8 = (np.clip(pred, 0.0, 1.0) * 255).astype(np.uint8) #Convert [0, 1] floats to 8-bit grayscale [0, 255]
            writer.append_data(np.stack([frame_u8] * 3, axis=-1)) #Duplicate single channel into RGB for x264 compatibility
    writer.close()
    print(f"Saved silent render to {out_path}")