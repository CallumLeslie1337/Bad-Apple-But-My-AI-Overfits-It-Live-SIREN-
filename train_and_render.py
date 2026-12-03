import argparse
import torch
from src.audio import get_beat_envelope
from src.dataset import FrameSampler
from src.model import SirenNet
from src.render import render_live_fit

def get_dev() -> torch.device:
    if torch.cuda.is_available(): #Pick best available hardware accelerator (CUDA -> Metal MPS -> CPU)
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def main():
    p = argparse.ArgumentParser(description="Live-overfit a SIREN neural network to Bad Apple!!") #Expose hyperparameters via CLI
    p.add_argument("--vid", default="data/badapple.mp4", help="Path to source video")
    p.add_argument("--wav", default="data/audio.wav", help="Path to extracted mono WAV audio")
    p.add_argument("--out", default="outputs/slice_test.mp4", help="Output video path")
    p.add_argument("--start", type=int, default=0, help="First frame index to render")
    p.add_argument("--end", type=int, default=None, help="Last frame index to render (exclusive)")
    p.add_argument("--steps", type=int, default=15, help="Gradient descent steps per rendered frame")
    p.add_argument("--rad", type=int, default=30, help="Temporal sliding window radius in frames")
    p.add_argument("--lr", type=float, default=1e-4, help="Base Adam learning rate before audio scaling")
    p.add_argument("--omega", type=float, default=30.0, help="SIREN frequency multiplier (higher = sharper details)")
    p.add_argument("--hidden", type=int, default=256, help="Width of hidden SIREN layers")
    args = p.parse_args()
    dev = get_dev()
    print(f"Running on {dev}")
    sampler = FrameSampler(args.vid, dev=dev) #Load video frames into device memory
    env = get_beat_envelope(args.wav, sampler.n_frames, sampler.fps) #Extract frame-aligned audio beat energy
    net = SirenNet(hidden_dim=args.hidden, omega=args.omega).to(dev) #Initialize fresh SIREN weights from scratch
    render_live_fit( #Run live training and frame-by-frame rendering loop
        net, sampler, env, args.out,
        start_f=args.start, end_f=args.end,
        steps=args.steps, rad=args.rad, base_lr=args.lr
    )

if __name__ == "__main__":
    main()