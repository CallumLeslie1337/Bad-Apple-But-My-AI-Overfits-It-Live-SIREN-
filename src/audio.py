import numpy as np
import librosa
import torch

def get_beat_envelope(vid_path: str, total_frames: int, fps: float = 30.0, sr: int = 22050) -> torch.Tensor: #We can use librosa to extract the audio from the video and compute a beat envelope that will be used to modulate the model's output during training. This function returns a tensor of normalized energy values corresponding to each frame in the video.
    wav, rate = librosa.load(vid_path, sr=sr, mono=True) #Pull mono audio directly from video
    hop = max(1, int(round(rate / fps))) #Sync hop length to single video frame
    energy = librosa.feature.rms(y=wav, frame_length=2048, hop_length=hop)[0]
    if len(energy) != total_frames: #Stretch or trim rms array if frame counts drift slightly
        energy = np.interp(np.linspace(0, 1, total_frames), np.linspace(0, 1, len(energy)), energy)
    energy = (energy - energy.min()) / (energy.max() - energy.min() + 1e-8) #Normalize [0, 1]
    return torch.tensor(np.power(energy, 1.5), dtype=torch.float32) #Power curve sharpens beat drops