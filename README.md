# Bad Apple!! — But My AI Overfits It Live (SIREN)

This project reconstructs **Bad Apple!!** frame-by-frame by forcing a tiny neural network to overfit one frame at a time while the music messes with its training loop.

Most AI reconstruction models use storing pixels or playing back video to reconstruct videos, instead, a small coordinate-based MLP, **a SIREN network - Sinusoidal Representation Network** takes $(x, y)$ coordinates and predicts 0-255 pixel brightness. It runs a handful of gradient steps on frame $t$, renders its current guess, and then carries those exact weights straight into frame $t+1$. As it doesn't get enough steps to converge completely, the silhouettes morph and bleed into each other between frames, with audio spikes pushing the updates harder on heavy beats.

![Preview](assets/preview.gif)

## How it works

Standard ReLU networks often create blurry messes that go beyond the point of recognition for videos that are sharp black and white like Bad Apple!!. Swapping in periodic sine activations ($\sin(\omega_0 \cdot Wx + b)$) lets my small network lock onto crisp outlines within just 14 gradient steps per frame (I could of done 20 gradients that would of created more explosive bass reactions but I valued render time).

To tie the visuals to the track, `librosa` pulls onset strength and RMS energy from the audio ahead of time. Those values scale the training dynamics per frame. This makes quiet sections settle cleanly, while drum hits and transitions kick the weights around.

## Repo layout

```text
├── assets/
│   └── preview.gif          #Sample GIF from the result
├── src/
│   ├── audio.py             #librosa pulls audio strength and energy 
│   ├── dataset.py           #Builds the normalized (x, y) grid and reads video frames
│   ├── model.py             #Weight initialization
│   └── render.py            #Evaluates the grid on GPU, writes frames out
├── train_and_render.py      #Runnable training, audio, and rendering together
└── requirements.txt 
```

## Setup & reproduction

### 1. Environment
Create a virtual environment and install dependencies. If you're on an NVIDIA GPU, install the CUDA build of PyTorch first so `requirements.txt` doesn't pull the CPU-only wheel:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install torch --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
pip install -r requirements.txt
```

### 2. Grab the source video & audio
Download the video and extract a 44.1 kHz WAV track into `data/`. Make sure `badapple.mp4` is encoded in H.264 (`libx264`)—YouTube often serves AV1 by default, which causes OpenCV/ImageIO frame-reading issues:

```bash
mkdir -p data outputs
yt-dlp -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4" -o "data/raw.mp4" "[https://www.youtube.com/watch?v=FtutLA63Cp8](https://www.youtube.com/watch?v=FtutLA63Cp8)"

ffmpeg -i data/raw.mp4 -c:v libx264 -crf 18 -pix_fmt yuv420p data/badapple.mp4
ffmpeg -i data/raw.mp4 -vn -acodec pcm_s16le -ar 44100 -ac 2 data/audio.wav
rm data/raw.mp4
```

### 3. Train, render, and attach audio
Run the full 6,572 frame render (~10-15 minutes on an RTX 2060), then mux the WAV track onto the output video:

```bash
python train_and_render.py --out outputs/full_silent.mp4 --start 0 --end 6572 --steps 14 --rad 12 --omega 45
ffmpeg -i outputs/full_silent.mp4 -i data/audio.wav -c:v copy -c:a aac -b:a 192k -shortest outputs/bad_apple_siren_final.mp4
```

## Main flags
* `--steps 14` - gradient descent updates per frame (lower=more ghosting/morphing, higher=cleaner silhouettes)
* `--rad 12` - how strongly audio energy perturbs the training dynamics
* `--omega 45` - first layer SIREN frequency multiplier ($\omega_0$) controlling edge sharpness
