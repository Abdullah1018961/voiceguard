# VoiceGuard: voice control for a Windows laptop

VoiceGuard listens to the microphone, recognises one spoken word with a small CNN, and carries out the matching command. The recognition runs offline on the laptop.

[![CI](https://github.com/Abdullah1018961/voiceguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah1018961/voiceguard/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-4f46e5)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f766e)](LICENSE)

![A spoken word as a waveform, its MFCC matrix, and the five most likely classes](assets/pipeline.png)

*One of my training recordings of the word "chrome", passed through the shipped model.*

## Results

All numbers are printed in [the training notebook](notebooks/VoiceGuard_Training.ipynb).

| Test | Clips | Accuracy |
|---|---:|---:|
| Clean recordings, all 29 classes | 8,978 | **91.07%** |
| Simulated new rooms (echo, crowd, noise, distance) | 9,383 | **82.93%** |
| My own voice, clean | 45 | 95.6% |
| My own voice, simulated new rooms | 450 versions of those 45 clips | 94.9% |

The network has only **103,485 parameters**, and the model file is 1.3 MB.

### Choosing the confidence limit

A voice controller should rather miss a command than carry out a wrong one. I measured both sides in the simulated rooms and chose 0.8: 86.9% of my commands are carried out, and 1.8% of noise and other talk triggers something.

The app adds one step that these figures do not include: a clip heard as `play` with low confidence, or as `_unknown_`, is checked again at four speeds and accepted as `play` from 0.9.

![Commands carried out and false triggers for each confidence limit](assets/threshold.png)

## Commands

| Say | What happens |
|---|---|
| `chrome` | Opens Chrome |
| `search` | Googles the text you have selected |
| `screenshot` | Saves a screenshot to Pictures/Screenshots |
| `play` / `stop` | Plays or pauses the current video or music |
| `forward` / `backward` | Presses the right or left arrow key (slides, video skip) |
| `lock` | Locks the laptop |
| `delete`, then `yes` | Deletes what is selected, only if "yes" is heard within 8 seconds |

The model also knows the digits one to nine, on/off, up/down, left/right, go and no. They have no action yet.

## How it works

```mermaid
flowchart LR
    A[Microphone<br/>16 kHz] --> B[Word detector<br/>louder than the room?]
    B --> C[1 second clip<br/>word centred]
    C --> D[MFCC<br/>40 x 51]
    D --> E[CNN<br/>29 classes]
    E --> F{Confidence<br/>at least 0.8?}
    F -- no --> G[Ignore]
    F -- yes --> H{Is it delete?}
    H -- no --> I[Run command]
    H -- yes --> J[Wait for yes] --> I
```

- **Data.** [Google Speech Commands v0.02](https://arxiv.org/abs/1804.03209) for the standard words, plus 450 clips I recorded myself: 50 for each of 9 words.
- **Few recordings, many rooms.** I have about 40 training clips per word against roughly 3,000 for the dataset words. Each of mine is therefore repeated in 30 simulated rooms with random echo, background talk, noise and distance.
- **Fair room test.** The noise and voices in the room test are never used in training.
- **Features without librosa.** The live app computes MFCCs with NumPy and SciPy. A test checks them against `librosa`.
- **Network.** Three convolution blocks (32, 64, 128 filters), global average pooling, a 64-unit dense layer with dropout 0.3, and softmax.
- **Two classes for "not a command".** `_silence_` and `_unknown_` let the model reject noise and ordinary talk.

## Quick start

You need Windows, Python 3.12 or newer, and a microphone.

```bash
git clone https://github.com/Abdullah1018961/voiceguard.git
cd voiceguard
pip install -r requirements.txt

python src/run_voiceguard.py             # test mode: shows what it hears, does nothing
python src/run_voiceguard.py --actions   # real mode: carries out the commands
```

Real mode also starts by double-clicking `Start_VoiceGuard.bat`. While it listens, press `r` to measure the room noise again, `p` to pause and `q` to quit.

### Train it on your own voice

1. Run `python src/record_custom.py` and record the words. It saves a clip only when the sound is loud and long enough to be a word.
2. Choose "Build custom.zip" in its menu.
3. Open `notebooks/VoiceGuard_Training.ipynb` in Google Colab with a T4 GPU, upload `custom.zip`, and run all cells.
4. Leave the downloaded `voiceguard_model.zip` in your Downloads folder. The app installs it on the next start.

## Project structure

```text
voiceguard/
├── src/
│   ├── run_voiceguard.py     live app: listen, decide, confirm, act
│   ├── voice_model.py        loads the CNN and classifies clips
│   ├── audio_features.py     MFCCs written with NumPy and SciPy
│   ├── record_custom.py      microphone, word detection, clip recorder
│   └── windows_actions.py    what each command does on Windows
├── model/                    trained model and its settings
├── notebooks/                training notebook with its outputs
├── tests/                    features, model, recorder and live loop
└── assets/                   figures and the script that draws them
```

## Tests

```bash
pip install pytest ruff librosa
pytest
ruff check .
```

The live loop is tested with a scripted microphone. The tests check that `delete` never runs without a `yes` in time, that low confidence is ignored, and that test mode never acts.

## Limitations

- The six new words have only 5 clean test clips each, so their individual scores are rough.
- They were tested on one voice, mine. Other speakers will probably need their own recordings.
- `forward` is often confused with `four`: 20 of 160 clips in the clean test.
- The 0.8 limit was chosen on the same room test it is reported on, so those figures are slightly optimistic.
- The commands work on Windows only.

My recordings are not in this repository, because a voice is personal data.

<details>
<summary>Confusion matrix and training curves</summary>

![Confusion matrix on the clean test set](assets/confusion_matrix.png)
![Accuracy and loss during training](assets/training_curves.png)

</details>

---

**Abdullah Haider** · 2025(S)-CYS-69 · Section B<br>
CYS-241L Artificial Intelligence · Instructor: Hafiz Muhammad Mubashar Imran<br>
Department of Cyber Security, University of Engineering and Technology (UET), Lahore<br>
[All labs](https://github.com/Abdullah1018961/AI_ML_LAB_CYS_69)
