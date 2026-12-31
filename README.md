# VoiceGuard: voice control for a Windows laptop

VoiceGuard listens to the microphone, recognises one spoken word with a small CNN, and carries out the matching command. The recognition runs offline on the laptop. An optional secure mode accepts only the owner's voice.

[![CI](https://github.com/Abdullah1018961/voiceguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah1018961/voiceguard/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-4f46e5)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f766e)](LICENSE)

![Terminal recording: my commands are accepted, another person is refused, and delete is cancelled](assets/demo.gif)

*The real app in secure test mode, fed with recorded audio instead of a live microphone. The digit after `delete` is random every time.*

**[Download the latest release](https://github.com/Abdullah1018961/voiceguard/releases/latest)**

![A spoken word as a waveform, its MFCC matrix, and the five most likely classes](assets/pipeline.png)

*One of my training recordings of the word "chrome", passed through the shipped model.*

## Results

### Test split and simulated rooms

These numbers are printed in [the training notebook](notebooks/VoiceGuard_Training.ipynb).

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

### Harder tests

None of this audio was used in training. [`evaluation/harder_tests.py`](evaluation/harder_tests.py) runs it through the app's own code, and [`results.json`](evaluation/results.json) holds every number.

**60 new speakers** ([AudioMNIST](https://github.com/soerenab/AudioMNIST), digits one to nine, 2,700 clips): **97.7%** correct. The worst speaker gets 73.3%, the median speaker 100%.

**False commands per hour** matter more than accuracy, because the app listens all the time:

| Audio | Hours | Without speaker check | With speaker check |
|---|---:|---:|---:|
| People reading sentences without a break ([MS-SNSD](https://github.com/microsoft/MS-SNSD)) | 3.8 | **24.1 per hour** | **0** |
| Room noise: babble, typing, doors (MS-SNSD) | 0.7 | 1.5 per hour | 0 |
| Everyday sounds ([ESC-50](https://github.com/karolpiczak/ESC-50)) | 3.1 | 1.6 per hour | 0 |

So without the speaker check the app is not safe next to people who are talking. `backward` causes 70 of the 92 false commands in running speech.

## Security

Anyone in the room can speak to a voice assistant, and a recording can too. I measured both attacks, then added two defences (`--secure`):

1. **Speaker check.** Each word is compared with a voiceprint of the owner.
2. **Random digit.** `delete` asks for a random digit instead of "yes", so an attacker cannot prepare the answer on a recording.

![Words accepted with and without the speaker check](assets/security.png)

| Who speaks | Words accepted before | Words accepted after |
|---|---:|---:|
| Me (360 clips not used for the voiceprint) | 97.2% | 86.7% |
| 30 strangers (1,350 clips) | 95.0% | **5.1%** |
| My voice replayed, good loudspeaker (simulated) | 96.1% | **80.8%** |
| My voice replayed, phone loudspeaker (simulated) | 66.4% | 4.7% |

**What this shows.** The speaker check stops most strangers. It does **not** stop a good recording of me, because that is my voice. For `delete`, the random digit closes part of this gap: a recorded "yes" never works, and one recorded digit is right in 1 of 9 tries. Someone who has me saying all nine digits could still answer. The other commands have no such protection, and the price is that about 1 in 8 of my own words must be repeated.

**How the limit was chosen.** It is set from the owner's own clips, so that it refuses about 10% of them. I chose the 10% on 30 AudioMNIST speakers and tested it on the other 30: 10.0% of owners' words refused, 7.6% of strangers' words accepted.

**Installing a new model.** A model file decides what the laptop does, so a zip lying in Downloads is not trusted. The app asks for the SHA-256 shown where the zip was made, compares it, and backs up the old model before replacing it.

## Commands

| Say | What happens |
|---|---|
| `chrome` | Opens Chrome |
| `search` | Googles the text you have selected |
| `screenshot` | Saves a screenshot to Pictures/Screenshots |
| `play` / `stop` | Plays or pauses the current video or music |
| `forward` / `backward` | Presses the right or left arrow key (slides, video skip) |
| `lock` | Locks the laptop |
| `delete`, then `yes` | Deletes what is selected, only if a clear "yes" comes within 8 seconds. Anything else, unclear speech included, cancels |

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
    F -- yes --> S{Owner's voice?<br/>secure mode only}
    S -- no --> G
    S -- yes --> H{Is it delete?}
    H -- no --> I[Run command]
    H -- yes --> J[Wait for yes<br/>or a random digit] --> I
```

- **Data.** [Google Speech Commands v0.02](https://arxiv.org/abs/1804.03209) for the standard words, plus 450 clips I recorded myself: 50 for each of 9 words.
- **Few recordings, many rooms.** I have about 40 training clips per word against roughly 3,000 for the dataset words. Each of mine is therefore repeated in 30 simulated rooms with random echo, background talk, noise and distance.
- **Fair room test.** The noise and voices in the room test are never used in training.
- **Features without librosa.** The live app computes MFCCs with NumPy and SciPy. A test checks them against `librosa`.
- **Network.** Three convolution blocks (32, 64, 128 filters), global average pooling, a 64-unit dense layer with dropout 0.3, and softmax.
- **Speaker check.** The voice encoder is Resemblyzer's pretrained network, not mine ([license](model/THIRD_PARTY.md)). Its three LSTM layers are written out in NumPy, and a test compares them with PyTorch's output.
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

**Secure mode** needs your own recordings (see below) for the voiceprint:

```bash
python src/run_voiceguard.py --enroll             # make the voiceprint, once
python src/run_voiceguard.py --secure --actions   # only your voice, random digit for delete
```

The voiceprint stays on your laptop and is excluded from git. Real mode also starts by double-clicking `Start_VoiceGuard.bat`. While it listens, press `r` to measure the room noise again, `p` to pause and `q` to quit.

### Train it on your own voice

1. Run `python src/record_custom.py` and record the words. It saves a clip only when the sound is loud and long enough to be a word.
2. Choose "Build custom.zip" in its menu.
3. Open `notebooks/VoiceGuard_Training.ipynb` in Google Colab with a T4 GPU, upload `custom.zip`, and run all cells.
4. Before downloading, run `!sha256sum voiceguard_model.zip` in a new Colab cell and copy the result.
5. Leave the zip in your Downloads folder and start the app. It asks for that SHA-256 and installs the model only if it matches.

## Project structure

```text
voiceguard/
├── src/
│   ├── run_voiceguard.py     live app: listen, decide, confirm, act
│   ├── voice_model.py        loads the CNN and classifies clips
│   ├── speaker_check.py      is this the owner's voice?
│   ├── model_installer.py    SHA-256 check, backup, install
│   ├── audio_features.py     MFCCs written with NumPy and SciPy
│   ├── record_custom.py      microphone, word detection, clip recorder
│   └── windows_actions.py    what each command does on Windows
├── evaluation/               harder tests and their results
├── model/                    trained model, settings, voice encoder
├── notebooks/                training notebook with its outputs
├── tests/                    features, models, recorder, installer and live loop
└── assets/                   figures and the script that draws them
```

## Tests

```bash
pip install pytest ruff librosa
pytest
ruff check .
```

The live loop is tested with a scripted microphone. The 48 tests check, among other things, that `delete` runs only after a clear answer in time, that unclear speech cancels it, that strangers are refused in secure mode, and that a zip with the wrong SHA-256 is never installed.

## Limitations

- The six new words have only 5 clean test clips each, so their individual scores are rough.
- They were tested on one voice, mine. Other speakers will probably need their own recordings.
- The 60 new speakers say digits, not my command words, because AudioMNIST contains only digits.
- Most of my 360 clips in the security test were also training clips of the word model, and all come from one microphone. My 97.2% is therefore too kind.
- The replay attack is simulated. A real test with a phone in front of the laptop is still missing.
- False commands from my own running speech are not measured. The speaker check cannot stop those.
- On six speakers recorded at telephone quality ([FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset), 8 kHz), accuracy is only 54% to 89%.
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
