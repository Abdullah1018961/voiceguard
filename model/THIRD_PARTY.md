# Third-party model

`speaker_encoder.npz` holds the weights of the voice encoder from
[Resemblyzer 0.1.4](https://github.com/resemble-ai/Resemblyzer) by Resemble AI, licensed under the
[Apache License 2.0](LICENSE-Resemblyzer.txt).

Changes: only the LSTM and linear layers were kept, and they were converted from PyTorch to 16-bit NumPy arrays.

`voiceguard_model.keras` and `config.json` are my own trained model.
