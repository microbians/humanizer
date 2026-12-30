# Humanizer

Plays a piano score the way a pianist would. It reads MusicXML or a quantized MIDI score and writes a MIDI file with the timing, touch, voicing and pedal of a performance.

[![Humanizer 1.0](docs/humanizer.jpg)](https://microbians.github.io/humanizer/)

**[Listen to it, layer by layer](https://microbians.github.io/humanizer/)**

A score says which notes to play. The rest is decided floor by floor:

| Floor | What it decides | Where |
|---|---|---|
| Score | Reads notes, dynamics, words and beat; mends bars the file measures wrong | `piano_score.py`, `score_words.py`, `score_mending.py` |
| Phrase | How tempo and loudness swell and rest, and where phrases breathe | `phrase_waves.py`, `breath_model.py` |
| Note by note | How hard and how long each key is held | `piano_model.py` |
| Melody | Which notes sing and which accompany; repeated phrases are never copies | `voicing_model.py`, `repetition.py` |
| Pedal | When to press, when to clear | `foot_model.py`, `pedalling.py` |

Phrases and notes come from two transformers trained with flow matching, so every take is a different interpretation. Breathing, voicing, repetition and pedal are tree ensembles learnt from many pianists of the same pieces.

## Play a score

```bash
python3.12 -m venv venv && venv/bin/pip install -r tools/requirements.txt huggingface_hub
venv/bin/hf download microbians/humanizer-piano-1.0 --local-dir models
venv/bin/python tools/humanize-piano.py models/phrases.pt models/notes.pt score.musicxml out.mid
```

The score can be `.musicxml`, `.xml`, `.mxl` or `.mid`. A MIDI score has no slurs, words or pedal marks: the strength of its notes stands for the dynamics. When it carries them, as score editors export it, it came as close to pianists as MusicXML on 7 unseen pieces; with every note equal, there are no dynamics to follow. It must be quantized, with its bars and beats in place; one played by hand is refused.

`breath.npz`, `repeats.npz`, `voicing.npz` and `foot.npz` are read from the folder of `phrases.pt`. Useful options: `--take N` for another interpretation, `--bpm N`, `--rubato`, `--dynamics`, `--pedal`. The rest are explained at the top of `tools/humanize-piano.py`.

The trained models are on [Hugging Face](https://huggingface.co/microbians/humanizer-piano-1.0), for non-commercial use. To train your own, see below.

## Train

Two datasets, both CC BY-NC-SA 4.0:

- [ASAP](https://github.com/fosfrancesco/asap-dataset), with its note alignments (`.match` files)
- [PianoCoRe](https://github.com/ilya16/PianoCoRe) 1.0, refined

```bash
PY=venv/bin/python; D=data
$PY tools/build-piano-data.py asap $D/asap.npz
$PY tools/split-waves.py $D/asap.npz $D/asap-phrases.npz $D/asap-notes.npz
$PY tools/build-pianocore-data.py pianocore asap $D/asap.npz $D/pianocore.npz 12
$PY tools/split-waves.py $D/pianocore.npz $D/pianocore-phrases.npz $D/pianocore-notes.npz
bash tools/train-all.sh <folder> $D models
```

`<folder>` holds `venv/`, `datasets/asap` and `datasets/pianocore`. Version 1.0 took about an hour and a half on an Apple silicon Mac, with a peak of 14 GB.

## How close it gets

Correlation with real pianists on 23 pieces kept out of training, before the melody and learnt pedal steps:

| Loudness | Tempo | Note length | Pedal |
|---|---|---|---|
| 0.51 | 0.46 | 0.41 | 0.28 |

The learnt pedal agrees with the pianist on 85% of the chords of unseen pieces. Version 1.0 was then trained on every piece, so it has no unseen ones left in these datasets.

Known limits: its softest notes are louder than a pianist's, it lifts the pedal too often in Chopin, and it does not play written trills or mordents.

## Violin

`match-soloist.py`, `imagine-soloist.py` and the other `soloist` tools are an earlier experiment that drives sampled violins. They need macOS and the Audio Unit host in `tools/plugin-host`.

## Licence

The code is MIT. Models trained on ASAP and PianoCoRe follow the licence of those datasets, CC BY-NC-SA 4.0. The Inter typeface of the web page is under the SIL Open Font License (`docs/fonts/OFL.txt`).
