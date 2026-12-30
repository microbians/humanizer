"""What the words of a score ask for (tempo, character, pedal) and how pianists answer them.

The amounts were measured on 71 ASAP scores that hold such words, against the bars just before each word.
Only what the model does not already do by itself is added.
"""
import re
from collections import namedtuple

import numpy as np
import partitura.score as score_types

from piano_score import DYNAMIC_LEVELS, SCORE_FIELDS

# kind: number (a written metronome change), slowing, fading, hurrying, reset, level, character
Word = namedtuple("Word", "beat kind length loudness wider text")

WORDS = (  # pattern, kind, log2 of note length, loudness (velocity), how much wider the nuances get
    (r"sans ralentir", None, 0, 0, 1),
    (r"\brite?n|\bri?tenu", "slowing", 0.28, -6, 1),
    (r"\brit(ar|\b|\.)|\brall|slentando|ralentir|allarg|slarg", "slowing", 0.31, -6, 1),
    (r"smorz|calando|morend|perdend", "fading", 0.10, -9, 1),
    (r"accel|string|stretto|affrett", "hurrying", -0.33, 0, 1),
    (r"a tempo|tempo i\b|tempo primo|im tempo|erstes tempo|^tempo$", "reset", 0, 0, 1),
    (r"meno (mosso|allegro|vivo|presto)|più (lento|moderato|tranquillo)|plus lent|langsamer", "level", 0.50, -8, 1),
    (r"più (mosso|allegro|animato|presto|vivo|agitato|stretto)|schneller|plus vite", "level", -0.30, 0, 1),
    (r"animat|con anima", "level", -0.18, 0, 1),
    # fewer than four scores, or no agreement between them: a small amount taken from what the word means
    (r"agitat", "level", -0.10, 0, 1.15),
    (r"ap+as+ion|con passione", "character", 0, 0, 1.2),
    (r"con (fuoco|brio)|energico|con forza|risoluto", "character", -0.10, 0, 1.15),
    (r"sotto voce|mezza voce", "character", 0, -8, 0.9),
    (r"tranquil", "character", 0, -4, 0.85),
    (r"dolc|delicat|teneram|cantab|espress|leggier|scherz|grazioso", "character", 0, 0, 1),
)
QUARTERS = {"q": 1, "q.": 1.5, "h": 2, "h.": 3, "e": 0.5, "e.": 0.75}
FOLLOWED = 0.95  # share of a written change of tempo that pianists make
BREATH = 0.42  # log2 of note length in the last quarter before a new character
CLIMAX = 2.0  # times larger just before the tempo returns
RETURN_WITHIN = 12  # quarters; a slowing that finds "a tempo" sooner grows until there
SLOWING, HURRYING, SETTLING, FADING, WIDE = 5, 12, 4, 8, 16  # quarters each lasts when nothing stops it
MOST, MOST_SECTION = 0.9, 2.0  # log2; largest correction for a word, for a written tempo


def amount(text):
    """How much of a word is asked for: poco, molto."""
    return 0.5 if re.search(r"\bpoco (?!a poco)|un peu", text) else 1.3 if re.search(r"molto|assai|sempre più", text) else 1.0


def quarters_per_beat(part):
    at = part.inv_beat_map([0.0, 1.0])
    return float(np.diff(part.quarter_map(at))[0])


def read_words(part):
    """(words sorted by beat, written tempo at the start in quarters per minute or None)"""
    numbers = sorted((float(part.beat_map(t.start.t)), t.bpm * QUARTERS.get(t.unit or "q", 1)) for t in part.iter_all(score_types.Tempo))
    words = [Word(b, "number", -FOLLOWED * np.log2(tempo / numbers[0][1]), 0, 1, f"{tempo:.0f}")  # against the start
             for k, (b, tempo) in enumerate(numbers) if not k or abs(tempo / numbers[k - 1][1] - 1) > 0.02]
    seen = set()
    for mark in [*part.iter_all(score_types.Direction, include_subclasses=True), *part.iter_all(score_types.Words)]:
        text = re.sub(r"\s+", " ", str(getattr(mark, "raw_text", None) or getattr(mark, "text", None) or "").lower().strip())
        beat = float(part.beat_map(mark.start.t))
        for pattern, kind, length, loudness, wider in WORDS:
            if re.search(pattern, text):
                if kind and (round(beat, 2), kind) not in seen:
                    seen.add((round(beat, 2), kind))
                    size = amount(text)
                    words.append(Word(beat, kind, length * size, loudness * size, wider, text))
                break
    return sorted(words, key=lambda word: word.beat), numbers[0][1] if numbers else None


def set_tempos(part, words, start_bpm, asked=()):
    """The words with their tempos counted from start_bpm. asked: [(bar, quarters per minute)], each one valid until the
    next asked and stronger than the numbers in between, which are often playback values nobody printed."""
    bars = {m.number: float(part.beat_map(m.start.t)) for m in part.iter_all(score_types.Measure)}
    missing = [bar for bar, _ in asked if bar not in bars]
    if missing:
        raise SystemExit(f"the score has no bar {missing[0]}")
    given = sorted((bars[bar], bpm) for bar, bpm in asked)
    first = given[0][0] if given else np.inf
    kept = [w._replace(length=-FOLLOWED * np.log2(float(w.text) / start_bpm) if w.beat > 0 else 0.0) if w.kind == "number" else w
            for w in words if w.kind != "number" or w.beat < first - 1e-3]
    own = [Word(beat, "number", -np.log2(bpm / start_bpm), 0, 1, f"{bpm:.0f}") for beat, bpm in given]
    return sorted([*kept, *own], key=lambda word: word.beat)


def write_dynamics(part, table, asked):
    """Put in the table the levels a score file lacks. asked: [(bar, level)], bar 28.5 being the middle of bar 28.

    Each one lasts until the next, asked or written."""
    bars = {m.number: (float(part.beat_map(m.start.t)), float(part.beat_map(m.end.t))) for m in part.iter_all(score_types.Measure)}
    level, known = SCORE_FIELDS.index("dynamic"), SCORE_FIELDS.index("has_dynamic")
    places = []
    for bar, name in asked:
        if int(bar) not in bars or name not in DYNAMIC_LEVELS:
            raise SystemExit(f"cannot write {name} in bar {bar}")
        begin, end = bars[int(bar)]
        places.append((begin + (bar - int(bar)) * (end - begin), DYNAMIC_LEVELS[name]))
    places.sort()
    changed = table[1:, 0][np.abs(np.diff(table[:, level])) + np.abs(np.diff(table[:, known])) > 0]
    for k, (begin, value) in enumerate(places):
        stops = [b for b, _ in places[k + 1:k + 2]] + list(changed[changed > begin + 1e-3][:1])
        inside = (table[:, 0] >= begin - 1e-3) & (table[:, 0] < min(stops, default=np.inf) - 1e-3)
        table[inside, level], table[inside, known] = value, 1


def melody_span(part, asked):
    """(first beat, last beat, who) from "21-41=long", both bars included."""
    bars, who = asked.split("=")
    first, last = map(int, bars.split("-"))
    beats = {m.number: (float(part.beat_map(m.start.t)), float(part.beat_map(m.end.t))) for m in part.iter_all(score_types.Measure)}
    if first not in beats or last not in beats or who not in ("long", "left", "right"):
        raise SystemExit(f"cannot place the melody {asked}")
    return beats[first][0], beats[last][1], who


def slur_spans(part):
    """(first beat, last beat, staff) of every slur."""
    return [(float(part.beat_map(slur.start.t)), float(part.beat_map(slur.end.t)), slur.start_note.staff or 1)
            for slur in part.iter_all(score_types.Slur) if slur.start and slur.end and slur.start_note is not None]


def pedal_marks(part):
    """(spans of written pedal, spans marked without pedal), in beats."""
    spans = [(float(part.beat_map(mark.start.t)), float(part.beat_map(mark.end.t)) if mark.end else float(part.beat_map(mark.start.t)) + 2)
            for mark in part.iter_all(score_types.SustainPedalDirection)]
    said = sorted((float(part.beat_map(mark.start.t)), str(getattr(mark, "raw_text", None) or getattr(mark, "text", None) or "").lower())
                  for mark in [*part.iter_all(score_types.Direction, include_subclasses=True), *part.iter_all(score_types.Words)])
    last = float(part.beat_map(part.last_point.t)) + 1
    without = [(beat, min([b for b, text in said if b > beat and "ped" in text] + [b for b, _ in spans if b > beat] + [last]))
               for beat, text in said if re.search(r"senza (il )?ped", text)]
    return spans, without


def top_up(wanted, done, most=MOST):
    """What is missing to reach `wanted`, never pulling back a performer who already does more."""
    return np.where(wanted >= 0, np.clip(wanted - done, 0, most), np.clip(wanted - done, -most, 0))


def follow_words(words, onsets, tempo, loudness, dynamic, quarters=1.0):
    """(tempo, loudness, width) per chord to add, add and multiply.

    tempo: log2 of note length and loudness: velocity, as the model has them; dynamic: written level."""
    extra, louder, width = np.zeros(len(onsets)), np.zeros(len(onsets)), np.ones(len(onsets))
    steady = [w for w in words if w.kind in ("number", "reset", "level")]
    stops = [w.beat for w in steady]
    settled = np.zeros(len(onsets))  # the level each section is asked to have
    written = 0.0
    first = np.median(tempo[onsets < (stops[0] if stops else np.inf)]) if len(tempo) and (onsets < (stops[0] if stops else np.inf)).any() else np.median(tempo)
    numbered = [w.beat for w in words if w.kind == "number"]
    for word, end in zip(steady, [*stops[1:], np.inf]):
        inside = (onsets >= word.beat - 1e-3) & (onsets < end - 1e-3)
        if word.kind == "number":
            written = word.length
        relative = word.length if word.kind == "level" and not any(abs(word.beat - n) < 1 for n in numbered) else 0.0
        settled[inside] = written + relative
        if inside.any() and settled[inside][0]:
            extra[inside] += top_up(settled[inside][0], np.median(tempo[inside]) - first, MOST_SECTION)
    for word in words:
        x = (onsets - word.beat) * quarters
        now = tempo + extra  # what earlier words already changed counts as done
        before = (x >= -8) & (x < -0.01)
        usual = np.median(now[before]) if before.any() else first
        near = lambda mask: np.array([now[mask & (np.abs(x - at) <= 0.5)].mean() for at in x[mask]]) - usual
        later = [(s - word.beat) * quarters for s in stops if s > word.beat + 1e-3]
        stop = later[0] if later else np.inf
        if word.kind == "slowing":
            returns = stop <= RETURN_WITHIN
            reach = stop if returns else min(SLOWING, stop)
            during = (x >= -0.01) & (x < reach - 0.01)
            if during.any():
                peak = word.length * CLIMAX if returns else word.length
                extra[during] += top_up(0.08 + (peak - 0.08) * (x[during].clip(0) / reach) ** 1.5, near(during))
            after = (x >= reach - 0.01) & (x < min(reach + SETTLING, stop) - 0.01)
            if after.any():
                extra[after] += top_up(word.length / 2 * (1 - (x[after] - reach) / SETTLING).clip(0), near(after))
        elif word.kind == "hurrying":
            during = (x >= -0.01) & (x < min(stop, HURRYING + SETTLING) - 0.01)
            if during.any():
                shape = np.interp(x[during], [0, HURRYING, HURRYING + SETTLING], [0, 1, 0])
                extra[during] += top_up(word.length * shape, np.median(now[during]) - usual)
        if word.kind in ("level", "character"):
            breath = (x >= -1.01) & (x < -0.01)
            if breath.any():
                extra[breath] = np.maximum(extra[breath], top_up(np.full(breath.sum(), BREATH), near(breath)))
        if word.kind == "character" and word.length:
            during = (x >= -0.01) & (x < min(WIDE, stop) - 0.01)
            if during.any():
                extra[during] += top_up(word.length, np.median(now[during]) - usual)
        span = min(FADING if word.kind in ("slowing", "fading") else WIDE, stop)
        during = (x >= -0.01) & (x < span - 0.01)
        if not during.any():
            continue
        width[during] = word.wider if word.wider != 1 else width[during]
        said = before.any() and abs(dynamic[during].mean() - dynamic[before].mean()) >= 0.4
        if word.loudness and not said and before.any():
            fall = min(0.0, word.loudness - (loudness[during].mean() - loudness[before].mean()))
            louder[during] += fall * (np.clip(x[during] / 4, 0, 1) if word.kind in ("slowing", "fading") else 1)
    return extra, louder, width
