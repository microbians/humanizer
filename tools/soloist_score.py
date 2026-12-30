"""Read the single line a soloist plays, with its bowing slurs, from MuseScore or MusicXML files."""
import re
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path

import numpy as np
import partitura.score as score_types

from piano_score import DYNAMIC_LEVELS, SCORE_FIELDS, load_part, read_score

BOW_FIELDS = ("slurred", "slur_starts", "slur_ends", "rest_before")  # follow SCORE_FIELDS in every row
QUARTERS = {"whole": 4, "half": 2, "quarter": 1, "eighth": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625}
MARK_NAMES = {"sforzato": "accent", "accent": "accent", "marcato": "strong-accent", "staccato": "staccato",
              "staccatissimo": "staccatissimo", "tenuto": "tenuto", "portato": "detached-legato"}
COLUMN = {name: i for i, name in enumerate((*SCORE_FIELDS, *BOW_FIELDS))}
SHORTEST_MATCH = 6  # notes in a row that identify a place of the score


def mark_name(text):
    text = text.lower()
    return next((ours for theirs, ours in MARK_NAMES.items() if theirs in text), None)


def read_musescore(path):
    """Rows of the first staff's first voice; tied notes are one. Onsets and durations in quarters."""
    with zipfile.ZipFile(path) as packed:
        name = next(n for n in packed.namelist() if n.endswith(".mscx"))
        root = ElementTree.fromstring(packed.read(name))
    staff = next(s for s in root.iter("Staff") if s.find("Measure") is not None)
    rows, slur_moves, hairpins, level, now, meter = [], [], {}, None, 0.0, 4.0
    for measure in staff.findall("Measure"):
        start, ratios, ratio = now, {}, 1.0
        items = list(measure.find("voice") if measure.find("voice") is not None else measure)
        sign = next((i for i in items if i.tag == "TimeSig"), None)
        if sign is not None:
            meter = 4 * int(sign.findtext("sigN")) / int(sign.findtext("sigD"))
        length = meter
        if measure.get("len"):
            top, bottom = map(int, measure.get("len").split("/"))
            length = 4 * top / bottom
        for item in items:
            if item.tag == "Tuplet":
                ratio = int(item.findtext("normalNotes")) / int(item.findtext("actualNotes"))
                ratios[item.get("id")] = ratio
            elif item.tag == "endTuplet":
                ratio = 1.0
            elif item.tag == "Dynamic" and item.findtext("subtype") in DYNAMIC_LEVELS:
                level = DYNAMIC_LEVELS[item.findtext("subtype")]
            elif item.tag == "HairPin":
                hairpins[item.get("id")] = [now, None, -1 if item.findtext("subtype") in ("1", "3") else 1]
            elif item.tag == "endSpanner" and item.get("id") in hairpins:
                hairpins[item.get("id")][1] = now
            elif item.tag == "Spanner" and item.get("type") == "HairPin":
                if item.find("next") is not None:
                    way = -1 if item.findtext("HairPin/subtype") in ("1", "3") else 1
                    hairpins[f"open{now}"] = [now, None, way]
                else:
                    unfinished = [h for h in hairpins.values() if h[1] is None]
                    if unfinished:
                        unfinished[-1][1] = now
            elif item.tag in ("Chord", "Rest"):
                kind = item.findtext("durationType")
                dots = int(item.findtext("dots") or 0)
                span = length if kind == "measure" else QUARTERS[kind] * (2 - 0.5 ** dots)
                if kind != "measure":
                    span *= ratios.get(item.findtext("Tuplet"), ratio if item.find("Tuplet") is None and "endTuplet" in {i.tag for i in items} else 1.0)
                grace = any(re.match("acciaccatura|appoggiatura|grace", child.tag) for child in item)
                if grace:
                    span = 0.0
                if item.tag == "Chord":
                    for slur in item.findall("Slur"):
                        slur_moves.append((len(rows), slur.get("type") == "start"))
                    for spanner in item.findall("Spanner"):
                        if spanner.get("type") == "Slur":
                            slur_moves.append((len(rows), spanner.find("next") is not None))
                    note = max(item.findall("Note"), key=lambda n: int(n.findtext("pitch")))
                    tied = note.find("endSpanner") is not None or any(
                        s.get("type") == "Tie" and s.find("prev") is not None for s in note.findall("Spanner"))
                    pitch = int(note.findtext("pitch"))
                    if tied and rows and rows[-1][COLUMN["pitch"]] == pitch:
                        rows[-1][COLUMN["duration"]] += span
                        slur_moves = [(min(i, len(rows) - 1), way) if i == len(rows) else (i, way) for i, way in slur_moves]
                    else:
                        row = np.zeros(len(COLUMN), np.float32)
                        row[COLUMN["onset"]], row[COLUMN["duration"]], row[COLUMN["pitch"]] = now, span, pitch
                        row[COLUMN["measure_phase"]] = (now - start) / length
                        row[COLUMN["downbeat"]] = now == start
                        row[COLUMN["on_beat"]] = abs(now - start - round(now - start)) < 1e-3
                        row[COLUMN["dynamic"]], row[COLUMN["has_dynamic"]] = level or 0, level is not None
                        row[COLUMN["staff"]], row[COLUMN["grace"]] = 1, grace
                        row[COLUMN["fermata"]] = any("ermata" in "".join(c.itertext()) for c in item)
                        for mark in item.findall("Articulation"):
                            ours = mark_name("".join(mark.itertext()))
                            if ours:
                                row[COLUMN[ours]] = 1
                        rows.append(row)
                now += span
        now = start + length
    table = np.array(rows)
    for begin, end, way in hairpins.values():
        inside = (table[:, 0] >= begin - 1e-3) & (table[:, 0] <= (end if end is not None else begin + 4) + 1e-3)
        table[inside, COLUMN["hairpin"]] += way
    return with_bowing(table, slur_moves)


def read_musicxml(path):
    part = load_part(path)
    for k, note in enumerate(part.iter_all(score_types.GenericNote, include_subclasses=True)):
        note.id = note.id or f"unnamed{k}"  # some files give no ids, and everything is looked up by them
    ids, table = read_score(part)
    table = np.pad(table, ((0, 0), (0, len(BOW_FIELDS))))
    order = np.lexsort((-table[:, 2], np.round(table[:, 0], 4)))
    place = {ids[old]: new for new, old in enumerate(order)}
    moves = [(place[n.id], way) for n in part.notes_tied if n.id in place
             for way, slurs in ((False, n.slur_stops), (True, n.slur_starts)) for _ in slurs]
    return with_bowing(table[order], sorted(moves))


def with_bowing(table, slur_moves):
    """Fill BOW_FIELDS. A note is slurred when the bow does not turn before it."""
    starts, ends = np.zeros(len(table), int), np.zeros(len(table), int)
    for index, opens in slur_moves:
        if index < len(table):
            (starts if opens else ends)[index] += 1
    open_before = np.cumsum(np.concatenate([[0], (starts - ends)[:-1]])).clip(0)
    finish = np.concatenate([[table[0, 0]], np.maximum.accumulate(table[:, 0] + table[:, 1])[:-1]])
    table[:, COLUMN["slurred"]] = open_before > 0
    table[:, COLUMN["slur_starts"]], table[:, COLUMN["slur_ends"]] = starts > 0, ends > 0
    table[:, COLUMN["rest_before"]] = np.clip(table[:, 0] - finish, 0, 4)
    return table


def read(path):
    return read_musescore(path) if Path(path).suffix == ".mscz" else read_musicxml(path)


def follow(table, pitches):
    """For every played note its row in the score, -1 when not found; repeats and first endings are followed."""
    written = table[:, COLUMN["pitch"]].astype(int)
    rows, at, i = np.full(len(pitches), -1), 0, 0
    while i < len(pitches):
        runs = np.zeros(len(written), int)
        for start in np.flatnonzero(written == pitches[i]):
            size = min(len(written) - start, len(pitches) - i)
            differs = np.flatnonzero(written[start:start + size] != pitches[i:i + size])
            runs[start] = differs[0] if len(differs) else size
        best = runs.max()
        if best < min(SHORTEST_MATCH, len(pitches) - i):
            i += 1
            continue
        candidates = np.flatnonzero(runs >= min(best, 24))
        start = candidates[np.argmin(np.abs(candidates - at))]  # the nearest continuation
        size = runs[start]
        rows[i:i + size] = np.arange(start, start + size)
        i, at = i + size, start + size
    return rows
