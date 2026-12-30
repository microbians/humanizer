"""Bars longer than their time signature, put right before anything reads the score.

Some files count one silence twice, as a printed rest and again as a hidden one, so everything after it drifts
off the beat (Kreisleriana 1, bars 33-53: 2.375 beats instead of 2). Or both hands share one voice, and the note
that should sound with the end of a figure waits for it. A bar is only touched when undoing this makes it fit;
otherwise it stays as it is.
"""
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

SAME = 0.02  # beats


def xml_tree(path):
    """The MusicXML of a score, compressed (.mxl) or not."""
    if Path(path).suffix.lower() != ".mxl":
        return ET.parse(path)
    with zipfile.ZipFile(path) as packed:
        name = next(n for n in packed.namelist() if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF"))
        with packed.open(name) as file:
            return ET.parse(file)


def number(element, tag):
    return int(float(element.findtext(tag) or 0))


def timed(measure):
    """[(time, element)] of a bar, its backups and forwards already followed."""
    now, last, found = 0, 0, []
    for element in measure:
        if element.tag in ("backup", "forward"):
            now += number(element, "duration") * (1 if element.tag == "forward" else -1)
        elif element.tag == "note":
            together = element.find("chord") is not None
            last = last if together else now
            found.append((last, element))
            now += 0 if together or element.find("grace") is not None else number(element, "duration")
        else:
            found.append((now, element))
    return found


def is_rest(element):
    return element.find("rest") is not None


def repeated_silence(line):
    """{time of a note: what to take out before it} for one voice, as [(time, note)]."""
    cut, shown, hidden, shifts = 0, 0, 0, {}
    for time, note in line:
        if is_rest(note):
            if note.get("print-object") == "no":
                hidden += number(note, "duration")
            else:
                shown += number(note, "duration")
        else:
            cut += min(shown, hidden)
            shown = hidden = 0
            shifts[time] = cut
    return shifts


def shared_voice(line, shifts, length):
    """The shifts of a voice that still overflows by one note: from its widest leap on, it sounds with what came before."""
    sounding = [(time, note) for time, note in line if not is_rest(note) and note.find("chord") is None]
    over = max(time - shifts[time] + number(note, "duration") for time, note in sounding) - length
    joined = [(abs(height(b) - height(a)), later) for (time, a), (later, b) in zip(sounding, sounding[1:])
              if time + number(a, "duration") == later and number(a, "duration") == over]
    if over <= 0 or not joined:
        return shifts
    leap = max(joined)[1]
    return {time: cut + over * (time >= leap) for time, cut in shifts.items()}


def height(note):
    pitch = note.find("pitch")
    return 12 * number(pitch, "octave") + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[pitch.findtext("step")] + number(pitch, "alter")


def ways_to_fit(lines, length):
    """Shifts per voice to try, from the least change to the most."""
    yield {voice: dict.fromkeys((time for time, note in line if not is_rest(note)), 0) for voice, line in lines.items()}
    shifts = {voice: repeated_silence(line) for voice, line in lines.items()}
    yield shifts
    yield {voice: shared_voice(line, shifts[voice], length) if shifts[voice] else {} for voice, line in lines.items()}


def place(notes, shifts, length):
    """{old time: new time}, or None when they do not fit or notes of two voices struck together would part."""
    moved = {}
    for time, note in notes:
        if not is_rest(note):
            new = time - shifts[note.findtext("voice")][time]
            if new + number(note, "duration") > length or moved.setdefault(time, new) != new:
                return None
    return moved


def mend_bar(measure, length):
    """True when the bar was too long and now fits."""
    found = timed(measure)
    notes = [(time, e) for time, e in found if e.tag == "note"]
    if max((time + number(e, "duration") for time, e in notes), default=0) <= length:
        return False
    lines = {}
    for time, note in notes:
        lines.setdefault(note.findtext("voice"), []).append((time, note))
    moved = next((m for m in (place(notes, shifts, length) for shifts in ways_to_fit(lines, length)) if m is not None), None)
    if moved is None:
        return False
    placed = [(moved[time] if e.tag == "note" else time, e) for time, e in found if e.tag != "note" or not is_rest(e)]
    olds = sorted(moved)
    now = 0
    for element in list(measure):
        measure.remove(element)

    def go(to):
        nonlocal now
        if to != now:
            step = ET.SubElement(measure, "forward" if to > now else "backup")
            ET.SubElement(step, "duration").text = str(abs(to - now))
            now = to

    for time, element in placed:
        if element.tag != "note":
            before = [old for old in olds if old <= time]
            time = min(time - (before[-1] - moved[before[-1]] if before else 0), length)
        if element.find("chord") is None:
            go(time)
        measure.append(element)
        if element.tag == "note" and element.find("chord") is None and element.find("grace") is None:
            now += number(element, "duration")
    go(length)
    return True


def mended(path):
    """The score as an XML tree with its long bars put right, or None when there was nothing to mend."""
    tree, count = xml_tree(path), 0
    for part in tree.getroot().iter("part"):
        divisions, beats = 1, 4.0
        for measure in part.iter("measure"):
            divisions = number(measure, "attributes/divisions") or divisions
            upper, lower = measure.findtext("attributes/time/beats"), measure.findtext("attributes/time/beat-type")
            if upper and lower and upper.isdigit():
                beats = int(upper) * 4 / int(lower)
            count += mend_bar(measure, round(beats * divisions))
    return tree if count else None


def read_mended(path, read):
    """read(path) of the mended score."""
    tree = mended(path)
    if tree is None:
        return read(str(path))
    with tempfile.NamedTemporaryFile(suffix=".musicxml") as file:
        tree.write(file, encoding="utf-8", xml_declaration=True)
        file.flush()
        return read(file.name)


def moved_onsets(onsets, names, before, after):
    """Onsets of a performance matched to the file as it was, moved to the mended score.

    names: written id of each note. before, after: {id: onset} in each reading. Repeats are already unfolded in
    `onsets`, so it is the gaps between notes that change."""
    order = np.argsort(onsets, kind="stable")
    result, now = np.array(onsets, float), None
    for k, j in zip(order, order[1:]):
        now = result[k] if now is None else now
        gap = onsets[j] - onsets[k]
        a, b = names[k], names[j]
        if abs(before[b] - before[a] - gap) < SAME:
            gap = after[b] - after[a]
        now += gap
        result[j] = now
    return result
