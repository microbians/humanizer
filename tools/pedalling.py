"""Where the foot changes: it holds a harmony, clears it when the next one would blur, and breathes between phrases.

The changes of a whole piece are chosen together: each stretch under one pedal costs what it blurs, and each
change costs less where pianists make theirs (new bass, bar line, new phrase). Tuned on ASAP: on new pieces it
changes where a pianist does as often as another pianist would. What the composer wrote comes first.
"""
import numpy as np

from piano_score import SCORE_FIELDS, chord_index

FIELD = {name: k for k, name in enumerate(SCORE_FIELDS)}
CHANGE = 1.2  # cost of a change with no reason
REASONS = {"bass": 0.6, "downbeat": 1.2, "phrase": 0.8, "beat": 0.6}  # what each one takes off
SEMITONE, TONE = 0.35, 0.12  # blur of two pitch classes ringing together
LOW, LOW_WEIGHT = 55, 1.0  # weight of a clash below this pitch
LONGEST, LONGEST_SECONDS = 72, 7.0  # chords and seconds under one pedal
REST_SECONDS = 0.25
LONG_NOTE = 1.9  # times the notes around: where a phrase comes to rest
FORBIDDEN = 50.0  # cost of a change inside a pedal the composer wrote
MUDDY = 1.6  # blur at which the foot lets go halfway and catches again
DOWN, UP, HALF = 127, 0, 52
LEVEL = -0.1  # the wish from which most pianists hold it (foot_model.py); the same between written pedals, where they keep pedalling
DRY = 0.45  # staccato asks for less pedal, it does not forbid it
TOUCH, TOUCH_SECONDS = 0.5, 0.3  # how far under the level the foot still gives short touches, as in Haydn; and their length
PHRASE_SHARE = 0.4  # how much the wish of the whole phrase counts against that of the stretch
PIECE_SHARE = 0.3  # how much a doubtful passage follows the rest of the piece
BREATH = 0.06  # seconds before a new phrase in which the foot is already up

# share of the time pianists hold the pedal in each composer, over the ASAP pieces kept for training
HABIT = {"bach": 0.17, "haydn": 0.17, "mozart": 0.30, "beethoven": 0.45, "liszt": 0.60, "schubert": 0.69, "chopin": 0.70,
         "schumann": 0.74, "brahms": 0.95, "rachmaninoff": 0.95, "debussy": 0.96, "scriabin": 0.98}


def habit_of(composer):
    return next((share for name, share in HABIT.items() if name in (composer or "").lower()), None)


def read_chords(table, struck):
    onsets, chord = chord_index(table[:, 0])
    size = len(onsets)
    bass, end = np.full(size, 200.0), np.zeros(size)
    np.minimum.at(bass, chord, table[:, 2])
    np.maximum.at(end, chord, table[:, 0] + table[:, 1])
    ended = np.maximum.accumulate(end)
    share = lambda name: np.bincount(chord, table[:, FIELD[name]] > 0) / np.bincount(chord)
    gaps = np.append(np.diff(struck), 1.5)
    usual = np.array([np.median(gaps[max(0, k - 6):k + 7]) for k in range(size)])
    pace = np.append(np.diff(struck) / np.maximum(np.diff(onsets), 1e-3), 0.5)
    silence = np.append((onsets[1:] - ended[:-1]) * pace[:-1], 0)  # seconds of written rest after each chord
    lowest = np.array([bass[max(0, k - 4):k + 4].min() for k in range(size)])
    before = lambda mask: np.insert(mask[:-1], 0, True)
    phrase = before((silence > REST_SECONDS) | (gaps > LONG_NOTE * usual) | (share("fermata") > 0))
    return {"onsets": onsets, "chord": chord, "silence": silence, "end": ended, "pace": pace, "phrase": phrase,
            "bass": (np.diff(bass, prepend=0) != 0) & (bass < 60) & (bass <= lowest + 3),
            "downbeat": share("downbeat") > 0.4, "beat": share("on_beat") > 0.4, "dry": share("staccato") + share("staccatissimo") > 0.4}


def changes(table, struck, marks=()):
    """(first chord of every stretch held by one pedal, what read_chords found)"""
    seen = read_chords(table, struck)
    size = len(struck)
    toll = np.full(size, CHANGE)
    for name, mask in {**{n: seen[n] for n in ("bass", "downbeat", "phrase")}, "beat": seen["beat"] & ~seen["downbeat"]}.items():
        toll -= REASONS[name] * mask
    toll = np.maximum(toll, 0.05)
    for press, release in marks:
        first, last = np.searchsorted(seen["onsets"], [press - 1e-3, release - 1e-3])
        toll[first + 1:last] = FORBIDDEN
        toll[first:first + 1] = toll[last:last + 1] = -FORBIDDEN
    pitches = [[] for _ in range(size)]
    for pitch, k in zip(table[:, 2].astype(int), seen["chord"]):
        pitches[k].append(pitch)
    masks = [sum(1 << p for p in {q % 12 for q in ps}) for ps in pitches]
    weight = [LOW_WEIGHT if min(ps) < LOW else 1.0 for ps in pitches]
    turn = lambda m, by: ((m << by) | (m >> (12 - by))) & 4095
    close = [turn(m, 1) | turn(m, 11) for m in range(4096)]
    near = [turn(m, 2) | turn(m, 10) for m in range(4096)]
    bits = [bin(m).count("1") for m in range(4096)]
    best, came = np.full(size + 1, np.inf), np.zeros(size + 1, int)
    best[0] = 0
    for start in range(size):
        held, blur, base = 0, 0.0, best[start] + toll[start]
        for k in range(start, min(size, start + LONGEST)):
            if k > start and struck[k] - struck[start] > LONGEST_SECONDS:
                break
            fresh = masks[k]
            blur += weight[k] * (SEMITONE * bits[fresh & close[held]] + TONE * bits[fresh & near[held]])
            held |= fresh
            if base + blur < best[k + 1]:
                best[k + 1], came[k + 1] = base + blur, start
    starts, k = [], size
    while k > 0:
        k = came[k]
        starts.append(k)
    seen["blur"] = lambda k, held: weight[k] * (SEMITONE * bits[masks[k] & close[held]] + TONE * bits[masks[k] & near[held]])
    seen["masks"] = masks
    return np.array(starts[::-1]), seen


def foot(table, struck, wish, amount=1.0, marks=(), silent=()):
    """(seconds, 0-127) pedal moves.

    wish: how much pianists would want pedal at each chord, -1 to 1. amount: 1 as learnt, more or less than that.
    marks: (press, release) beats written by the composer. silent: (from, to) beats marked without pedal."""
    starts, seen = changes(table, struck, marks)
    size, onsets = len(struck), seen["onsets"]
    ends = np.append(starts[1:], size)
    phrase = np.cumsum(seen["phrase"])
    of_phrase = (np.bincount(phrase, wish) / np.maximum(np.bincount(phrase), 1))[phrase]
    level = LEVEL + (1 - amount)
    wish = (1 - PIECE_SHARE) * wish + PIECE_SHARE * wish.mean()
    written, banned = np.zeros(size, bool), np.zeros(size, bool)
    for mask, spans in ((written, marks), (banned, silent)):
        for begin, end in spans:
            mask[(onsets >= begin - 1e-3) & (onsets < end - 1e-3)] = True
    light = wish.mean() < level  # a piece of little pedal, where the foot only touches
    moves, down = [(0.0, UP)], False
    for start, end in zip(starts, ends):
        inside = slice(start, end)
        want = (1 - PHRASE_SHARE) * wish[inside].mean() + PHRASE_SHARE * of_phrase[inside].mean() - DRY * seen["dry"][inside].mean() - level
        wanted = written[start] or (want > 0 and not banned[start])
        touch = light and not wanted and want > -TOUCH and not banned[start] and (seen["bass"][start] or seen["downbeat"][start] or seen["beat"][start])
        now, gap = struck[start], struck[min(start + 1, size - 1)] - struck[start] or 1.0
        if down:
            early = BREATH if seen["phrase"][start] else 0.0
            moves.append((max(now - early, moves[-1][0] + 0.01) if early else now + min(0.02, gap * 0.1), UP))
        down = bool(wanted)
        if touch:  # only colours the start of the harmony
            until = struck[end] if end < size else now + 1
            press = now + min(0.03, gap * 0.2)
            moves += [(press, DOWN), (press + min(TOUCH_SECONDS, 0.5 * (until - now)), UP)]
        if not down:
            continue
        moves.append((now + min(0.02, gap * 0.1) + min(0.09, gap * 0.4), DOWN))
        held, blur = seen["masks"][start], 0.0
        for k in range(start + 1, end):
            blur += seen["blur"](k, held)
            held |= seen["masks"][k]
            if blur > MUDDY:
                room = min(0.1, (struck[k + 1] - struck[k] if k + 1 < size else 0.3) * 0.5)
                moves += [(struck[k], HALF), (struck[k] + room, DOWN)]
                held, blur = seen["masks"][k], 0.0
        rest = seen["silence"][end - 1]
        if rest > REST_SECONDS and end < size and not written[end - 1]:
            moves.append((struck[end] - rest, UP))
            down = False
    return [*moves, (struck[-1] + 2.5, UP)]
