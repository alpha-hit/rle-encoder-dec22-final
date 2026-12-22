"""Mask-Probed Run-Length Encoder (make.fun program/v1).

Reads one line of lowercase ASCII letters from the only file in
/input and writes its run-length encoding to the matching file in
/output, e.g. aaabbc becomes a3b2c1 (the count is always written,
even for a run of one).  With no /input file it reads stdin and
writes stdout instead.

CPU time is the score, so the encoder first probes three 256-byte
windows (start, middle, end) with one big-integer XOR: shifting the
sample by one byte and XORing leaves a zero byte exactly where two
neighbours are equal, so counting zero bytes in the mask gives the
adjacent-equal rate of the sample for a few C-level passes.  That
rate picks the cheapest of three strategies for the whole line:

* singles-heavy (under ~9% adjacent-equal): build the letter+"1"
  interleave with two C slice assignments, locate the few longer
  runs from the full-line XOR mask with bytes.find, patch their
  counts in place, zero the surplus bytes and delete the zeros
  with one translate pass;
* long runs (average run over ~16): walk run by run, measuring
  each run with bytes.lstrip on a small window that grows
  geometrically when a run fills it, so the per-byte work stays
  in C and Python only touches one iteration per run;
* everything else: a tight per-byte loop with a prebuilt
  letter+"1" table for the common single-letter run.

Only os is imported (it is already loaded at interpreter start);
in particular re is never imported, since importing it costs
milliseconds that a tight loop would need a large input to repay.
"""

import os

# PAIR[c] is the two output bytes for a run of one byte c, and
# SINGLE[c] is the one-byte bytes for c, indexed directly by the
# byte value so the tight loop needs no offset arithmetic.  The
# tables cover every byte value, not just a-z, so the encoder
# stays correct even if a test line strays outside lowercase.
PAIR = [bytes((c, 49)) for c in range(256)]
SINGLE = [bytes((c,)) for c in range(256)]
# COUNT[r] is the decimal bytes for a run length r under 100.
COUNT = [str(r).encode() for r in range(100)]
# A reusable block of zero bytes for blanking surplus interleave.
ZEROS = b"\x00" * 8192


def tight(data):
    """Encode bytes with a tight per-byte loop."""
    out = bytearray()
    extend = out.extend
    append = out.append
    pair = PAIR
    count = COUNT
    prev = -1
    run = 0
    for b in data:
        if b == prev:
            run += 1
        else:
            if run == 1:
                extend(pair[prev])
            elif run:
                append(prev)
                extend(count[run] if run < 100 else str(run).encode())
            prev = b
            run = 1
    if run == 1:
        extend(pair[prev])
    elif run:
        append(prev)
        extend(count[run] if run < 100 else str(run).encode())
    return bytes(out)


def patch(data, mask):
    """Encode a singles-heavy line using its adjacent-equal mask.

    mask[i] is zero exactly when data[i] == data[i + 1], so each
    group of zero bytes in the mask marks one run longer than one.
    Start from the interleave letter,1,letter,1,... (two C-level
    slice assignments), then for each longer run overwrite its
    first count byte(s) with the true count and zero the surplus
    interleave bytes; one translate pass deletes the zeros.
    """
    n = len(data)
    out = bytearray(2 * n)
    out[0::2] = data
    out[1::2] = b"1" * n
    count = COUNT
    zeros = ZEROS
    pos = mask.find(b"\x00")
    if pos == -1:
        return bytes(out)
    while pos != -1:
        # The run starts at pos; it ends where the mask stops
        # being zero, plus the final letter of the run.
        end = pos + 1
        while end < n - 1 and mask[end] == 0:
            end += 1
        end += 1
        run = end - pos
        start = 2 * pos + 1
        if run < 10:
            out[start] = 48 + run
            stop = start + 1
        else:
            digits = count[run] if run < 100 else str(run).encode()
            stop = start + len(digits)
            out[start:stop] = digits
        surplus = 2 * end - stop
        out[stop:2 * end] = zeros[:surplus] if surplus <= 8192 \
            else bytes(surplus)
        pos = mask.find(b"\x00", end - 1)
    return bytes(out).translate(None, delete=b"\x00")


def long_runs(data):
    """Encode a line whose runs are long on average.

    Each run is measured by lstrip-ing a window of the line: the
    bytes lstrip removes are exactly the run, counted in C.  The
    window starts at 256 bytes and grows geometrically only when
    a run fills it, so copying stays proportional to the run.
    Python runs one iteration per run, not per byte.
    """
    n = len(data)
    parts = []
    append = parts.append
    pair = PAIR
    single = SINGLE
    count = COUNT
    i = 0
    while i < n:
        c = data[i]
        letter = single[c]
        window = data[i:i + 256]
        run = len(window) - len(window.lstrip(letter))
        if run == 256 and i + run < n:
            step = 1024
            j = i + run
            while j < n:
                window = data[j:j + step]
                taken = len(window) - len(window.lstrip(letter))
                run += taken
                j += taken
                if taken < len(window):
                    break
                step *= 4
        if run == 1:
            append(pair[c])
        else:
            append(letter + (count[run] if run < 100
                             else str(run).encode()))
        i += run
    return b"".join(parts)


def mask_of(data):
    """Adjacent-equal mask: byte i is zero iff data[i] == data[i+1].

    The last mask byte is data[-1] itself (nonzero for letters),
    so zero bytes in the mask are exactly the equal adjacencies.
    """
    n = len(data)
    value = int.from_bytes(data, "little")
    return (value ^ (value >> 8)).to_bytes(n, "little")


def encode(data):
    """Return the run-length encoding of one line of letters."""
    n = len(data)
    if n < 64:
        return tight(data)
    if n >= 2048:
        # Probe start/middle/end windows; if the shape is clearly
        # mid-range, go straight to the tight loop and skip the
        # full-line mask entirely.
        sample = data[:256] + data[n // 2:n // 2 + 256] + data[-256:]
        equal = mask_of(sample).count(0)
        if 69 < equal < 720:
            return tight(data)
    mask = mask_of(data)
    equal = mask.count(0)
    if equal * 11 < n:
        # Under ~9% adjacent-equal: patching the few longer runs
        # beats touching every byte in Python.
        return patch(data, mask)
    if equal * 16 > n * 15:
        # Average run over ~16: measure runs with lstrip.
        return long_runs(data)
    return tight(data)


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as handle:
            data = handle.read()
        # Strip whatever line end is present (LF, CRLF, or none).
        data = data.rstrip(b"\r\n")
        stem = name[:-3] if name.endswith(".in") else name
        with open("/output/" + stem + ".out", "wb") as handle:
            handle.write(encode(data) + b"\n")
    else:
        chunks = []
        while True:
            chunk = os.read(0, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        data = b"".join(chunks).rstrip(b"\r\n")
        os.write(1, encode(data) + b"\n")


if __name__ == "__main__":
    main()
