"""Independent Python implementation of the literature-rng/v1 streams.

It produces stream-vectors.json, which the TypeScript tests must reproduce.

    python stream_vectors.py            check the committed vectors
    python stream_vectors.py --write    regenerate them

The seeds below are public test values and must never generate a dataset.
"""

import hashlib
import json
import pathlib
import struct
import sys

VERSION = "literature-rng/v1"
SEED_A = "00" * 32
SEED_B = bytes(range(32)).hex()


def key(seed, corpus, scope, index, stream, seat):
    text = "|".join(
        [VERSION, seed, f"{corpus}/{scope}", str(index), stream,
         "-" if seat is None else str(seat)]
    )
    return hashlib.sha256(text.encode()).digest()


def word_iterator(stream_key, position, sub_position):
    block = 0
    while True:
        counter = (position << 32) + (sub_position << 8) + block
        digest = hashlib.sha256(stream_key + struct.pack(">Q", counter)).digest()
        yield from struct.unpack(">8I", digest)
        block += 1


def bounded(words, bound):
    if bound == 1:
        return 0
    limit = (2**32 // bound) * bound
    while True:
        word = next(words)
        if word < limit:
            return word % bound


ADDRESSES = [
    (SEED_A, "dev", "deal", 0, "deal", None, 0, 0),
    (SEED_A, "dev", "game", 0, "id", None, 0, 0),
    (SEED_B, "dev", "game", 41, "policy", 0, 7, 0),
    (SEED_B, "dev", "game", 41, "policy", 1, 7, 0),
    (SEED_B, "dev", "game", 41, "timing", 1, 7, 0),
    (SEED_B, "holdout-1", "deal", 41, "deal", None, 0, 0),
    (SEED_B, "dev", "game", 2**40, "memory", 5, 1000, 3),
    (SEED_B, "dev", "game", 3, "fallback", None, 2**32 - 1, 2**24 - 1),
]
BOUNDS = [1, 2, 3, 6, 54, 1000, 27000, 2**31 + 1, 2**32] * 2


def vectors():
    result = []
    for seed, corpus, scope, index, stream, seat, position, sub in ADDRESSES:
        stream_key = key(seed, corpus, scope, index, stream, seat)
        words = word_iterator(stream_key, position, sub)
        first = [next(words) for _ in range(20)]
        draws = word_iterator(stream_key, position, sub)
        result.append(
            {
                "address": {
                    "masterSeed": seed,
                    "corpus": corpus,
                    "scope": scope,
                    "index": index,
                    "stream": stream,
                    **({} if seat is None else {"seat": seat}),
                },
                "position": position,
                "subPosition": sub,
                "words": first,
                "bounds": BOUNDS,
                "draws": [bounded(draws, bound) for bound in BOUNDS],
            }
        )
    return {"streamVersion": VERSION, "vectors": result}


def main():
    path = pathlib.Path(__file__).with_name("stream-vectors.json")
    if "--write" in sys.argv:
        path.write_text(json.dumps(vectors(), indent=2) + "\n", newline="\n")
        print(f"wrote {path.name}")
        return
    if json.loads(path.read_text()) != vectors():
        sys.exit("stream vectors differ")
    print(f"{len(ADDRESSES)} stream vectors match")


if __name__ == "__main__":
    main()
