"""Lexicon loading, string normalisation and "pharmacist resolution".

Two string views are used throughout the project:

* ``norm(s)``  - NFKC, casefold, collapsed whitespace. Accuracy is measured on this.
* ``key(s)``   - ``norm(s)`` without spaces and hyphens. Used to decide whether two
                 strings name the same medicine ("Aristovit -B" == "aristovit-b").

``Lexicon.resolve(pred)`` answers: *which real medicine would a pharmacist read
this string as?* A string resolves to the unique nearest lexicon entry within a
small edit distance; if nothing is close enough, or two entries tie, it resolves
to ``None`` (the pharmacist sees it is not a known medicine and checks).

Pure standard library; uses ``rapidfuzz`` for speed when it is installed.
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path

try:  # optional speed-up, identical results
    from rapidfuzz.distance import Levenshtein as _rf_lev

    def levenshtein(a: str, b: str, score_cutoff: int | None = None) -> int:
        if score_cutoff is None:
            return _rf_lev.distance(a, b)
        return _rf_lev.distance(a, b, score_cutoff=score_cutoff)

except ImportError:  # pragma: no cover - exercised only without rapidfuzz

    def levenshtein(a: str, b: str, score_cutoff: int | None = None) -> int:
        if a == b:
            return 0
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        d = prev[-1]
        if score_cutoff is not None and d > score_cutoff:
            return score_cutoff + 1
        return d


_WS = re.compile(r"\s+")
_KEY_DROP = re.compile(r"[\s\-]+")

ABSTAIN_TOKEN = "UNSURE"


def norm(s: str) -> str:
    """NFKC + casefold + collapse whitespace. Primary comparison form."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    return _WS.sub(" ", s).strip()


def key(s: str) -> str:
    """Identity of a medicine name: norm() without spaces and hyphens."""
    return _KEY_DROP.sub("", norm(s))


def max_resolve_distance(k: str) -> int:
    """Edit budget within which a pharmacist would 'auto-correct' a string."""
    return 1 if len(k) <= 5 else 2


class Lexicon:
    """Deduplicated (by key) list of valid medicine names."""

    def __init__(self, names):
        self.display: dict[str, str] = {}  # key -> first-seen original spelling
        for n in names:
            n = (n or "").strip()
            k = key(n)
            if k and k not in self.display:
                self.display[k] = n
        self.keys: list[str] = list(self.display)
        self._by_len: dict[int, list[str]] = {}
        for k in self.keys:
            self._by_len.setdefault(len(k), []).append(k)

    def __len__(self) -> int:
        return len(self.keys)

    def __contains__(self, s: str) -> bool:
        return key(s) in self.display

    def nearest(self, s: str, max_d: int) -> list[tuple[str, int]]:
        """All lexicon keys within edit distance ``max_d`` of key(s), sorted by distance."""
        k = key(s)
        if not k:
            return []
        out = []
        for L in range(max(1, len(k) - max_d), len(k) + max_d + 1):
            for cand in self._by_len.get(L, ()):
                d = levenshtein(k, cand, score_cutoff=max_d)
                if d <= max_d:
                    out.append((cand, d))
        out.sort(key=lambda t: (t[1], t[0]))
        return out

    def resolve(self, s: str) -> str | None:
        """Key of the medicine a pharmacist would read ``s`` as, or None.

        None when: empty, nothing within the edit budget, or the nearest
        distance is shared by two or more entries (ambiguous -> flagged).
        """
        k = key(s)
        if not k:
            return None
        if k in self.display:
            return k
        near = self.nearest(s, max_resolve_distance(k))
        if not near:
            return None
        best = near[0][1]
        tied = [c for c, d in near if d == best]
        return tied[0] if len(tied) == 1 else None


def _read_names(path: Path) -> list[str]:
    """Read a lexicon from .txt (one name per line) or .csv (picks a name column)."""
    text = path.read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    is_csv = path.suffix.lower() == ".csv" or ("," in lines[0] and "," in lines[-1])
    if not is_csv:
        return [ln.strip() for ln in lines if not ln.lstrip().startswith("#")]

    rows = list(csv.reader(lines))
    header = [h.strip().lower() for h in rows[0]]
    name_cols = ("text", "name", "medicine", "medicine_name", "label", "drug")
    for col in name_cols:
        if col in header:
            i = header.index(col)
            return [r[i] for r in rows[1:] if len(r) > i]
    # no recognisable header: if the first column looks like a filename, use the last
    if rows[0] and re.search(r"\.(jpe?g|png)$", rows[0][0], re.I):
        return [r[-1] for r in rows if r]
    return [r[0] for r in rows if r]


def load_lexicon(path: str | Path) -> Lexicon:
    return Lexicon(_read_names(Path(path)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build lexicon.txt from a label CSV.")
    ap.add_argument("--labels", required=True, help="CSV with a Text column (e.g. Train_Label.csv)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lex = Lexicon(_read_names(Path(args.labels)))
    Path(args.out).write_text("\n".join(lex.display[k] for k in lex.keys) + "\n", encoding="utf-8")
    print(f"wrote {len(lex)} unique names -> {args.out}")


if __name__ == "__main__":
    main()
