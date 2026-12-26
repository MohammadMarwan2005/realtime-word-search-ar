"""B2 - words on bent paths: every next letter is any of the 8 neighbours, no cell used twice.

All words are put in one trie, so a common beginning is walked once and a path is dropped as soon
as no word continues that way.
"""
from __future__ import annotations

from .grid import neighbor_map
from .search import LOW_CONFIDENCE, MAX_SCORE_DROP, Match, SearchResult, allowed_changes

MAX_PATHS = 200                      # per word; AAAA in a sheet of A's has millions of paths


class Trie:
    __slots__ = ("next", "word", "left")

    def __init__(self):
        self.next: dict[int, Trie] = {}
        self.word = None              # set on the last letter of a word
        self.left = 0                 # words below this node that still want more paths

    @classmethod
    def build(cls, words, alphabet):
        root = cls()
        for w in words:
            if any(ch not in alphabet for ch in w):
                continue
            node = root
            for ch in w:
                node = node.next.setdefault(alphabet.index(ch), cls())
            node.word = w
        return root


def find_paths(index, words, alphabet, max_paths=MAX_PATHS):
    """Backtracking over the letter matrix. Returns {word: [path, ...]}."""
    rows, cols = index.shape
    letters = index.tolist()
    near = {k: list(v.values()) for k, v in neighbor_map(rows, cols).items()}
    found = {w: [] for w in words}
    seen = {w: set() for w in words}
    root = Trie.build(words, alphabet)
    path, used = [], set()

    def walk(cell, node):
        path.append(cell)
        used.add(cell)
        w = node.word
        if w is not None and len(found[w]) < max_paths:
            key = min(tuple(path), tuple(path[::-1]))      # palindrome: the same line from both ends
            if key not in seen[w]:
                seen[w].add(key)
                found[w].append(list(path))
                if len(found[w]) >= max_paths:
                    node.word = None                       # enough: stop looking for it
        if node.next:
            for nb in near[cell]:
                if nb not in used:
                    child = node.next.get(letters[nb[0]][nb[1]])
                    if child is not None and (child.word is not None or child.next):
                        walk(nb, child)
                        if child.word is None and not child.next:
                            del node.next[letters[nb[0]][nb[1]]]
        path.pop()
        used.discard(cell)

    for r in range(rows):
        for c in range(cols):
            node = root.next.get(letters[r][c])
            if node is not None:
                walk((r, c), node)
    return found


def find_path_tolerant(reading, word):
    """One doubtful cell may be read as its 2nd or 3rd candidate (bent paths give many more
    accidental finds than straight lines, so only one change and only for longer words)."""
    if allowed_changes(word) == 0 or len(word) < 5 or any(ch not in reading.alphabet for ch in word):
        return None
    rows, cols = reading.shape
    target = [reading.alphabet.index(ch) for ch in word]
    index, conf, S = reading.index, reading.confidence, reading.scores
    near = {k: list(v.values()) for k, v in neighbor_map(rows, cols).items()}
    best = None

    def cost(cell, t):
        """0 = the letter itself, > 0 = possible replacement, None = impossible."""
        if index[cell] == t:
            return 0.0
        drop = float(S[cell].max() - S[cell][t])
        third = S[cell][reading.order[cell][2]]
        ok = reading.present[cell] and conf[cell] < LOW_CONFIDENCE and drop < MAX_SCORE_DROP and S[cell][t] >= third
        return max(drop, 1e-4) if ok else None

    def walk(cell, i, used, changed, total):
        nonlocal best
        k = cost(cell, target[i])
        if k is None or (k > 0 and changed):
            return
        if k > 0:
            changed, total = cell, k
        used = used + [cell]
        if i == len(target) - 1:
            if changed and (best is None or total < best.cost):
                best = Match(word, used, "PATH", True, [changed], total)
            return
        for nb in near[cell]:
            if nb not in used:
                walk(nb, i + 1, used, changed, total)

    for r in range(rows):
        for c in range(cols):
            walk((r, c), 0, [], None, 0.0)
    return best


def search_free_paths(reading, words, tolerant=True) -> SearchResult:
    """Drop-in replacement for search_words()."""
    paths = find_paths(reading.index, words, reading.alphabet)
    matches = {}
    for w in words:
        # straight and simple paths first: fewer turns look more like the intended answer
        ps = sorted(paths[w], key=_turns)
        matches[w] = [Match(w, p, "PATH") for p in ps]
        if tolerant and not ps:
            m = find_path_tolerant(reading, w)
            matches[w] = [m] if m else []
    return SearchResult(list(words), matches)


def _turns(p):
    d = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(p, p[1:])]
    return sum(x != y for x, y in zip(d, d[1:]))
