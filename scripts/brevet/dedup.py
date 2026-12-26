"""Stage 5: exact duplicates, near-duplicates and families of similar problems.

The same problem is often printed by several académies. Four relations are kept apart:
exact     same wording and numbers once case, accents, spaces and LaTeX layout are ignored
near      word 3-gram Jaccard similarity of at least NEAR, with the same numbers
reworded  same data and same question in other words, confirmed by reading (see REVIEWED)
family    same scenario (similarity of at least FAMILY once numbers are masked), same exercise, or
          same situation and calculation with other numbers, confirmed by reading (see REVIEWED)

Two questions of one exercise share their statement but ask different things. They always
belong to one family and are never duplicates.
"""
import hashlib
import re
from collections import Counter, defaultdict

from .common import ANNOTATIONS, read_jsonl
from .crawl import ascii_fold

REVIEWED = ANNOTATIONS / "duplicates.jsonl"
SAME, DIFFERENT, VARIANT = "same problem in other words", "different problems", "same exercise with other numbers"
NEAR = 0.7
FAMILY = 0.35
OCCURRENCE = 0.7

NUMBER = r"\d+(?:,\d+)?(?:/\d+)?"
LABEL = re.compile(r"(?m)^(?:• )?(?:\d+|[a-h])[.)] ")
FRACTION = re.compile(r"\\[dt]?frac\s*(?:\{(\d+)\}|(\d))\s*(?:\{(\d+)\}|(\d))")


def normalise(text):
    text = FRACTION.sub(lambda m: f" {m[1] or m[2]}/{m[3] or m[4]} ", text)
    text = ascii_fold(text).replace("’", "'")
    text = re.sub(r"\\(?:text|mathrm|left|right|frac|times|begin|end|array|widehat)\b", " ", text)
    text = re.sub(r"(?<=\d)[ ~](?=\d{3}\b)", "", text)
    text = re.sub(r"\b(?:f|fr|francs?)\b", "f", text)
    return " ".join(re.findall(rf"{NUMBER}|[a-z]+|[€%+=<>-]", text))


def exact_key(text):
    return hashlib.sha1(normalise(text).replace(" ", "").encode()).hexdigest()


def numbers(text):
    """Sorted numerical data, without question labels and exponents."""
    text = re.sub(r"\^\{?\d\}?", "", LABEL.sub("", text))
    found = re.findall(NUMBER, normalise(text))
    return sorted(re.sub(r"(,\d*?)0+$", r"\1", n).rstrip(",") if "," in n else n for n in found)


def shingles(text, n=3):
    words = re.sub(NUMBER, "#", normalise(text)).split()
    return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 1.0


def pairs(texts, threshold=NEAR, common=200):
    """Pairs (i, j, similarity) above the threshold, found through shared rare 3-grams."""
    grams = [shingles(t) for t in texts]
    index = defaultdict(list)
    for i, g in enumerate(grams):
        for gram in g:
            index[gram].append(i)
    candidates = set()
    for members in index.values():
        if 1 < len(members) <= common:
            candidates.update((a, b) for k, a in enumerate(members) for b in members[k + 1:])
    for i, j in sorted(candidates):
        small, large = sorted((len(grams[i]), len(grams[j])))
        if small >= threshold * large:
            value = jaccard(grams[i], grams[j])
            if value >= threshold:
                yield i, j, value


class Groups:
    """Union-find. With owners, a group never holds two items of the same owner."""

    def __init__(self, n, owners=None):
        self.parent = list(range(n))
        self.owners = [{o} for o in owners] if owners else None

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = sorted((self.find(i), self.find(j)))
        if a == b or (self.owners and self.owners[a] & self.owners[b]):
            return
        self.parent[b] = a
        if self.owners:
            self.owners[a] |= self.owners[b]


def cluster(texts, owners, reviewed=(), distinct=(), variants=()):
    """For each text: head of its duplicate group, head of its family, relation to the group head.

    owners[i] names the exercise of text i. reviewed lists index pairs confirmed by reading,
    distinct the pairs with similar wording that reading showed to be different problems, variants the
    pairs that belong to one family without being duplicates.
    The head is the first text of the group, so callers sort the texts by preference.
    """
    duplicates, families = Groups(len(texts), owners), Groups(len(texts))
    keys, values = [exact_key(t) for t in texts], [numbers(t) for t in texts]
    first, exercise = {}, {}
    for i, key in enumerate(keys):
        duplicates.join(first.setdefault(key, i), i)
        families.join(exercise.setdefault(owners[i], i), i)
    apart = {tuple(sorted(pair)) for pair in distinct}
    similar = {(i, j): v for i, j, v in pairs(texts, FAMILY)}
    for (i, j), value in similar.items():
        families.join(i, j)
        if value >= NEAR and values[i] == values[j] and (i, j) not in apart:
            duplicates.join(i, j)
    for i, j in reviewed:
        duplicates.join(i, j)
    for i, j in variants:
        families.join(i, j)
    out = []
    for i in range(len(texts)):
        head = duplicates.find(i)
        families.join(head, i)
        relation = ("original" if head == i else "exact" if keys[head] == keys[i]
                    else "near" if similar.get((head, i), 0) >= NEAR else "reworded")
        out.append({"group": head, "relation": relation})
    for i, row in enumerate(out):
        row["family"] = families.find(i)
    return out


def occurrences(texts, documents, common=300):
    """For each text, the documents that contain (nearly) all of it: [(document index, share)]."""
    grams = [shingles(d) for d in documents]
    index = defaultdict(list)
    for j, g in enumerate(grams):
        for gram in g:
            index[gram].append(j)
    out = []
    for text in texts:
        own, data = shingles(text), set(numbers(text))
        counts = Counter(j for gram in own if len(index[gram]) <= common for j in index[gram])
        found = []
        for j, n in counts.items():
            if n < 0.3 * len(own):
                continue
            share = len(own & grams[j]) / len(own)
            if share >= OCCURRENCE and len(data & set(numbers(documents[j]))) >= OCCURRENCE * len(data):
                found.append((j, round(share, 2)))
        out.append(sorted(found, key=lambda f: (-f[1], f[0])))
    return out


def question_key(row):
    return f"{row['exercise_id']}|{row['pieces']}"


def load_reviewed(rows):
    """Reviewed pairs as indices into the given selection rows: (same problem, different, variants)."""
    position = {question_key(r): i for i, r in enumerate(rows)}
    found = {SAME: [], DIFFERENT: [], VARIANT: []}
    for r in read_jsonl(REVIEWED):
        found[r["relation"]].append((position[r["a"]], position[r["b"]]))
    return found[SAME], found[DIFFERENT], found[VARIANT]
