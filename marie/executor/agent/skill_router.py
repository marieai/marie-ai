"""Select instructions from the current admitted agent's skill metadata."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from tempfile import TemporaryDirectory

_STOP = frozenset(
    'a an and are as at be by can do for from how i in is it me my of on or our please '
    'that the this to use we what with you your'.split()
)


@dataclass(frozen=True)
class SkillMatch:
    name: str
    method: str
    score: float | None


def _terms(text: str) -> list[str]:
    return [
        word for word in re.findall(r'[^\W_]+', text.casefold()) if word not in _STOP
    ]


def _bm25(documents: dict[str, list[str]], query: list[str]) -> dict[str, float]:
    counts = {name: Counter(words) for name, words in documents.items()}
    n = len(counts)
    average = sum(map(len, documents.values())) / n or 1
    scores = dict.fromkeys(documents, 0.0)
    for word in query:
        frequency = sum(word in doc for doc in counts.values())
        if not frequency:
            continue
        idf = math.log1p((n - frequency + 0.5) / (frequency + 0.5))
        for name, doc in counts.items():
            tf = doc[word]
            norm = 1.2 * (0.25 + 0.75 * len(documents[name]) / average)
            scores[name] += idf * (tf * 2.2) / (tf + norm)
    return scores


def _zvec(documents: dict[str, list[str]], query: list[str]) -> dict[str, float]:
    import zvec

    # Each private index holds at most eight authorized descriptions. No user
    # prompts, skill bodies, cross-organization cache or persistent copies.
    with TemporaryDirectory(prefix='marie-skills-') as root:
        schema = zvec.CollectionSchema(
            name='skills',
            fields=[
                zvec.FieldSchema(
                    'terms', zvec.DataType.STRING, index_param=zvec.FtsIndexParam()
                )
            ],
        )
        index = zvec.create_and_open(root + '/index', schema=schema)
        try:
            statuses = index.insert(
                [
                    zvec.Doc(id=name, fields={'terms': ' '.join(words)})
                    for name, words in documents.items()
                ]
            )
            if not all(status.ok() for status in statuses):
                raise RuntimeError('Skill indexing failed')
            hits = index.query(
                queries=zvec.Query(
                    field_name='terms', fts=zvec.Fts(match_string=' '.join(query))
                ),
                topk=len(documents),
            )
            return {hit.id: float(hit.score) for hit in hits}
        finally:
            index.close()


def select_skill(task: str, descriptions: dict[str, str]) -> SkillMatch | None:
    """Honor explicit names first, leaving ties and misses for on-demand use."""
    if not descriptions:
        return None
    command = task.lstrip().split(maxsplit=1)
    if command and command[0].startswith('/'):
        name = command[0][1:]
        return SkillMatch(name, 'explicit', None) if name in descriptions else None
    documents = {name: _terms(name + ' ' + text) for name, text in descriptions.items()}
    vocabulary = {word for doc in documents.values() for word in doc}
    query = sorted(vocabulary.intersection(_terms(task)))
    if not query:
        return None
    method = os.getenv('MARIE_SKILL_SEARCH', 'bm25')
    if method == 'zvec':
        scores = _zvec(documents, query)
    elif method == 'bm25':
        scores = _bm25(documents, query)
    else:
        raise ValueError('MARIE_SKILL_SEARCH must be bm25 or zvec')
    ranked = sorted(scores, key=scores.get, reverse=True)
    if not ranked:
        return None
    name = ranked[0]
    score = scores[name]
    if name not in descriptions or not math.isfinite(score) or score <= 0:
        return None
    if len(ranked) > 1 and math.isclose(score, scores[ranked[1]]):
        return None
    return SkillMatch(name, method, round(score, 6))
