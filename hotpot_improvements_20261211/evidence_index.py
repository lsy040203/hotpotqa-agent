"""Task-local paragraph index over successfully read text, with exact offsets.

Explicit paragraph fallback: sizes are Unicode characters, never claimed tokens.
No tokenizer download and no access to search candidate bodies.
"""
from dataclasses import dataclass, asdict
import math
import re
from collections import Counter

from .text_utils import tokens

VERSION = 'read-paragraphs-char-v1'


@dataclass(frozen=True)
class EvidenceChunk:
    doc_id: str
    event_id: str
    start: int
    end: int
    quote: str
    title: str


class EvidenceIndex:
    def __init__(self, max_chars=1800, overlap_chars=160):
        if type(max_chars) is not int or type(overlap_chars) is not int or not 0 <= overlap_chars < max_chars:
            raise ValueError('Invalid character chunk limits')
        self.max_chars, self.overlap_chars = max_chars, overlap_chars
        self.chunks = []
        self.reads = {}
        self.revision = 0

    def add(self, read):
        key = read['doc_id']
        if key in self.reads:
            if self.reads[key] != read:
                raise ValueError('Repeated read cannot replace original indexed evidence')
            return
        self.reads[key] = dict(read)
        text = read['text']
        for paragraph in re.finditer(r'\S[\s\S]*?(?=\n\s*\n|$)', text):
            start, stop = paragraph.span()
            while stop>start and text[stop-1].isspace(): stop -= 1
            while start<stop:
                end = min(start+self.max_chars, stop)
                if end<stop:
                    boundary = text.rfind(' ', start+self.max_chars//2, end)
                    if boundary>start: end = boundary
                self.chunks.append(EvidenceChunk(key,read['event_id'],start,end,text[start:end],read['title']))
                if end==stop: break
                start = max(start+1,end-self.overlap_chars)
        self.revision += 1

    def search(self, query, limit=6):
        if type(limit) is not int or limit<1: raise ValueError('Positive evidence limit required')
        q = set(tokens(query))
        counts = [Counter(tokens(c.quote)) for c in self.chunks]
        df = Counter(w for count in counts for w in count)
        average = sum(sum(c.values()) for c in counts)/max(1,len(counts))
        ranked = []
        for chunk,count in zip(self.chunks,counts):
            length = sum(count.values())/max(1,average)
            score = sum(math.log(1+(len(counts)-df[w]+.5)/(df[w]+.5))*count[w]*2.2/
                        (count[w]+1.2*(.25+.75*length)) for w in q if count[w])
            if score>0: ranked.append((score,chunk))
        ranked.sort(key=lambda row:(-row[0],row[1].doc_id,row[1].start))
        return [dict(asdict(chunk),score=score) for score,chunk in ranked[:limit]]

    def config(self):
        return dict(version=VERSION, unit='unicode_characters', fallback='paragraph',
                    max_chars=self.max_chars, overlap_chars=self.overlap_chars)
