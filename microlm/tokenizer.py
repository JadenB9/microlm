"""Word-level tokenizer.

Small vocabularies keep the model tiny and make the embedding matrix small
enough to actually look at in the weight inspector. Words and punctuation are
separate tokens; anything unseen collapses to <unk>.
"""

import json
import re

PAD = "<pad>"
UNK = "<unk>"
USER = "<user>"
BOT = "<bot>"
END = "<end>"
SPECIALS = [PAD, UNK, USER, BOT, END]

# Words (with internal apostrophes) or any single non-space symbol.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def split(text):
    """Lowercase and break text into word / punctuation pieces."""
    return _TOKEN_RE.findall(text.lower())


class Tokenizer:
    def __init__(self, vocab):
        self.vocab = list(vocab)
        self.stoi = {tok: i for i, tok in enumerate(self.vocab)}
        self.pad_id = self.stoi[PAD]
        self.unk_id = self.stoi[UNK]
        self.user_id = self.stoi[USER]
        self.bot_id = self.stoi[BOT]
        self.end_id = self.stoi[END]

    def __len__(self):
        return len(self.vocab)

    @classmethod
    def build(cls, texts, min_count=1):
        counts = {}
        for text in texts:
            for tok in split(text):
                counts[tok] = counts.get(tok, 0) + 1

        # Sort by frequency so common words land on low ids - easier to read
        # when you are staring at an embedding heatmap.
        words = [w for w, c in counts.items() if c >= min_count]
        words.sort(key=lambda w: (-counts[w], w))
        return cls(SPECIALS + words)

    def encode(self, text, add_unk=True):
        ids = []
        for tok in split(text):
            if tok in self.stoi:
                ids.append(self.stoi[tok])
            elif add_unk:
                ids.append(self.unk_id)
        return ids

    def decode(self, ids):
        """Join tokens back into text with sane spacing and capitalisation.

        The corpus is all lowercase, so the model only ever emits lowercase.
        Casing is applied here purely for display.
        """
        out = []
        for i in ids:
            if i < 0 or i >= len(self.vocab):
                continue
            tok = self.vocab[i]
            if tok in SPECIALS:
                continue
            if not out:
                out.append(tok)
            elif re.fullmatch(r"[^\sa-z0-9]", tok) and tok not in "([{":
                out.append(tok)  # closing punctuation hugs the previous word
            elif out[-1].lstrip() in "([{":
                out.append(tok)  # and the first word after an opening bracket hugs it
            else:
                out.append(" " + tok)

        text = "".join(out)
        # Capitalise the opening word and anything after . ! ?
        text = re.sub(r"(^\s*[a-z])|([.!?]\s+[a-z])", lambda m: m.group(0).upper(), text)
        # Standalone "i" and its contractions.
        text = re.sub(r"\bi\b", "I", text)
        text = re.sub(r"\bi('[a-z]+)", lambda m: "I" + m.group(1), text)
        return text

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"vocab": self.vocab}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["vocab"])
