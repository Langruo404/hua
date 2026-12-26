class Vocabulary:
    def __init__(self, tokens):
        if (
            not isinstance(tokens, list)
            or tokens[:2] != ["~", "＊"]
            or not all(isinstance(c, str) and len(c) == 1 for c in tokens)
            or len(set(tokens)) != len(tokens)
        ):
            raise ValueError("expected unique characters starting with ~ and ＊")
        self.tokens = tuple(tokens)
        self.ids = {c: i for i, c in enumerate(tokens)}

    def encode(self, text):
        try:
            return [self.ids[c] for c in text]
        except KeyError as exc:
            raise ValueError(f"unknown character {exc.args[0]!r}") from exc
