"""Block list with numbered figures, tables and equations, and numbered citations, rendered by render.js."""
import re


class Doc:
    def __init__(self, refs):
        self.blocks, self.refs = [], refs
        self.labels = {"F": [], "T": [], "E": []}

    def chapter(self, t):
        self.blocks.append({"type": "chapter", "text": t})

    def h2(self, t):
        self.blocks.append({"type": "h2", "text": t})

    def p(self, *parts):
        self.blocks.append({"type": "p", "text": " ".join(parts)})

    def note(self, *parts):
        """Shaded paragraph used for the links between the reports of the series."""
        self.blocks.append({"type": "note", "text": " ".join(parts)})

    def bullets(self, items):
        self.blocks.append({"type": "bullets", "items": list(items)})

    def eq(self, text, key):
        self.labels["E"].append(key)
        self.blocks.append({"type": "eq", "text": text})

    def fig(self, path, caption, key, width=600):
        """path relative to the repository root, e.g. results/figures/c1_database.png"""
        self.labels["F"].append(key)
        if path.endswith(".gif"):
            caption += (" [Animation: plays in Word for Microsoft 365 and in the online repository; other viewers "
                        "show the first frame.]")
        self.blocks.append({"type": "fig", "path": "../" + path, "caption": caption, "width": width})

    def table(self, rows, caption, key, widths=None):
        self.labels["T"].append(key)
        b = {"type": "table", "rows": [[str(c) for c in r] for r in rows], "caption": caption}
        if widths:
            b["widths"] = widths
        self.blocks.append(b)

    def pagebreak(self):
        self.blocks.append({"type": "pagebreak"})

    def resolve(self):
        num = {k: {key: i + 1 for i, key in enumerate(v)} for k, v in self.labels.items()}
        order = []

        def cite(m):
            nums = []
            for k in [k.strip() for k in m.group(1).split(",")]:
                if k not in self.refs:
                    raise KeyError(k)
                if k not in order:
                    order.append(k)
                nums.append(order.index(k) + 1)
            return "[" + ", ".join(str(n) for n in sorted(nums)) + "]"

        def sub(t):
            t = re.sub(r"\{R:([^}]+)\}", cite, t)
            t = re.sub(r"\{F:(\w+)\}", lambda m: f"Figure {num['F'][m.group(1)]}", t)
            t = re.sub(r"\{T:(\w+)\}", lambda m: f"Table {num['T'][m.group(1)]}", t)
            t = re.sub(r"\{E:(\w+)\}", lambda m: f"({num['E'][m.group(1)]})", t)
            assert "{R:" not in t and "{F:" not in t and "{T:" not in t, t[:80]
            return t

        for b in self.blocks:
            for fld in ("text", "caption"):
                if isinstance(b.get(fld), str):
                    b[fld] = sub(b[fld])
            if b.get("items"):
                b["items"] = [sub(x) for x in b["items"]]
            if b.get("rows"):
                b["rows"] = [[sub(c) for c in r] for r in b["rows"]]
        return [self.refs[k] for k in order]
