"""Stage 3a: turn a LaTeX exam into text blocks without rewriting its wording.

Only markup is removed. Formulas stay in LaTeX between dollars, layout commands
disappear, custom macros are expanded, and each block remembers its source lines.
"""
import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass, field

BOLD, UNBOLD, ITEM, LABEL, CLOSE, FIGURE, TABLE, ENDTABLE = map(chr, range(1, 9))
CENTER, UNCENTER = chr(14), chr(15)
CONTROL = re.compile("[\x01-\x08\x0e\x0f]")

# Commands whose arguments are layout: name -> number of arguments to drop.
DROP = {"vspace": 1, "hspace": 1, "setlength": 2, "addtolength": 2, "psset": 1, "label": 1,
        "pagestyle": 1, "thispagestyle": 1, "rhead": 1, "lhead": 1, "chead": 1, "rfoot": 1,
        "lfoot": 1, "cfoot": 1, "marginpar": 1, "rule": 2, "color": 1, "setcounter": 2,
        "addtocounter": 2, "pagecolor": 1, "newcolumntype": 2, "columncolor": 1, "rowcolor": 1,
        "cellcolor": 1, "cline": 1, "definecolor": 3, "input": 1, "enlargethispage": 1,
        "hypersetup": 1, "fontsize": 2, "selectlanguage": 1, "phantom": 1, "hphantom": 1,
        "vphantom": 1, "index": 1, "addcontentsline": 3, "usepackage": 1, "newlength": 1,
        "settowidth": 2, "pagenumbering": 1, "markboth": 2, "newcounter": 1, "bibitem": 1,
        "tikzset": 1, "usetikzlibrary": 1, "titleformat": 5, "renewcommand": 2, "newcommand": 2,
        "providecommand": 2, "setlist": 1, "linespread": 1, "extrarowheight": 0, "setscratch": 1,
        "dotfill": 0, "columnbreak": 0, "captionsetup": 1, "hypertarget": 1, "stepcounter": 1}
# Commands that only wrap their last argument: name -> arguments to drop before it.
WRAP = {"emph": 0, "textit": 0, "text": 0, "underline": 0, "uline": 0, "uuline": 0, "mbox": 0,
        "fbox": 0, "textrm": 0, "texttt": 0, "textsf": 0, "textsl": 0, "textnormal": 0,
        "centerline": 0, "shadowbox": 0, "ovalbox": 0, "doublebox": 0, "Ovalbox": 0, "makebox": 0,
        "framebox": 0, "up": 0, "fup": 0, "textsuperscript": 0, "mathrm": 0, "ensuremath": 0,
        "np": 0, "nombre": 0, "numprint": 0, "num": 0, "parbox": 1, "raisebox": 1, "rotatebox": 1,
        "scalebox": 1, "resizebox": 2, "textcolor": 1, "colorbox": 1, "fcolorbox": 2, "href": 1,
        "multicolumn": 2, "multirow": 2, "url": 0, "footnotesize": 0, "psframebox": 0, "textcircled": 0, "circlenode": 1, "ovalnum": 0, "psscalebox": 1, "SetCell": 0,
        "textmd": 0, "textup": 0, "mathbf": 0, "bm": 0, "hbox": 0, "lefteqn": 0, "caption": 0}
STRONG = {"textbf", "textsc", "section", "subsection", "subsubsection", "paragraph", "chapter"}
SYMBOLS = {"og": "« ", "fg": " »", "oe": "œ", "OE": "Œ", "ae": "æ", "AE": "Æ", "ldots": "...",
           "dots": "...", "cdots": "...", "euro": "€", "EUR": "€", "eurologo": "€", "texteuro": "€",
           "degres": "°", "degre": "°", "textdegree": "°", "no": "n° ", "No": "N° ", "nos": "nos ",
           "textbullet": "•", "S": "§", "ier": "er", "iere": "re", "ieme": "e", "iemes": "es",
           "quad": " ", "qquad": " ", "hfill": " ", "hfil": " ", "space": " ", "newline": "\n",
           "linebreak": "\n", "par": "\n\n", "newpage": "\n\n", "pagebreak": "\n\n",
           "clearpage": "\n\n", "medskip": "\n\n", "bigskip": "\n\n", "smallskip": "\n\n",
           "bsc": "", "ss": "ß", "i": "i", "j": "j", "textendash": "–", "textemdash": "—",
           "pounds": "£", "copyright": "©", "TeX": "TeX", "LaTeX": "LaTeX", "slash": "/",
           "textquotesingle": "'", "primo": "1° ", "secundo": "2° ", "tertio": "3° ",
           "textbackslash": "\\", "textasciitilde": "~", "guillemotleft": "«",
           "guillemotright": "»", "textquoteright": "’", "tabularnewline": "\n",
           "permil": "‰", "textperthousand": "‰", "textgreater": ">", "textless": "<"}
IGNORE = {"noindent", "hline", "centering", "Large", "large", "LARGE", "huge", "Huge", "small",
          "normalsize", "scriptsize", "tiny", "bfseries", "itshape", "bf", "it", "sc", "rm", "em",
          "tt", "sf", "scshape", "mdseries", "upshape", "normalfont", "protect", "relax", "raggedright",
          "raggedleft", "decofourleft", "decofourright", "displaystyle", "arraybackslash", "indent",
          "maketitle", "vfill", "strut", "mathstrut", "boldmath", "unboldmath", "shorthandoff",
          "NoAutoSpaceBeforeFDP", "AutoSpaceBeforeFDP", "nobreak", "goodbreak", "allowbreak",
          "sloppy", "fussy", "null", "decosix", "hss", "rmfamily", "sffamily", "ttfamily",
          "starredbullet", "footnotemark", "newline*", "hrulefill", "slshape", "selectfont",
          "samepage", "leavevmode", "tableofcontents", "printindex", "makeatletter", "makeatother",
          "limits", "nolinebreak", "nopagebreak", "ignorespaces", "unskip", "break", "bigbreak",
          "medbreak", "smallbreak", "noalign", "landscape", "flushleft", "cr", "parindent"}
FIGURE_ENVS = {"pspicture", "pspicture*", "tikzpicture", "psgraph", "psgraph*", "picture", "scratch",
               "asy", "pgfpicture", "psmatrix", "axis", "wrapfigure", "pythonshadow",
               "envscratch", "scratchpicture", "Scratch", "pdfpic", "postscript", "animateinline"}
FIGURE_COMMANDS = {"includegraphics", "psline", "pstree", "psaxes", "pscircle", "pspolygon",
                   "psframe", "psplot", "rput", "uput", "psdots", "psarc", "tikz", "psbezier",
                   "opadd", "opsub", "opmul", "opdiv", "epsfbox", "epsfig", "setscratch", "psdot",
                   "ncline", "pnode", "pscurve", "psgrid", "begin{psgraph}", "pscustom", "psellipse"}
TABLE_ENVS = {"tabular", "tabularx", "tabular*", "longtable", "tabulary", "array", "tblr"}
LIST_ENVS = {"enumerate", "itemize", "description", "compactitem", "compactenum", "dingautolist",
             "colenumerate", "itemize*", "enumerate*", "tasks"}
MATH_ENVS = {"equation", "equation*", "align", "align*", "eqnarray", "eqnarray*", "gather",
             "gather*", "displaymath", "math", "multline*", "alignat*", "aligned", "flalign*"}
ENV_ARGS = {"minipage": 1, "multicols": 1, "tabular": 1, "tabularx": 2, "tabular*": 2, "longtable": 1,
            "array": 1, "wrapfigure": 2, "tabulary": 2, "spacing": 1, "dingautolist": 1, "tblr": 1,
            "adjustwidth": 2, "adjustbox": 1, "textblock": 1}
ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "c": "\u0327", "~": "\u0303",
           "=": "\u0304", "v": "\u030c"}
MATH_TABLE = re.compile(r"\s*\\begin\s*\{tabular[x*]?\}")
# some sources keep a stray Mac Roman byte beside the right letter: "\x8eé", sometimes "è\x8fè"
C1 = re.compile("(?<=(.))[\x80-\x9f]\\1|[\x80-\x9f]")
MATH_SPACES = re.compile(r"\\[,;:!> ]|~|\\q?quad(?![a-zA-Z])|\\(?:displaystyle|textstyle|mathstrut"
                         r"|strut|nolimits|limits|medskip|smallskip|bigskip)(?![a-zA-Z])")


PLAIN = re.compile(r"[^\\${}~&\n]+")
NEWLINE = re.compile(r"\n[ \t]*(\n\s*)?")
COMMAND = re.compile(r"\\([a-zA-Z]+)\*?|\\(.)", re.S)
AFTER_WORD = re.compile(r"[ \t]*(\n[ \t]*(?!\s*\n))?")


def group(s, i, open_="{", close="}"):
    """Content and end position of the balanced group starting at s[i]."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == open_ and (open_ == "{" or depth == 0):
            depth += 1
        elif s[j] == "{" and open_ != "{":
            _, j = group(s, j)
            continue
        elif s[j] == close:
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def skip_space(s, i):
    while i < len(s) and s[i] in " \t\n":
        i += 1
    return i


def argument(s, i):
    """Start and end of the next mandatory argument, skipping optional ones."""
    while True:
        i = skip_space(s, i)
        if i < len(s) and s[i] == "[":
            _, i = group(s, i, "[", "]")
            continue
        break
    if i >= len(s):
        return i, i, i
    if s[i] == "{":
        content, j = group(s, i)
        return i + 1, i + 1 + len(content), j
    m = re.compile(r"\\[a-zA-Z]+|\\.|.", re.S).match(s, i)
    return i, m.end(), m.end()


def macros(preamble):
    """User macros as {name: (argument count, body)}."""
    found = {}
    for m in re.finditer(r"\\(?:re)?newcommand\*?\s*\{?\\([a-zA-Z]+)\}?\s*(?:\[(\d)\])?\s*(?=\{)"
                         r"|\\def\s*\\([a-zA-Z]+)\s*(?=\{)", preamble):
        body, _ = group(preamble, m.end())
        found[m[1] or m[3]] = (int(m[2] or 0), body)
    return found


def strip_comments(s):
    """Blank out comments while keeping every offset."""
    return re.sub(r"(?<!\\)((?:\\\\)*)%[^\n]*", lambda m: m[1] + " " * (len(m[0]) - len(m[1])), s)


@dataclass
class Block:
    kind: str  # par, item, figure or table
    text: str
    depth: int = 0  # nesting level of the enclosing list
    label: str = ""
    bold: bool = False
    centered: bool = False
    lines: tuple = (0, 0)
    lead: str = ""  # bold text opening the paragraph, e.g. "Exercice 3"


@dataclass
class Document:
    blocks: list = field(default_factory=list)
    unknown: dict = field(default_factory=dict)


class Renderer:
    def __init__(self, source, custom):
        self.s, self.custom = source, custom
        self.out, self.pos = [], []
        self.lists, self.last_count = [], {}
        self.unknown, self.level = {}, 0

    def emit(self, text, at, end=None):
        """Output text read at a source position, or over the span from at to end."""
        self.out.append(text)
        visible = len(text.rstrip()) - 1 if end else len(text)
        self.pos.extend([at] * visible + [end] * (len(text) - visible))

    def sub(self, text, at):
        """Render a fragment (macro body, table cell) attributed to one position."""
        r = Renderer(text, self.custom)
        r.level = self.level + 1
        if r.level < 12:
            r.run(0, len(text))
        for k, v in r.unknown.items():
            self.unknown[k] = self.unknown.get(k, 0) + v
        return "".join(r.out)

    def math(self, content, at, display=False):
        content = self.expand(content)
        content = re.sub(r"\\(?:np|nombre|numprint|num)\s*(?:\[[^\]]*\])?\{([^{}]*)\}",
                         lambda m: re.sub(r"[\s~]|\\,", "", m[1]), content)
        content = re.sub(r"\\(?:hspace|vspace|label|phantom|hphantom|vphantom)\*?\{[^{}]*\}", " ", content)
        content = re.sub(r"\\(?:euro|EUR|eurologo|texteuro)(?![a-zA-Z])(?:\{\})?", "€", content)
        content = re.sub(r"\^\{?\\circ\}?|\\(?:degres?|textdegree)(?![a-zA-Z])(?:\{\})?", "°", content)
        content = re.sub(r"\\([RNZQDC])(?![a-zA-Z])", r"\\mathbb{\1}", content)
        content = content.replace("{,}", ",").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
        content = re.sub(r"\\f?up\s*\{([^{}]*)\}", r"^{\1}", content)
        ordinal = re.fullmatch(r"\s*(\d+)\s*\^\s*\{?(?:\\text\{)?(e|er|re|ère|ème|nde?)\}*\s*", content)
        if ordinal:
            return self.emit(ordinal[1] + ordinal[2], at)
        content = re.sub(r"\s+", " ", MATH_SPACES.sub(" ", content)).strip()
        if not content:
            return
        if content == "\\bullet":
            return self.emit("• ", at)
        if re.fullmatch(r"\d[\d ]*(?:,\d+)?(?: ?[%€°]| ?\\%)?", content):
            text = content.replace("\\%", "%")
        else:
            text = f"${content}$"
        self.emit(f"\n{text}\n" if display else text, at)

    def expand(self, content):
        for _ in range(5):
            m = next((m for m in re.finditer(r"\\([a-zA-Z]+)", content)
                      if m[1] in self.custom and not self.builtin(m[1])), None)
            if not m:
                break
            body, end = self.call(content, m[1], m.end())
            content = content[:m.start()] + body.replace("$", "") + content[end:]
        return content

    def call(self, s, name, i):
        count, body = self.custom[name]
        for k in range(1, count + 1):
            a, b, i = argument(s, i)
            body = re.sub(rf"(\\[a-zA-Z]+)#{k}", rf"\1 #{k}", body).replace(f"#{k}", s[a:b])
        return body, i

    @staticmethod
    def builtin(name):
        return name in DROP or name in WRAP or name in SYMBOLS or name in IGNORE or name in STRONG \
            or name in ("R", "N", "Z", "Q", "D", "C")

    def run(self, i, end):
        s = self.s
        while i < end:
            m = PLAIN.match(s, i, end)
            if m:
                self.out.append(m[0])
                self.pos.extend(range(i, m.end()))
                i = m.end()
                continue
            c = s[i]
            if c == "\\":
                i = self.command(i, end)
            elif c == "$":
                double = s.startswith("$$", i)
                mark = "$$" if double else "$"
                j = i + len(mark)
                while j < end and not s.startswith(mark, j):
                    if s[j] == "\\":
                        j += 2
                    elif s[j] == "{" and not double:
                        _, j = group(s, j)
                    else:
                        j += 1
                if MATH_TABLE.match(s, i + len(mark), j):
                    self.run(i + len(mark), j)
                else:
                    self.math(s[i + len(mark):j], i, double)
                i = j + len(mark)
            elif c == "{":
                content, j = group(s, i)
                self.run(i + 1, min(end, i + 1 + len(content)))
                i = j
            elif c == "}":
                i += 1
            elif c in "~&":
                self.emit(" ", i)
                i += 1
            elif c == "\n":
                m = NEWLINE.match(s, i)
                self.emit("\n\n" if m[1] else " ", i)
                i = m.end()
        return i

    def command(self, i, end):
        s = self.s
        m = COMMAND.match(s, i)
        if not m:
            return i + 1
        name, j = m[1] or m[2], m.end()
        if name == "begin":
            return self.environment(i, j, end)
        if name == "end":
            return group(s, j)[1]
        if m[2]:
            if name in "([":
                close = "\\)" if name == "(" else "\\]"
                k = s.find(close, j)
                k = end if k < 0 else k
                if MATH_TABLE.match(s, j, k):
                    self.run(j, k)
                else:
                    self.math(s[j:k], i, name == "[")
                return k + 2
            if name == "\\":
                if j < end and s[j] == "[":
                    j = group(s, j, "[", "]")[1]
                self.emit("\n", i)
            elif name in ACCENTS and name != "c":
                return self.accent(name, i, j)
            else:
                self.emit({",": " ", ";": " ", ":": " ", " ": " ", "\n": " ", "!": "", "/": "",
                           "-": "", "@": "", ">": " "}.get(name, name), i)
            return j
        if name == "c" and re.match(r"\s*\{?[cC]\b", s[j:j + 4]):
            return self.accent(name, i, j)
        if name in FIGURE_COMMANDS:
            self.emit(f"\n\n{FIGURE}\n\n", i)
            return self.skip_graphics(j)
        if name == "item":
            return self.item(i, j)
        if name in ("ding", "textding"):
            a, b, j = argument(s, j)
            self.emit("•", i)
            return j
        if name == "footnote":
            a, b, j = argument(s, j)
            self.unknown["footnote"] = self.unknown.get("footnote", 0) + 1
            self.emit(f" [Note : {CONTROL.sub('', self.sub(s[a:b], i)).strip()}]", i)
            return j
        if name in ("ref", "pageref", "eqref", "cite"):
            self.unknown["ref"] = self.unknown.get("ref", 0) + 1
            self.emit("[?]", i)
            return argument(s, j)[2]
        if name in ("newcommand", "renewcommand", "def", "providecommand"):
            k = re.compile(r"\s*\{?\\[a-zA-Z]+\}?\s*(\[\d\])?\s*").match(s, j)
            return argument(s, k.end())[2] if k else j
        if name in STRONG:
            a, b, k = argument(s, j)
            heading = name not in ("textbf", "textsc")
            self.emit(("\n\n" if heading else "") + BOLD, i)
            self.run(a, b)
            self.emit(UNBOLD + ("\n\n" if heading else ""), b)
            return k
        if name in self.custom and not self.builtin(name):
            body, k = self.call(s, name, j)
            self.emit(self.sub(body, i), i)
            return k
        if name in WRAP:
            for _ in range(WRAP[name]):
                j = argument(s, j)[2]
            a, b, k = argument(s, j)
            if name in ("np", "nombre", "numprint", "num"):
                self.emit(re.sub(r"[\s~]|\\,", "", s[a:b]), i)
            elif name in ("up", "fup", "textsuperscript") and s[a:b].strip() in ("o", "0", "\\circ"):
                self.emit("°", i)
            else:
                self.run(a, b)
            return k
        if name in SYMBOLS:
            self.emit(SYMBOLS[name], i)
            if s.startswith("{}", j):
                return j + 2
            return self.after_word(j) if name not in ("fg", "euro", "degres", "euros") else j
        if name in DROP:
            for _ in range(DROP[name]):
                j = argument(s, j)[2]
            return j
        if name in IGNORE:
            return self.after_word(j)
        if name in ("R", "N", "Z", "Q", "D", "C", "pi", "times", "alpha", "beta", "Delta", "div",
                    "leqslant", "geqslant", "vect", "widehat", "sqrt", "dfrac", "frac", "Omega"):
            k = j
            while k < len(s) and s[k] == "{":
                k = group(s, k)[1]
            self.math(s[i:k], i)
            return k
        self.unknown[name] = self.unknown.get(name, 0) + 1
        return self.after_word(j)

    def after_word(self, j):
        """LaTeX swallows spaces after a command word, but not a blank line."""
        return AFTER_WORD.match(self.s, j).end()

    def accent(self, name, i, j):
        a, b, k = argument(self.s, j)
        letter = self.s[a:b].replace("\\i", "i").strip() or " "
        self.emit(unicodedata.normalize("NFC", letter[0] + ACCENTS[name]) + letter[1:], i)
        return k

    def skip_graphics(self, j):
        """Skip the arguments of a drawing command, in any mix of (), [] and {}."""
        s = self.s
        while j < len(s):
            k = skip_space(s, j) if "\n\n" not in s[j:skip_space(s, j)] else j
            if k < len(s) and s[k] == "{":
                j = group(s, k)[1]
            elif k < len(s) and s[k] == "[":
                j = group(s, k, "[", "]")[1]
            elif k == j and k < len(s) and s[k] == "(":
                j = group(s, k, "(", ")")[1]
            else:
                break
        return j

    def item(self, i, j):
        s = self.s
        k = skip_space(s, j)
        label = None
        if k < len(s) and s[k] == "[":
            content, j = group(s, k, "[", "]")
            label = CONTROL.sub("", self.sub(content, i)).strip()
        if self.lists:
            top = self.lists[-1]
            if label is None:
                top["n"] += 1
                label = top["style"](top["n"])
        self.emit(f"\n\n{ITEM}{max(1, len(self.lists))}{label or ''}{LABEL}", i)
        return j

    def environment(self, i, j, end):
        s = self.s
        name, j = group(s, skip_space(s, j))
        closing = re.compile(r"\\(begin|end)\s*\{" + re.escape(name) + r"\}")
        depth, stop, after = 1, end, end
        for m in closing.finditer(s, j, end):
            depth += 1 if m[1] == "begin" else -1
            if depth == 0:
                stop, after = m.start(), m.end()
                break
        if name in FIGURE_ENVS:
            self.emit(f"\n\n{FIGURE}\n\n", i)
            return after
        if name in MATH_ENVS:
            self.math(s[j:stop], i, True)
            return after
        if name == "figure":
            self.run(self.options(j), stop)
            return after
        k = j
        for _ in range(ENV_ARGS.get(name, 0)):
            k = argument(s, k)[2]
        if name in TABLE_ENVS:
            rows = self.table(s[k:stop], i)
            text = boxed_text(rows)
            if text:
                self.emit(f"\n\n{text}\n\n", i, stop)
            else:
                body = "\r".join(" | ".join(r).replace("\n", " ").replace(f" | {FIGURE}", f" {FIGURE}") for r in rows)
                self.emit(f"\n\n{TABLE}{body}{ENDTABLE}\n\n", i, stop)
        elif name in LIST_ENVS:
            self.list(name, i, k, stop)
        else:
            if name in ("center", "minipage", "flushleft", "flushright", "multicols"):
                k = self.options(k)
            center = name == "center"
            self.emit("\n\n" + (CENTER if center else ""), i)
            self.run(k, stop)
            self.emit((UNCENTER if center else "") + "\n\n", stop)
        return after

    def options(self, j):
        k = skip_space(self.s, j)
        while k < len(self.s) and self.s[k] == "[":
            j = group(self.s, k, "[", "]")[1]
            k = skip_space(self.s, j)
        return j

    def list(self, name, i, k, stop):
        s, options = self.s, ""
        m = skip_space(s, k)
        if m < len(s) and s[m] == "[":
            options, k = group(s, m, "[", "]")
        numbered = "enum" in name
        depth = sum(1 for l in self.lists if l["numbered"]) + numbered
        styles = {1: lambda n: f"{n}.", 2: lambda n: f"{chr(96 + n)}.", 3: lambda n: f"{roman(n)}."}
        style = styles.get(depth, styles[1]) if numbered else (lambda n: "•")
        if numbered and re.search(r"\\alph|label=\(?a|^a", options):
            style = styles[2]
        start = re.search(r"start\s*=\s*(\d+)", options)
        n = self.last_count.get(depth, 0) if "resume" in options else int(start[1]) - 1 if start else 0
        counter = re.compile(r"\s*\\setcounter\{enumi+\}\{(\d+)\}").match(s, k)
        if counter and numbered:
            n = int(counter[1])
        self.lists.append({"n": n, "style": style, "numbered": numbered})
        self.run(k, stop)
        top = self.lists.pop()
        if numbered:
            self.last_count[depth] = top["n"]
        self.emit(f"\n\n{CLOSE}{len(self.lists)}\n\n", stop)

    def table(self, body, at):
        rows, cell, row, i, depth = [], "", [], 0, 0
        while i < len(body):
            if body.startswith("\\\\", i) and depth == 0:
                row.append(cell)
                rows.append(row)
                row, cell, i = [], "", i + 2
                continue
            if body[i] == "\\":
                m = re.compile(r"\\(begin|end)\s*\{").match(body, i)
                depth += {"begin": 1, "end": -1}[m[1]] if m else 0
                cell, i = cell + body[i:i + 2], i + 2
                continue
            if body[i] == "{":
                _, j = group(body, i)
                cell, i = cell + body[i:j], j
                continue
            if body[i] == "&" and depth == 0:
                row.append(cell)
                cell = ""
            else:
                cell += body[i]
            i += 1
        rows.append(row + [cell])
        lines = []
        for r in rows:
            cells = [self.sub(c, at) for c in r]
            figure = any(FIGURE in c for c in cells)
            cells = [cell_text(c) for c in cells]
            if any(cells) or figure:
                lines.append(cells + ([FIGURE] if figure else []))
        return lines


def cell_text(rendered):
    """Text of a table cell. The items of a list keep one line each."""
    rendered = re.sub(ITEM + r"\d([^" + LABEL + "]*)" + LABEL, r"\r\1 ", rendered)
    rendered = re.sub(CLOSE + r"\d", "", rendered)
    text = re.sub(r"[^\S\r]+", " ", CONTROL.sub("", rendered))
    return re.sub(r" *\r+ *", "\n", text).strip()


def boxed_text(rows):
    """Text of a table used only as a frame, or "" for a real table.

    Three layouts are common: a box around one column of text, a list whose bullets have
    their own column, and calculation programs side by side. The programs are read one
    after the other, their wording is unchanged.
    """
    if any(FIGURE in r for r in rows):
        return ""
    width = max((len(r) for r in rows), default=0)
    columns = [[r[k] for r in rows if k < len(r) and r[k]] for k in range(width)]
    columns = [c for c in columns if c]
    markers = {r[0] for r in rows[1:]}
    if width == 2 and len(rows) > 2 and markers and markers <= {"", "•", "-", "--"} \
            and all(len(r) == 2 and r[1] for r in rows) and len("".join(r[1] for r in rows)) > 40:
        first = rows[0][0]
        lead = [] if first in ("", "•", "-", "--") else [first]
        return "\n".join(lead + [f"{r[0]} {r[1]}".strip() if not (lead and r is rows[0]) else r[1] for r in rows])
    one_column = len(columns) == 1 and sum(map(len, columns[0])) > 20
    programs = len(columns) > 1 and all(re.match(r"programme\b", c[0], re.I) and len("".join(c)) > 40
                                        for c in columns)
    return "\n".join("\n".join(c) for c in columns) if one_column or programs else ""


def roman(n):
    return ["", "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"][n] if n < 11 else str(n)


def tidy(text):
    text = CONTROL.sub("", text).replace("\xa0", " ").replace("\u202f", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r" ([,.)\]])(?!\d)", r"\1", text)
    text = re.sub(r"([(\[]) ", r"\1", text)
    return re.sub(r"\n+", "\n", text).strip()


def parse(source):
    """Blocks of the document body, in reading order."""
    source = strip_comments(source.replace("\r\n", "\n").replace("\r", "\n"))
    begin = re.search(r"\\begin\s*\{document\}", source)
    end = re.search(r"\\end\s*\{document\}", source)
    start = begin.end() if begin else 0
    renderer = Renderer(source, macros(source))
    renderer.run(start, end.start() if end else len(source))
    text = "".join(renderer.out)
    newlines = [m.start() for m in re.finditer("\n", source)]

    def line(offset):
        return bisect_right(newlines, offset - 1) + 1 if offset else 1

    blocks, depth, center = [], 0, 0
    at = 0
    for part in re.split(r"(\n\s*\n)", text):
        span = (at, at + len(part))
        at = span[1]
        if not part.strip():
            continue
        lead = len(part) - len(part.lstrip())
        tail = len(part.rstrip())
        lines = (line(renderer.pos[span[0] + lead]), line(renderer.pos[span[0] + tail - 1]))
        close = re.search(CLOSE + r"(\d)", part)
        opened, centered = part.count(CENTER), center > 0 or CENTER in part
        center += opened - part.count(UNCENTER)
        if close:
            depth = int(close[1])
            part = re.sub(CLOSE + r"\d", "", part)
        kind, label = "par", ""
        m = re.search(ITEM + r"(\d)([^" + LABEL + "]*)" + LABEL, part)
        if m:
            depth, label, kind = int(m[1]), m[2], "item"
            part = part[:m.start()] + part[m.end():]
        if TABLE in part:
            kind = "table" if kind == "par" else kind
            has_figure = FIGURE in part
            body = part.replace("\r", "\n")
            blocks.append(Block("table", tidy(body), depth, label, False, centered, lines))
            if has_figure:
                blocks.append(Block("figure", "", depth, "", False, centered, lines))
            continue
        if FIGURE in part:
            blocks.append(Block("figure", tidy(part), depth, label, False, centered, lines))
            continue
        plain = re.sub(BOLD + "[^" + UNBOLD + "]*" + UNBOLD, "", part)
        plain = CONTROL.sub("", plain)
        bold = BOLD in part and not re.search(r"\w", re.sub(r"\d+([,.]\d+)? ?(points?|pts?)", "", plain))
        content = tidy(part)
        if content or label:
            opening = re.match(r"[\s\x0e]*" + BOLD + "([^" + UNBOLD + "]*)" + UNBOLD, part)
            blocks.append(Block(kind, content, depth, label, bold, centered, lines,
                                tidy(opening[1]) if opening else ""))
    return Document(blocks, renderer.unknown)


def decode(data):
    for encoding in ("utf-8-sig", "cp1252", "mac_roman"):
        try:
            return C1.sub("", data.decode(encoding)), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1"), "latin-1"
