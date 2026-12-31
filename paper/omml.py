"""Small native Office Math (OMML) builders for the manuscript formulas.

The paper previously used plain-text placeholders such as ``S_α`` and
``max_{c∈Desc(n)}``.  These helpers produce genuine Word math zones
(``m:oMath``) so fractions, summations, subscripts, accents and limits are
editable formulas rather than typewriter text.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls


def _r(text: str, plain: bool = False) -> str:
    m_rpr = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    w_rpr = (
        '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>'
        '<w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr>'
    )
    return f'<m:r>{m_rpr}{w_rpr}<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def sub(base: str, lower: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{lower}</m:sub></m:sSub>"


def sup(base: str, upper: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{upper}</m:sup></m:sSup>"


def subsup(base: str, lower: str, upper: str) -> str:
    return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{lower}</m:sub><m:sup>{upper}</m:sup></m:sSubSup>"


def frac(numer: str, denom: str) -> str:
    return f"<m:f><m:num>{numer}</m:num><m:den>{denom}</m:den></m:f>"


def delim(inner: str, begin: str = "(", end: str = ")") -> str:
    return (
        "<m:d><m:dPr>"
        f'<m:begChr m:val="{escape(begin)}"/><m:endChr m:val="{escape(end)}"/>'
        f"</m:dPr><m:e>{inner}</m:e></m:d>"
    )


def nary_sum(lower: str, body: str) -> str:
    return (
        "<m:nary><m:naryPr>"
        '<m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>'
        "</m:naryPr>"
        f"<m:sub>{lower}</m:sub><m:sup/><m:e>{body}</m:e></m:nary>"
    )


def limlow(base: str, lower: str) -> str:
    return f"<m:limLow><m:e>{base}</m:e><m:lim>{lower}</m:lim></m:limLow>"


def accent(base: str, char: str) -> str:
    return f'<m:acc><m:accPr><m:chr m:val="{char}"/></m:accPr><m:e>{base}</m:e></m:acc>'


def sqrt(inner: str) -> str:
    return (
        "<m:rad><m:radPr><m:degHide m:val=\"1\"/></m:radPr><m:deg/>"
        f"<m:e>{inner}</m:e></m:rad>"
    )


def omath(inner: str, display: bool = False, center: bool = True):
    """Return a native OMML element ready to be appended to a paragraph."""

    if display:
        align = '<m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>' if center else ""
        xml = (
            f"<m:oMathPara {nsdecls('m', 'w')}>{align}"
            f"<m:oMath>{inner}</m:oMath></m:oMathPara>"
        )
    else:
        # Inline math is set slightly smaller so that its Cambria Math glyphs
        # sit visually closer to the 10.5 pt Chinese body text.
        inner = inner.replace('w:val="21"', 'w:val="19"')
        xml = f"<m:oMath {nsdecls('m', 'w')}>{inner}</m:oMath>"
    return parse_xml(xml)


# ---------- Commonly used atoms ----------
def _x():
    return _r("x")


def _pi():
    return _r("π")


def _s_alpha_c() -> str:
    return sub(_r("S"), _r("α")) + delim(_r("c"))


def _s_alpha() -> str:
    return sub(_r("S"), _r("α"))


def _exec_open() -> str:
    return _r("Exec", plain=True) + delim(_r("s,π"))


def _desc_n() -> str:
    return _r("Desc", plain=True) + delim(_r("n"))


def _h_n() -> str:
    return _r("h") + delim(_r("n"))


# ---------- Display equations ----------
def equation_exec() -> str:
    n_rk = sub(_r("N"), sub(_r("r"), _r("k")))
    n_r1 = sub(_r("N"), sub(_r("r"), _r("1")))
    comp = delim(n_rk + _r(" ∘ … ∘ ") + n_r1)
    return (
        _r("Exec", plain=True)
        + delim(_r("s,π"))
        + _r("=")
        + comp
        + delim(_r("s"), "{", "}")
        + _r(",   1 ≤ k ≤ H")
    )


def equation_lexical() -> str:
    tfidf = sub(_r("TF‑IDF", plain=True), _r("4"))
    arg = (
        tfidf
        + delim(_r("q"))
        + _r(",")
        + tfidf
        + delim(sub(_r("q"), _r("i")))
    )
    summand = _r("cos", plain=True) + delim(arg)
    lower = _r("i∈Top-k(q,c)")
    return (
        _r("L")
        + delim(_r("q,c"))
        + _r("=")
        + frac(_r("1"), _r("k"))
        + nary_sum(lower, summand)
    )


def equation_dense() -> str:
    arg = (
        _r("h")
        + delim(_r("q"))
        + _r(",")
        + _r("h")
        + delim(sub(_r("q"), _r("i")))
    )
    summand = _r("cos", plain=True) + delim(arg)
    lower = _r("i∈Top-k(q,c)")
    return (
        _r("D")
        + delim(_r("q,c"))
        + _r("=")
        + frac(_r("1"), _r("k"))
        + nary_sum(lower, summand)
        + _r(",   k=3")
    )


def equation_score() -> str:
    d_tilde = accent(_r("D"), "̃")
    return (
        _s_alpha_c()
        + _r("=")
        + _r("α")
        + _r(" L")
        + delim(_r("q,c"))
        + _r("+")
        + delim(_r("1−α"))
        + d_tilde
        + delim(_r("q,c"))
        + _r(",   α=0.9")
    )


def equation_calibrator() -> str:
    p_hat = accent(_r("p"), "̂")
    w_t = sup(_r("w"), _r("T", plain=True))
    return (
        p_hat
        + _r("=")
        + _r("σ")
        + delim(w_t + _r("φ") + delim(_r("q,c")) + _r("+b"))
        + _r(",   C=0.3")
    )


# ---------- Inline math atoms ----------
def inline_math(tag: str) -> str:
    if tag == "g_ert":
        return _r("G=(E,R,T)")
    if tag == "pi_seq":
        return _r("π=") + delim(sub(_r("r"), _r("1")) + _r(",…, ") + sub(_r("r"), _r("k")))
    if tag == "n_r":
        return sub(_r("N"), _r("r")) + delim(_r("e"))
    if tag == "exec_spi":
        return _exec_open()
    if tag == "exec_spi_star":
        return _r("Exec", plain=True) + delim(_r("s,π*"))
    if tag == "c_h":
        return sub(_r("C"), _r("H")) + delim(_r("s"))
    if tag == "c_h_set":
        inner = (
            _r("π:")
            + _exec_open()
            + _r("≠∅,  1≤|π|≤H")
        )
        return sub(_r("C"), _r("H")) + delim(_r("s")) + _r("=") + delim(inner, "{", "}")
    if tag == "pi_star":
        return _r("π*")
    if tag == "m_mem":
        return (
            _r("M=")
            + delim(
                delim(sub(_r("q"), _r("i")) + _r(",") + sub(_pi(), _r("i"))),
                "{",
                "}",
            )
        )
    if tag == "s_alpha_c":
        return _s_alpha_c()
    if tag == "s_alpha":
        return _s_alpha()
    if tag == "desc_n":
        return _desc_n()
    if tag == "h_n":
        return _h_n()
    if tag == "h_max":
        max_op = limlow(_r("max", plain=True), _r("c∈Desc(n)"))
        return _h_n() + _r("=") + max_op + _r(" ") + _s_alpha_c()
    if tag == "neg_h":
        return _r("−") + _h_n()
    if tag == "f_c":
        return _r("f") + delim(_r("c")) + _r("=") + _s_alpha_c()
    if tag == "p_raw":
        return sub(_r("p"), _r("raw", plain=True)) + delim(_r("k"))
    if tag == "p_hat_ge_tau":
        return accent(_r("p"), "̂") + _r("≥τ")
    if tag == "p_hat":
        return accent(_r("p"), "̂")
    if tag == "ucb":
        return (
            _r("Q")
            + delim(_r("a"))
            + _r("+C")
            + sqrt(frac(_r("ln N(parent)"), _r("N(a)")))
        )
    raise KeyError(f"Unknown inline math tag: {tag}")


# Replace literal formula fragments in prose with native inline math.  Longer
# expressions must come first so that their components are not replaced early.
INLINE_REPLACEMENTS = [
    ("h(n)=max_{c∈Desc(n)} S_α(c)", "h_max"),
    ("f(c)=S_α(c)", "f_c"),
    ("π=(r_1,...,r_k)", "pi_seq"),
    ("M={(q_i,π_i)}", "m_mem"),
    ("C_H(s)={π:Exec(s,π)≠∅,1≤|π|≤H}", "c_h_set"),
    ("Q(a)+C√(ln N(parent)/N(a))", "ucb"),
    ("C_H(s)", "c_h"),
    ("N_r(e)", "n_r"),
    ("Exec(s,π*)", "exec_spi_star"),
    ("Exec(s,π)", "exec_spi"),
    ("S_α(c)", "s_alpha_c"),
    ("S_α", "s_alpha"),
    ("Desc(n)", "desc_n"),
    ("−h(n)", "neg_h"),
    ("h(n)", "h_n"),
    ("p_raw(k)", "p_raw"),
    ("p̂≥τ", "p_hat_ge_tau"),
    ("π*", "pi_star"),
    ("G=(E,R,T)", "g_ert"),
    ("p̂", "p_hat"),
]


def apply_inline_markup(text: str) -> str:
    for raw, tag in INLINE_REPLACEMENTS:
        text = text.replace(raw, f"⟦{tag}⟧")
    return text
