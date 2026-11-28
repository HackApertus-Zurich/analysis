"""Outcome of a judgement, read deterministically from its Dispositiv, and the outcome sentence of a summary.

The dataset's `outcome` column is wrong on many rows, and the model's reading of the result and of the consequences
(annulled, confirmed, remanded) was unreliable. So the gold result, the consequences and the appellant come from
the judgement text itself, and the closing sentence of each summary is built by code from them.
"""
from __future__ import annotations

import re

from summarize.judgement import split_judgement

OUTCOMES = ("approved", "partial_approval", "dismissed", "inadmissible", "moot")

_OUTCOME_PATTERNS = {
    "de": [("partial_approval", r"teilweise\s+gutgeheissen|teilweise\s+gutzuheissen|teilweise\s+stattgegeben|heisst\b[^.;]{0,60}\bteilweise\s+gut\b"),
           ("inadmissible", r"nicht\s+eingetreten|Nichteintreten|unzulässig|tritt\b[^.;]{0,40}nicht\s+ein\b"),
           ("moot", r"gegenstandslos|abgeschrieben"), ("dismissed", r"nicht\s+gutgeheissen|nicht\s+stattgegeben|abgewiesen|weist\b[^.;]{0,60}\bab\b"),
           ("approved", r"gutgeheissen|stattgegeben|stattzugeben|heisst\b[^.;]{0,60}\bgut\b")],
    "fr": [("partial_approval", r"partiellement\s+admis|admis\s+partiellement|admet\s+partiellement|partiellement\s+accueilli"), ("inadmissible", r"irrecevable|n.entre\s+pas\s+en\s+matière"),
           ("moot", r"sans\s+objet|radié|rayée?s?\s+du\s+rôle|rayée?\b"), ("dismissed", r"pas\s+admis|rejeté|écarté|rejette"), ("approved", r"\badmis|\badmet\b|\baccueilli")],
    "it": [("partial_approval", r"parzialmente\s+accolto"), ("inadmissible", r"inammissibile|non\s+entrare"),
           ("moot", r"privo\s+di\s+oggetto|stralciat"), ("dismissed", r"respint"), ("approved", r"accolto")],
}
_APPEAL = re.compile(
    r"Beschwerde|Revisionsgesuch|Gesuch|Klage|Berufung|Rekurs|Anzeige|recours|demande|requête|action|dénonciation|ricorso|istanza|domanda|azione|denuncia",
    re.I,
)
_SKIP = re.compile(
    r"Ausstand|récusation|ricusazione|aufschiebende\s+Wirkung|effet\s+suspensif|effetto\s+sospensivo|Sistierung|suspension|sospensione"
    r"|Rechtspflege|Prozessführung|assistance\s+judiciaire|gratuito\s+patrocinio|vorsorgliche\s+Massnahmen|mesures\s+provisionnelles",
    re.I,
)
_SUBSIDIARY = re.compile(r"subsidiär|subsidiaire|sussidiari", re.I)
_NO_ITEM = re.compile(r"\n\s*\d+\.\s*\n")


def classify_sentence(text: str, langs=("de", "fr", "it")) -> str | None:
    """Outcome class of a short text: the pattern that matches earliest, over the given languages."""
    best = None
    for lang in langs:
        for cls, pat in _OUTCOME_PATTERNS[lang]:
            m = re.search(pat, text, re.I)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), cls)
    return best[1] if best else None


def _appeal_clause_class(item: str) -> str | None:
    """Class of the first appeal clause (appeal word followed by a verb of decision) anywhere in the item."""
    for m in _APPEAL.finditer(item):
        clause = re.split(r"(?<=[a-zäöü])\.\s+[A-ZÄÖÜ]", item[m.start(): m.start() + 300])[0]
        cls = classify_sentence(clause)
        if cls:
            return cls
    return None


def dispositiv_items(text: str) -> list[str]:
    dispo = split_judgement(text)["dispositiv"]
    return [i.strip() for i in _NO_ITEM.split(dispo)[1:]] or [dispo]


def _main_item(items: list[str]) -> tuple[int | None, str | None]:
    """(index, class) of the item that decides the main appeal.

    Items on recusal, suspension, interim measures and legal aid are skipped. Subsidiary-remedy items count only
    when the main remedy is inadmissible, because then the subsidiary one carries the decision.
    """
    main, sub = None, None
    for i, item in enumerate(items):
        if _SKIP.search(item):
            continue
        cls = _appeal_clause_class(item)
        if cls is None:
            continue
        if _SUBSIDIARY.search(item):
            sub = sub or (i, cls)
        elif main is None:
            main = (i, cls)
    if main and main[1] == "inadmissible" and sub and sub[1] != "inadmissible":
        return sub
    if main or sub:
        return main or sub
    for i, item in enumerate(items):  # no appeal clause: first classifiable item that is not skipped
        cls = None if _SKIP.search(item) else classify_sentence(item)
        if cls:
            return i, cls
    return None, None


def gold_outcome(text: str) -> str | None:
    """Outcome class read from the judgement's own Dispositiv, or None.

    The dataset's `outcome` column is wrong on many rows, so this is the reference for every outcome check.
    """
    return _main_item(dispositiv_items(text))[1]


def classify_outcome(text: str, lang: str) -> str | None:
    """Outcome class stated in the last paragraph of a summary."""
    last = [p for p in text.strip().split("\n") if p.strip()][-1:] or [""]
    return classify_sentence(last[0], (lang,))


# ----------------------------------------------------------------------------- parties

SUVA_RE = re.compile(
    r"\bSuva\b|\bSUVA\b|\bCNA\b|\bINSAI\b|Unfallversicherungsanstalt|Caisse nationale suisse d.assurance|Istituto nazionale svizzero di assicurazione contro gli infortuni"
)
_PARTIES = re.compile(r"Verfahrensbeteiligte|Participants(?: à la procédure)?|Partecipanti(?: al procedimento)?", re.I)
_REP = re.compile(
    r"vertreten durch|représenté|représentée|rappresentat|Rechtsanwalt|Rechtsanwältin|Fürsprech|avocat|avvocat|\bMe\s|Rechtsschutz|protection juridique|Protekta|ARAG|Rechtsvertreter|patrocinat|\bavv\.|Procap|Pro Infirmis|Inclusion Handicap|Procura",
    re.I,
)
_ROLE_APPELLANT = re.compile(r"^\W*(Beschwerdeführer(?:in|innen)?|Beschwerdeführende|recourant(?:e|es|s)?|ricorrent[ei]|insorgent[ei])\b", re.I)
_ROLE_RESPONDENT = re.compile(r"^\W*(Beschwerdegegner(?:in|innen)?|intimé(?:e|es|s)?|opposant(?:e|es|i)?|opponente|resistente|convenut[ao])\b", re.I)
_FEMALE_ROLE = re.compile(r"(?:in|innen|e|es|a)\b[\W]*$", re.I)
_ADDRESS = re.compile(r"\b\d{4}\s+[A-ZÀ-Ý]|strasse\b|Strasse\b|\brue\b|avenue|\bchemin\b|Postfach|case postale|\broute\b|\bvia\b|Platz\b|\bquai\b|^\d+\b", re.I)
_AI = re.compile(r"IV-Stelle|Office de l.assurance-invalidité|Office cantonal AI|\boffice AI\b|Ufficio AI|Ufficio dell.assicurazione per l.invalidità", re.I)
_AUSGLEICH = re.compile(r"Ausgleichskasse|caisse(?: \w+)? de compensation|cassa(?: \w+)? di compensazione", re.I)
_BSV = re.compile(r"Bundesamt für Sozialversicherung|Office fédéral des assurances sociales|\bOFAS\b|\bBSV\b|Ufficio federale delle assicurazioni sociali", re.I)
_INSURER = re.compile(r"Versicherung|[Aa]ssurances?\b|[Aa]ssicurazion[ei]|Helsana|\bCSS\b|Groupe Mutuel|Mutuel|Sanitas|Visana|SWICA|Swica|AXA|Allianz|Generali|Vaudoise|Mobiliar|Baloise|Basler|Zurich|Kranken|Unfall|Suva|CNA|INSAI|Assura|Concordia|Sympany|KPT|Atupri|Assekuranz|Helvetia|Pensionskasse|Vorsorge|prévoyance|Stiftung|\bHDI\b|Swiss Life|\bEGK\b|Agrisano|Aquilana|Intras|Philos|Provida|Sana24|Galenos|ÖKK|Vivao|Supra|Kolping|Innova|Mutuel|Axa|Ersatzkasse|Krankenkasse", re.I)
_COMPANY = re.compile(r"\b(?:AG|GmbH|SA|Sàrl|SARL|S\.à r\.l\.|Sagl|Genossenschaft|Fondation|Ltd)\b")
_PERSON = re.compile(r"^[A-Z](?:\.[A-Z])?\.?_{2,}|^[A-Z]\.[_ ]|^Mme?\b|^M\.\b|^Mmes?\b|^Herr\b|^Frau\b|^Madame|^Monsieur|^[A-Z]\.________")
_SOCIAL = re.compile(r"[Vv]ersicherung|assurance|assicurazione|\bAHV\b|\bAVS\b|Ergänzungsleistung|prestations complémentaires|prestazioni complementari|IV-Stelle|\bIVG\b|Invalidenversicherung|invalidità|\bAI\b|Prävention|prévoyance|Vorsorge|Krankenkasse", re.I)
_WELFARE = re.compile(r"Sozialhilfe|assistance sociale|aide sociale|assistenza sociale|Sozialhilfegesetz|sostegno sociale|Fürsorge", re.I)
_REP_SPLIT = re.compile(r",?\s*(?:vertreten durch|représenté(?:e|s)? par|rappresentat[oa] da|patrocinat[oa] da)", re.I)
PARTY_CLASSES = ("insurer", "ai_office", "ausgleichskasse", "bsv", "company", "insured", "other")


def suva_in_text(text: str) -> bool:
    """True if the Suva (CNA, INSAI) is mentioned anywhere in the judgement. See `suva_is_party`."""
    return bool(SUVA_RE.search(text))


def suva_is_party(text: str) -> bool:
    """True only if the Suva is a party of this judgement: named in the header's parties or in the Dispositiv.

    A mention in the reasoning (a comparison with another case, a cited ruling) does not make it a party, so a
    summary of a case against another insurer never says "Suva".
    """
    return bool(SUVA_RE.search(header_roles(text)["parties_text"]) or SUVA_RE.search(split_judgement(text)["dispositiv"]))


def party_class(block: str) -> str:
    """Class of one party block of the header: insurer, ai_office, ausgleichskasse, bsv, company, insured or other."""
    if not block:
        return "other"
    if _AUSGLEICH.search(block):
        return "ausgleichskasse"
    if _AI.search(block):
        return "ai_office"
    if _BSV.search(block):
        return "bsv"
    if _INSURER.search(block):
        return "insurer"
    if _COMPANY.search(block):
        return "company"
    if _PERSON.search(block.strip()):
        return "insured"
    return "other"


def header_roles(text: str) -> dict:
    """Roles of the header: `{"appellant": class, "respondent": class, "appellant_f": bool, "respondent_f": bool}`.

    The party named just before the `recourant(e)` / `Beschwerdeführer(in)` line is the appellant, the one before
    `intimé(e)` / `Beschwerdegegner(in)` the respondent. Representative lines ("vertreten durch", "représenté par",
    lawyers, legal-protection insurers) are ignored. Missing roles are absent from the dict.
    """
    header = split_judgement(text)["header"]
    m = _PARTIES.search(header)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", header[m.end():] if m else header) if b.strip()]
    seg_end = re.search(r"Gegenstand|Objet|Oggetto", header)
    out: dict = {"social": bool(_SOCIAL.search(header)), "parties_text": header[m.end() if m else 0: seg_end.start() if seg_end else len(header)]}
    party = None
    for b in blocks:
        first = re.sub(r"\s+", " ", b)
        if _ROLE_APPELLANT.match(first) and party is not None and "appellant" not in out:
            out["appellant"], out["appellant_f"] = party_class(party), _female(first)
            party = None
        elif _ROLE_RESPONDENT.match(first) and party is not None and "respondent" not in out:
            out["respondent"], out["respondent_f"] = party_class(party), _female(first)
            party = None
        elif _REP.search(first) and (rep_split := _REP_SPLIT.split(first)[0].strip(" ,")) and len(rep_split) >= 3 and not _REP.search(rep_split):
            if party is None or m is None:
                party = rep_split  # "A.________, vertreten durch Rechtsanwalt X": the party is the part in front of the representative
        elif re.match(r"^(?:contre|gegen|contro)\b", first, re.I) or _REP.search(first) or len(first) < 3 or (_ADDRESS.search(first) and party_class(b) == "other"):
            continue
        elif party is None or m is None:
            party = b  # after the participants heading the first block names a party, later ones are managers or co-parties
    if any(out.get(k) in ("insurer", "ai_office", "ausgleichskasse", "bsv") for k in ("appellant", "respondent")):
        out["social"] = True  # a social insurer among the parties makes the case a social-insurance one
    elif _WELFARE.search(header[seg_end.start():] if seg_end else header):
        out["social"] = False  # welfare (Sozialhilfe) is not social insurance: its appellants are not "insured persons"
    return out


def _female(role: str) -> bool | None:
    """Gender of a role word: True female, False male, None unknown.

    The Italian role words ("ricorrente", "opponente", "insorgente") are the same for both genders, so they say nothing.
    """
    w = re.match(r"^\W*(\w+)", role)
    word = w.group(1).lower() if w else ""
    if word in {"ricorrente", "ricorrenti", "opponente", "opponenti", "insorgente", "insorgenti", "resistente", "resistenti"} or word.startswith(("convenut", "ricorrent", "opponent")):
        return None
    return word.endswith(("in", "innen", "ante", "ée", "ées", "ente")) and not word.endswith("intimé")


_APP_FALLBACK = [(re.compile(r"insured|patient|claimant|employee|person concerned", re.I), "insured"), (re.compile(r"disability insurance|AI office|IV office", re.I), "ai_office"),
                 (re.compile(r"compensation fund", re.I), "ausgleichskasse"), (re.compile(r"federal social insurance|FSIO|BSV|OFAS", re.I), "bsv"),
                 (re.compile(r"insurer|insurance|Suva|CNA|accident", re.I), "insurer"), (re.compile(r"company|employer|corporation", re.I), "company")]


def appellant_code(text: str, fallback: str = "") -> str:
    """Who filed the appeal: one of `PARTY_CLASSES`, read from the header, else from the skeleton's free text."""
    roles = header_roles(text)
    if "appellant" in roles:
        a = roles["appellant"]
        return "other" if a == "insured" and not roles["social"] else a  # a taxpayer is not an insured person
    for pat, code in _APP_FALLBACK:
        if pat.search(fallback or ""):
            return code
    return "other"


def insured_gender(text: str) -> str | None:
    """`f` or `m` for the insured person: from the header role word if the insured is a party and the word shows it, else by counting forms.

    Italian role words carry no gender, and "patrocinato/a" says nothing about the insured, so Italian relies on the
    agreement forms in the text ("la ricorrente", "l'assicurata", ...).
    """
    roles = header_roles(text)
    for role in ("appellant", "respondent"):
        if roles.get(role) == "insured" and roles.get(f"{role}_f") is not None:
            return "f" if roles[f"{role}_f"] else "m"
    fem = len(re.findall(r"l.assurée|une assurée|die Versicherte|eine Versicherte|la personne assurée sa|l.assicurata|\bla ricorrente|\bla opponente", text, re.I))
    masc = len(re.findall(r"l.assuré\b|un assuré|der Versicherte\b|ein Versicherter|l.assicurato|\bil ricorrente|\bil opponente", text, re.I))
    if fem == masc:
        return None
    return "f" if fem > masc else "m"


# ----------------------------------------------------------------------------- procedure and courts

_IV = re.compile(r"Invalidenversicherung|assurance-invalidité|assicurazione per l.invalidità|\bIVG\b|\bLAI\b|IV-Stelle|office AI|Ufficio AI", re.I)
_FEDERAL_COURT_LOWER = re.compile(r"Bundesverwaltungsgericht|Tribunal administratif fédéral|Tribunale amministrativo federale")


def outcome_context(text: str, appellant_fallback: str = "") -> dict:
    """Facts of the judgement the closing sentence depends on, all read from the text."""
    header = split_judgement(text)["header"]
    roles = header_roles(text)
    return {
        "appellant": appellant_code(text, appellant_fallback), "respondent": roles.get("respondent", "other") if roles.get("social") or roles.get("respondent") != "insured" else "other",
        "suva": suva_is_party(text), "procedure": "ruling" if _IV.search(header) else "opposition",
        "lower": "federal" if _FEDERAL_COURT_LOWER.search(header) else "cantonal",
        "gender": insured_gender(text),
        "withdrawn": withdrawn(text),
    }


_WITHDRAWAL_DISPO = re.compile(
    r"par suite (?:du|de son) retrait|à la suite du retrait|suite au retrait|retrait du recours|retiré|infolge (?:des )?(?:Beschwerde)?[Rr]ückzug|zufolge (?:des )?Rückzug|Rückzug|zurückgezogen|a seguito del ritiro|ritiro del ricorso|ritirato",
    re.I,
)
_WITHDRAWAL_REASONS = re.compile(
    r"(?:Beschwerde|Einsprache|Gesuch)\w*\s+(?:wurde\s+|wird\s+|ist\s+)?(?:am\s+[\d. \w]+?\s+)?zurückgezogen|Rückzug\s+(?:der|seiner|ihrer)\s+Beschwerde|retiré\s+(?:son|le|ce)\s+recours|retrait\s+(?:du|de\s+son)\s+recours|ritirato\s+il\s+(?:suo\s+)?ricorso|ritiro\s+del\s+ricorso",
    re.I,
)


def withdrawn(text: str) -> bool:
    """True if the case ended because the appeal was withdrawn: said in the Dispositiv, else in the considerations."""
    sec = split_judgement(text)
    reasons = re.sub(r"(?:weder\b[^.;,]{0,120}|\bnicht\b|n.a pas|\bpas\b|non ha|\baucun\b)\s+[^.;,]{0,60}?(?:zurückgezogen|retiré|ritirato)", " ", sec["considerations"], flags=re.I)  # "nicht zurückgezogen"
    return bool(_WITHDRAWAL_DISPO.search(" ".join(dispositiv_items(text))) or _WITHDRAWAL_REASONS.search(reasons))


# ----------------------------------------------------------------------------- consequences

_VERB = re.compile(
    r"(?P<annulled>aufgehoben|aufzuheben|annulé|annullat)|(?P<confirmed>bestätigt|confirmé|confermat)"
    r"|(?P<reformed>abgeändert|reformiert|réformé|modifié|riformat|modificat)|(?P<remanded>zurückgewiesen|renvoy(?:é|er)|renvoie|renvoient|rinviat|rinvia|retourné)",
    re.I,
)
_COST = re.compile(
    r"Gerichtskosten|Prozesskosten|Parteikosten|Parteientschädigung|Kostenverlegung|Kostenverteilung|Neuverlegung|Kostenentscheid|Kosten des (?:kantonalen|vorangegangenen|vorinstanzlichen)"
    r"|frais judiciaires|frais et dépens|dépens|frais de (?:la )?procédure|frais de justice|spese giudiziarie|ripetibili|spese processuali|ripartizione delle spese",
    re.I,
)
_LOWER_OBJ = re.compile(r"angefochtene[nsr]?\s+Entscheid|décision attaquée|decisione impugnata|Urteil|arrêt|jugement|sentenza|Beschluss|Verwaltungsgericht|Kantonsgericht|Obergericht|Tribunal|Cour\b|Gericht", re.I)
_DECISION_OBJ = re.compile(r"Einspracheentscheid(?:e|en)?|décisions? sur opposition|decisioni? su opposizione|Verfügung(?:en)?|\bdécisions?\b|\bdecisioni?\b", re.I)
_DECISION_OF_COURT = re.compile(r"décision\s+(?:de\s+la\s+|du\s+|de\s+l.)?(?:Cour|Tribunal|Chambre|autorité cantonale)|decisione\s+(?:della|del)\s+(?:Corte|Tribunale)", re.I)
_OPPOSITION = re.compile(r"Einspracheentscheid(?:e|en)?|décisions? sur opposition|decisioni? su opposizione", re.I)
_LOWER_T = re.compile(
    r"Vorinstanz|kantonale[sn]?\s+Gericht|arrêt cantonal|jugement cantonal|décision cantonale|kantonale[rn]?\s+(?:Urteil|Entscheid)|Kantonsgericht|Obergericht|Verwaltungsgericht|Sozialversicherungsgericht|Versicherungsgericht|Bundesverwaltungsgericht|Tribunal administratif fédéral|Tribunal cantonal"
    r"|Tribunal des assurances|Tribunal arbitral|Cour de justice|Cour des assurances|Chambre des assurances|Cour cantonale|autorité précédente|autorité cantonale|instance précédente|juridiction cantonale|juridiction précédente|Tribunale cantonale|Tribunale delle assicurazioni|autorità inferiore|Tribunale amministrativo",
    re.I,
)
_ROLE_APP_T = re.compile(r"Beschwerdeführer(?:in|innen)?|recourant(?:e|es|s)?|ricorrente|insorgente", re.I)
_ROLE_RES_T = re.compile(r"Beschwerdegegner(?:in|innen)?|intimé(?:e|es|s)?|opposant(?:e|es)?|opponente|resistente", re.I)
_NAMED_T = [(re.compile(r"Ausgleichskasse|caisse de compensation|cassa di compensazione", re.I), "ausgleichskasse"),
            (re.compile(r"IV-Stelle|office AI|Office de l.assurance-invalidité|Ufficio AI", re.I), "ai_office"),
            (re.compile(r"Suva|CNA\b|INSAI|assureur|Versicherer|Unfallversicherung|assicuratore|caisse|Kasse", re.I), "insurer")]
_ADMIN_T = re.compile(r"administration(?!\s+fiscale)|Verwaltung(?!s?gericht)|amministrazione", re.I)
_TARGET_NAMES = {"insurer": "remanded_to_insurer", "ai_office": "remanded_to_ai_office", "ausgleichskasse": "remanded_to_ausgleichskasse",
                 "bsv": "remanded_to_bsv", "insured": "remanded_to_insured", "company": "remanded_to_company"}
_LATER_T = re.compile(r"ce dernier|celui-ci|celle-ci|ceux-ci|\blui\b|\bleur\b|\bcet (?:office|assureur)\b|\bcette (?:caisse|assurance)\b|\bladite caisse\b|an letztere[nr]?|an diese[nr]?|a quest", re.I)
_DEMONSTRATIVE_COURT = re.compile(r"ladite (?:juridiction|autorité|instance)|cette (?:juridiction|autorité|instance)|juridiction cantonale|die genannte Vorinstanz|diese Instanz|detta autorità", re.I)
_NAMED_DE = re.compile(r"an\s+(?:die|den|das)\s+([^,.;]{3,80})\s*$", re.I)
_NAMED_FR = re.compile(r"\bà\s+(?:la\s+|l.|le\s+|au\s+)?([^,.;]{3,70}?)(?:\s+pour\b|\s+afin\b|,|\.|$)", re.I)


def _targets(window: str):
    """Matches of every kind of remand target in `window` as (position, kind, party-class-or-None)."""
    out = []
    for m in _LOWER_T.finditer(window):
        out.append((m.start(), "lower", None))
    for m in _ROLE_APP_T.finditer(window):
        out.append((m.start(), "appellant", None))
    for m in _ROLE_RES_T.finditer(window):
        out.append((m.start(), "respondent", None))
    named = [(m.span(), cls) for pat, cls in _NAMED_T for m in pat.finditer(window)]
    for (a, b), cls in named:  # "Ausgleichskasse" must not also count as a plain "Kasse" insurer
        if cls == "insurer" and any(c2 != "insurer" and a2 <= a and b <= b2 for (a2, b2), c2 in named):
            continue
        out.append((a, "named", cls))
    for m in _ADMIN_T.finditer(window):
        out.append((m.start(), "named", "admin"))
    for m in _LATER_T.finditer(window):
        out.append((m.start(), "later", None))
    for m in _DEMONSTRATIVE_COURT.finditer(window):
        out.append((m.start(), "demonstrative", None))
    return sorted(out, key=lambda c: (c[0], c[1] != "lower"))


def _named_party(before: str, after: str) -> str | None:
    """Party class of a remand target named in full ("an die CSS Kranken-Versicherung AG", "à l'office AI de X")."""
    m = _NAMED_DE.search(before)
    if m and party_class(m.group(1)) != "other":
        return party_class(m.group(1))
    m = _NAMED_FR.search(after)
    if m and party_class(m.group(1)) not in ("other",):
        return party_class(m.group(1))
    return None


_DATIVE = re.compile(r"(?:^|[\s,(])(?:à|au|aux|all['’]|alla|allo|agli|alle|al|ai)\s*(?:la\s+|l['’]|le\s+|les\s+|lo\s+)?(?P<name>[^,.;]{3,160}?)(?=\s+(?:pour|afin|en vue|per|affinché|e\b)|[,.;]|$)", re.I)


def _dative_after(after: str):
    """The target named right after the verb by a dative preposition ("renvoyée à la CNA", "rinviata all'INSAI (...)"),
    whatever its distance from the verb, as a `_targets`-style tuple, or None."""
    m = _DATIVE.match(after.lstrip()[:200]) or _DATIVE.search(after[:200])
    if not m:
        return None
    name = m.group("name")
    pos = m.start("name")
    if _LATER_T.search(name[:20]):
        return (pos, "later", None)
    for pat, cls in _NAMED_T:
        if pat.search(name):
            ranked = [c for p2, c in _NAMED_T if p2.search(name)]
            best = "ausgleichskasse" if "ausgleichskasse" in ranked else "ai_office" if "ai_office" in ranked else cls
            return (pos, "named", best)
    if _LOWER_T.search(name):
        return (pos, "lower", None)
    if _ROLE_APP_T.search(name):
        return (pos, "appellant", None)
    if _ROLE_RES_T.search(name):
        return (pos, "respondent", None)
    cls = party_class(name)
    return (pos, "named", cls) if cls not in ("other",) else None


def remand_target(before: str, after: str, roles: dict, prior: str = "", verb: str = "") -> str:
    """Remand code for a remand clause: where the case goes, resolved through the header roles.

    FR and IT put the target after the verb ("renvoyée à l'intimée"), DE before it ("an die Beschwerdegegnerin
    zurückgewiesen"). A role word ("recourante", "Beschwerdegegner", "opponente") is resolved to the party that
    holds it in the header. An unresolvable target ("à ce dernier") gives the neutral `remanded`.
    """
    full_before, full_after = before, after
    before, after = before[-110:], after[:90]
    dative = None if verb.lower().startswith("zurück") else _dative_after(full_after)
    cand_after = [c for c in _targets(after) if c[0] <= 45]  # a target far behind the verb belongs to something else
    cand_before = _targets(before)
    german = verb.lower().startswith("zurück") or bool(re.match(r"\s*(?:zur|zurück)", after))  # German: "an die Suva zurückgewiesen"
    pronoun_before = re.search(r"\b(?:lui|leur)\b[^.;,]{0,14}$", before, re.I)
    pick = (cand_before[-1] if cand_before else None) if german else (cand_after[0] if cand_after else None)
    if pronoun_before and not german:
        pick = (pronoun_before.start(), "later", None)
    elif dative is not None:
        pick = dative  # named after the verb by "à ..." / "all'...": it wins whatever its distance
    if pick is None and not german:
        named = _named_party(before, after)  # "à l'office AI de X" and other full names, before any fallback to the front
        if named:
            return _TARGET_NAMES.get(named, "remanded")
    pick = pick or (cand_after[0] if cand_after else None) or (cand_before[-1] if cand_before else None)
    if pick is None or pick[1] in ("later", "demonstrative"):
        named = _named_party(before, after)
        if named:
            return _TARGET_NAMES.get(named, "remanded")
    if pick is None:
        return "remanded"
    _, kind, cls = pick
    if kind == "demonstrative":
        return "remanded_to_lower_court" if re.search(r"arrêt|jugement|Urteil|Entscheid|sentenza", prior + " " + full_before, re.I) else "remanded"
    if kind == "lower":
        return "remanded_to_lower_court"
    if kind == "later":  # "à ce dernier", "à celui-ci": the party named last in front of it
        earlier = [c for c in _targets(prior + " " + full_before) if c[1] in ("lower", "named")]
        if not earlier:
            return "remanded"
        _, k2, c2 = earlier[-1]
        if c2 == "admin":
            return "remanded_to_insurer" if roles.get("social") else "remanded"
        return "remanded_to_lower_court" if k2 == "lower" else _TARGET_NAMES.get(c2, "remanded")
    if kind == "named":
        if cls == "admin":  # "l'administration" is the insurer only in social-insurance cases
            return "remanded_to_insurer" if roles.get("social") else "remanded"
        return _TARGET_NAMES.get(cls, "remanded")
    party = roles.get("appellant" if kind == "appellant" else "respondent")
    return _TARGET_NAMES.get(party or "", "remanded")


_SENT_END = re.compile(r"(?<![\d])" + "".join(rf"(?<!\b{a})" for a in ("St", "Dr", "Prof", "Nr", "Art", "Abs", "lit", "vgl", "ch", "al", "let", "no", "Me", "Mme", "M", "Ste", "Sté", "Cie")) + r"\.\s+(?=[A-ZÀ-ÝÄÖÜ])")


def gold_consequences(text: str, result: str | None, procedure: str | None = None) -> tuple[list[str], list[str]]:
    """(consequence codes, flags) read from the Dispositiv, consistent with `result`.

    Codes: lower_decision_annulled/confirmed/reformed, insurer_decision_annulled/confirmed (the decision of the insurer,
    named by the Dispositiv or, failing that, by the procedure), remanded_to_<target>. Each verb takes the objects
    in front of it, so "L'arrêt ... et la décision sur opposition ... sont annulés" gives both. Sentences are split at
    full stops that do not end a date, an abbreviation or a number. A code that contradicts the result is dropped
    and flagged. Remands for costs only are ignored.
    """
    items = dispositiv_items(text)
    idx, _ = _main_item(items)
    if idx is None:
        return [], []
    roles = header_roles(text)
    chunk = _main_chunk(items, idx)
    codes: list[str] = []

    def add(code: str) -> None:
        if code not in codes:
            codes.append(code)

    for sent in _SENT_END.split(chunk):
        prev = 0
        for v in _VERB.finditer(sent):
            kind = v.lastgroup
            obj = sent[prev:v.start()]
            prev = v.end()
            if kind == "remanded":
                if _COST.search(sent):
                    continue
                add(remand_target(sent[:v.start()], sent[v.end():], roles, chunk[:chunk.find(sent)], v.group(0)))
                continue
            if _LOWER_OBJ.search(obj) and re.search(r"angefochtene[nsr]?\s+Entscheid|décision attaquée|decisione impugnata|Urteil|arrêt|jugement|sentenza|Beschluss|Gericht|Tribunal|Cour\b", obj, re.I):
                add(f"lower_decision_{kind}")
            if _DECISION_OBJ.search(obj) and not _DECISION_OF_COURT.search(obj) or _OPPOSITION.search(obj):
                add(f"insurer_decision_{kind}")
    flags = []
    bad = set()
    if result in {"dismissed", "inadmissible", "moot"}:
        bad = {c for c in codes if "annulled" in c or "reformed" in c or c.startswith("remanded")}
    elif result in {"approved", "partial_approval"}:
        bad = {c for c in codes if c == "lower_decision_confirmed"}
    flags = [f"consequence_contradiction:{result}+{c}" for c in codes if c in bad]
    return [c for c in codes if c not in bad], flags


_CONTINUATION = re.compile(r"^\W*(?:En\s+tant\s+qu|Soweit|Nella\s+misura|Die\s+Sache|Das\s+Urteil|Der\s+Entscheid|Der\s+Einspracheentscheid|La\s+cause|L.arrêt|La\s+décision|La\s+sentenza|La\s+causa|Il\s+dispositivo)", re.I)


def _main_chunk(items: list[str], idx: int) -> str:
    """The main item plus the items that directly continue it (up to two)."""
    parts = [items[idx]]
    for nxt in items[idx + 1:idx + 3]:
        if not _CONTINUATION.match(nxt):
            break
        parts.append(nxt)
    return " ".join(parts)


# ----------------------------------------------------------------------------- outcome sentence

_RESULT_WORD = {
    "de": {"approved": "gutgeheissen", "partial_approval": "teilweise gutgeheissen", "dismissed": "abgewiesen"},
    "fr": {"approved": "admis", "partial_approval": "partiellement admis", "dismissed": "rejeté"},
}
_PARTY = {
    "de": {"insurer_suva": "der Suva", "insurer": "des Versicherers", "insured": "der versicherten Person", "ai_office": "der IV-Stelle",
           "ausgleichskasse": "der Ausgleichskasse", "bsv": "des BSV"},
    "fr": {"insurer_suva": "de la Suva", "insurer": "de l'assureur", "insured": "de la personne assurée", "ai_office": "de l'office AI",
           "ausgleichskasse": "de la caisse de compensation", "bsv": "de l'OFAS"},
}
_TARGET_PHRASE = {
    "de": {"remanded_to_insurer_suva": "an die Suva", "remanded_to_insurer": "an den Versicherer", "remanded_to_ai_office": "an die IV-Stelle",
           "remanded_to_ausgleichskasse": "an die Ausgleichskasse", "remanded_to_bsv": "an das BSV", "remanded_to_insured": "an die versicherte Person",
           "remanded_to_company": "", "remanded": ""},
    "fr": {"remanded_to_insurer_suva": "à la Suva", "remanded_to_insurer": "à l'assureur", "remanded_to_ai_office": "à l'office AI",
           "remanded_to_ausgleichskasse": "à la caisse de compensation", "remanded_to_bsv": "à l'OFAS", "remanded_to_insured": "à la personne assurée",
           "remanded_to_company": "", "remanded": ""},
}
CONSEQUENCE_CODES = {"lower_decision_annulled", "lower_decision_confirmed", "lower_decision_reformed", "insurer_decision_annulled", "insurer_decision_confirmed",
                     "remanded_to_lower_court", "remanded_to_insurer", "remanded_to_ai_office", "remanded_to_ausgleichskasse", "remanded_to_bsv",
                     "remanded_to_insured", "remanded_to_company", "remanded"}
_VERB_PHRASE = {"annulled": ("aufgehoben", "annulé"), "confirmed": ("bestätigt", "confirmé"), "reformed": ("abgeändert", "réformé")}


def consequence_phrase(code: str, lang: str, ctx: dict) -> str:
    """One clause for a consequence code, worded for this judgement (procedure, kind of lower court, remand target)."""
    de = lang == "de"
    federal = ctx.get("lower") == "federal"
    if code.startswith("lower_decision_"):
        kind = code.rsplit("_", 1)[1]
        v = _VERB_PHRASE[kind][0 if de else 1]
        if de:
            return f"das Urteil des Bundesverwaltungsgerichts wird {v}" if federal else f"das kantonale Urteil wird {v}"
        return f"l'arrêt du Tribunal administratif fédéral est {v}" if federal else f"l'arrêt cantonal est {v}"
    if code.startswith("insurer_decision_"):
        kind = code.rsplit("_", 1)[1]
        v = _VERB_PHRASE[kind][0 if de else 1]
        ruling = ctx.get("procedure") == "ruling"
        if de:
            return f"die Verfügung wird {v}" if ruling else f"der Einspracheentscheid wird {v}"
        return f"la décision est {v}e" if ruling else f"la décision sur opposition est {v}e"
    if code == "remanded_to_lower_court":
        if de:
            return "die Sache wird zu neuem Entscheid an das Bundesverwaltungsgericht zurückgewiesen" if federal else "die Sache wird zu neuem Entscheid an das kantonale Gericht zurückgewiesen"
        return ("la cause est renvoyée au Tribunal administratif fédéral pour nouvelle décision" if federal
                else "la cause est renvoyée au tribunal cantonal pour nouvelle décision")
    key = code + "_suva" if code == "remanded_to_insurer" and ctx.get("suva") else code
    target = _TARGET_PHRASE[lang].get(key, "")
    if de:
        return f"die Sache wird zu neuem Entscheid {target + ' ' if target else ''}zurückgewiesen"
    return f"la cause est renvoyée {target + ' ' if target else ''}pour nouvelle décision"


def outcome_sentence(lang: str, result: str, consequences: list[str], ctx: dict | str, suva: bool | None = None) -> str:
    """The single closing sentence of a summary, built from the gold result, consequences and context.

    `ctx` is `outcome_context(...)`. (A bare appellant code plus `suva` is still accepted.) A party that is not
    clearly identified, or a company, is left out: "Die Beschwerde wird abgewiesen".
    """
    if isinstance(ctx, str):
        ctx = {"appellant": ctx, "suva": bool(suva), "procedure": "opposition", "lower": "cantonal", "withdrawn": False}
    cons = ("; " if lang == "de" else " ; ").join(consequence_phrase(c, lang, ctx) for c in consequences)
    if result == "inadmissible":
        s = "Auf die Beschwerde wird nicht eingetreten" if lang == "de" else "Le recours est irrecevable"
    elif result == "moot":
        if ctx.get("withdrawn"):
            s = "Die Beschwerde wird infolge Rückzugs abgeschrieben" if lang == "de" else "La cause est rayée du rôle à la suite du retrait du recours"
        else:
            s = "Das Verfahren wird als gegenstandslos abgeschrieben" if lang == "de" else "La cause est rayée du rôle, le recours étant devenu sans objet"
    else:
        app = ctx.get("appellant", "other")
        key = "insurer_suva" if app == "insurer" and ctx.get("suva") else app
        party = _PARTY[lang].get(key, "")
        word = _RESULT_WORD[lang][result]
        s = (f"Die Beschwerde{' ' + party if party else ''} wird {word}" if lang == "de" else f"Le recours{' ' + party if party else ''} est {word}")
    if cons:
        s += (";" if lang == "de" else " ;") + " " + cons
    return s + "."


# ----------------------------------------------------------------------------- body versus closing sentence

_FEDERAL_SUBJ = re.compile(r"Bundesgericht|BGer|Tribunal fédéral|\bTF\b|Tribunale federale", re.I)
_LOWER_SUBJ = re.compile(r"kantonal|Vorinstanz|cantonal|précédente|Versicherer|assureur|Verwaltung|office AI|IV-Stelle|\bCNA\b|Suva", re.I)
_OPPOSITE = {"annulled": "confirmed", "confirmed": "annulled"}


def body_conflicts(body: str, codes: list[str], roles: dict) -> list[str]:
    """Body sentences in which the Federal Supreme Court remands, annuls or confirms differently from the closing sentence.

    Only sentences whose subject is the Federal Supreme Court count. A remand to another party than the closing
    sentence names, a remand where the closing names none, and an annulment against a confirmation of the same
    object (or the reverse) are conflicts.
    """
    out = []
    closing_remand = next((c for c in codes if c.startswith("remanded")), None)
    for sent in re.split(r"(?<!\d)(?<=[.;!?])\s+", body):
        first = _VERB.search(sent)
        if not _FEDERAL_SUBJ.search(sent) or _LOWER_SUBJ.search(sent[: first.start()] if first else sent):
            continue
        prev = 0
        for v in _VERB.finditer(sent):
            kind, obj = v.lastgroup, sent[prev:v.start()] + " " + sent[v.end():v.end() + 60]  # passive: object in front, active: behind
            prev = v.end()
            if kind == "remanded":
                if _COST.search(sent):
                    continue
                target = remand_target(sent[:v.start()], sent[v.end():], roles, "", v.group(0))
                if closing_remand is None or (target != "remanded" and closing_remand != "remanded" and target != closing_remand):
                    out.append(sent[:90])
            elif kind in _OPPOSITE:
                code = ("lower_decision_" if re.search(r"Urteil|arrêt|jugement|sentenza", obj, re.I) else "insurer_decision_" if _DECISION_OBJ.search(obj) else None)
                if code and f"{code}{_OPPOSITE[kind]}" in codes:
                    out.append(sent[:90])
    return out


# ----------------------------------------------------------------------------- independent check of a closing sentence

_KIND_WORDS = {"annulled": r"aufgehoben|annulé|annulée|annullat", "confirmed": r"bestätigt|confirmé|confirmée|confermat",
               "reformed": r"abgeändert|réformé|modifié|riformat", "remanded": r"zurückgewiesen|renvoyé|renvoyée|rinviat"}
_ROLE_WORDS = re.compile(r"recourant|intimé|Beschwerdeführer|Beschwerdegegner|opposant|ricorrente|opponente", re.I)
_LOWER_WORDS = re.compile(r"autorità inferiore|istanza precedente|Corte\b|Tribunal|Cour\b|Gericht|juridiction|autorité précédente|instance précédente|Vorinstanz|Tribunale|Cantone|canton", re.I)
_INSURER_WORDS = re.compile(r"Suva|CNA|INSAI|assureur|Versicherer|Versicherung|assurance|office AI|IV-Stelle|caisse|Kasse|assicura|Ufficio", re.I)
_CLOSING_TARGET = [("lower", r"tribunal cantonal|kantonale Gericht|Bundesverwaltungsgericht|Tribunal administratif fédéral"),
                   ("insurer", r"à la Suva|à l'assureur|an die Suva|an den Versicherer"), ("ai_office", r"office AI|IV-Stelle"),
                   ("ausgleichskasse", r"caisse de compensation|Ausgleichskasse"), ("insured", r"personne assurée|versicherte Person"), ("bsv", r"OFAS|BSV")]


def verify_closing(text: str, closing: str) -> dict:
    """Independent keyword check of a closing sentence against the judgement's Dispositiv.

    Returns `outcome` (the stated result is the gold result), `consequences` (the kinds of decision the closing names,
    annulled/confirmed/reformed/remanded, are exactly the kinds the deciding Dispositiv item names) and `remand` (the
    remand body in the closing fits the words of the Dispositiv's remand clause: a court target needs court words and
    no party-role words, an insurer or office target needs insurer or role words and no court words in the clause after
    the verb). The last two are None when there is nothing to check.
    """
    items = dispositiv_items(text)
    idx, gold = _main_item(items)
    out = {"outcome": classify_sentence(closing) == gold if gold else None, "consequences": None, "remand": None}
    if idx is None:
        return out
    chunk = _main_chunk(items, idx)
    chunk = " ".join(s for s in _SENT_END.split(chunk) if not (_COST.search(s) and re.search(_KIND_WORDS["remanded"], s, re.I)))
    in_dispo = {k for k, pat in _KIND_WORDS.items() if re.search(pat, chunk, re.I)}
    in_closing = {k for k, pat in _KIND_WORDS.items() if re.search(pat, closing, re.I)}
    out["consequences"] = in_dispo == in_closing
    if "remanded" in in_dispo:
        clause = next((s for s in _SENT_END.split(chunk) if re.search(_KIND_WORDS["remanded"], s, re.I)), chunk)
        target = next((k for k, pat in _CLOSING_TARGET if re.search(pat, closing, re.I)), None)
        has_court, has_role, has_ins = bool(_LOWER_WORDS.search(clause)), bool(_ROLE_WORDS.search(clause)), bool(_INSURER_WORDS.search(clause))
        if target == "lower":
            out["remand"] = has_court and not has_role
        elif target in ("insurer", "ai_office", "ausgleichskasse", "bsv"):
            out["remand"] = (has_ins or has_role) and not re.search(r"(?:renvoy|zurückgewiesen)[^.]{0,40}\b(?:Tribunal|Cour|juridiction|Vorinstanz|kantonale)\b", clause, re.I)
        elif target == "insured":
            out["remand"] = has_role or bool(re.search(r"assuré|Versicherte", clause, re.I))
        else:
            out["remand"] = True  # neutral wording makes no claim
    return out
