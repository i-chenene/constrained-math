"""Stage 4: high-recall search for word problems that need an equation.

The rules only discard exercises that clearly cannot qualify, and give a reason
for each. What remains is read one by one (see selection.py).
"""
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from .common import PROCESSED, read_jsonl, write_jsonl
from .crawl import ascii_fold
from .exercises import EXERCISES

CANDIDATES = PROCESSED / "candidates.jsonl"
FILTER_LOG = PROCESSED / "filter_log.jsonl"

ASK = re.compile(
    r"\bcombien\b|\bquel(?:le)?s? (?:est|sont|etai(?:t|ent)|sera|seront|serai(?:t|ent)|a ete|ont ete|doit"
    r"|doivent|peut|peuvent|devrait|nombre|somme|age|prix|distance|longueur|duree|quantite|vitesse|valeur)"
    r"|\b(?:trouver|trouve[rz]|calcule[rz]?|determine[rz]?|retrouve[rz]?|cherche[rz]?|partage[rz]?|reparti[rt]\w*"
    r"|decompose[rz]|quel(?:le)?s?)\b|\bpeut-(?:il|elle|on)\b|\ba partir de\b|\bpour (?:quel|combien)")
DOMAIN = re.compile(
    r"\b(?:ages?|ans|annees|prix|cout\w*|coute\w*|tarifs?|francs?|f|euros?|centimes?|sommes?|capita(?:l|ux)"
    r"|interets?|economies|salaires?|paye\w*|achete\w*|achat|vend\w*|vente|depens\w*|benefices?|remise|reduction"
    r"|nombres?|entiers?|chiffres?|vitesses?|km|kilometres?|heures?|minutes?|trajet|distance|parcour\w*|train"
    r"|voitures?|cyclistes?|automobilistes?|pietons?|perimetre|aire|superficie|dimensions?|largeur|longueur"
    r"|hauteur|rectangle|rectangulaire|carre|champ|terrain|jardin|litres?|kg|grammes?|tonnes?|melange|alliage"
    r"|eleves?|personnes?|enfants?|adultes?|places?|billets?|pieces?|livres?|timbres?|fleurs?|points?|billes?"
    r"|bouteilles?|parts?|heritage|partage\w*|classe|spectateurs?|jetons?|animaux|poules?|lapins?|roues?"
    r"|disques?|cd|dvd|abonne\w*|abonnement|location|visiteurs?|menage|paquets?|boites?|caisses?|ouvriers?|€)\b|€")
RELATION = re.compile(
    r"\bde (?:plus|moins)\b|\bfois (?:plus|moins|l|le|la|celui|celle|son|sa)\b|\bdoubles?\b|\btriples?\b|\bquadruple\b"
    r"|\bmoitie\b|\btiers\b|\bquarts?\b|\bcinquiemes?\b|\\frac|\bdepass\w*|\bexced\w*|\baugment\w*|\bdiminu\w*"
    r"|\bajout\w*|\bretranch\w*|\bsurpass\w*|\btotal\w*|\ben tout\b|\bsommes?\b|\bdifference\b|\bproduit\b"
    r"|\bconsecutifs?\b|\bproportionnel\w*|\bavantageu\w*|\bau (?:plus|moins|minimum|maximum)\b|\breste\w*"
    r"|\bsachant\b|\binitial\w*|\bavant\b|\bapres\b|\bdepart\b|\begal\w*|\bmeme\b|\brespectivement\b|\bchacun\w*"
    r"|\bpour cent\b|%|\brencontr\w*|\brattrap\w*|\bcroise\w*|\ben moyenne\b|\bmoyenne\b|\bidentiques?\b|\bdont\b")
UNKNOWN = r"\$?\\?(?:[xyzntpabm]|alpha|lambda)(?:_\w)?\$?"
# The statement asks for a model: an equation to write, or an unknown to name.
MODEL = re.compile(
    r"\bmett(?:re|ez|ant) .{0,40}\b(?:equation|inequation|systeme)|\bmise en equation"
    r"|\btradui\w+ .{0,90}\b(?:equations?|inequations?|systemes?|egalites?)"
    r"|\b(?:equations?|inequations?|systemes?)\b.{0,60}\b(?:tradui\w+|probleme|situation|enonce|repondre)"
    r"|\b(?:a l'aide|au moyen|en resolvant|par|grace a|poser|etablir) d?'?une? (?:equation|inequation|systeme)"
    r"|\b(?:ecri\w+|form\w+|etabli\w+|pos\w+|trouve\w*|donne\w*) (?:une|un|l'|le) ?(?:equation|inequation|systeme)"
    r"(?! (?:reduite |cartesienne )?(?:de la|de|des|du|d'une) (?:droite|cercle|mediatrice|hauteur|\(|\$))"
    r"|\binconnues?\b"
    r"|\b(?:appel\w+|design\w+|not\w+|soi(?:t|ent)|pos\w+)(?: respectivement)?(?: par)? " + UNKNOWN +
    r"(?: et " + UNKNOWN + r"|, " + UNKNOWN + r")* (?:le|la|les|l'|ce|cette|son|sa|respectivement|un|une)\b"
    r"|" + UNKNOWN + r" (?:designe|represente|etant|est) (?:le |la |l'|les )?(?:nombre|prix|age|longueur|largeur|distance|duree"
    r"|masse|montant|somme|cote|mesure|quantite|temps|vitesse|part|depense)"
    r"|\ben fonction d(?:e|u nombre) ?\$?[xyznt]\$?(?!\w)")
# The unknown is described through its relations with the data.
INVERSE = re.compile(
    r"\b(?:trouve[rz]?|determine[rz]?|calcule[rz]?|quels? (?:est|sont)|cherche[rz]?|existe\W+t\W+il) "
    r"(?:un|deux|trois|quatre|ces|ce|les|des|le|tous les) (?:\w+ )?(?:nombres?|entiers?|ages?|chiffres?)"
    r"|\b(?:quels?|combien de) nombres? .{0,60}(?:choisi\w*|pens\w*|depart|obten\w*|obtien\w*)"
    r"|\bpartage\w*|\brepart\w+ .{0,80}\bproportionnel|\bheriti\w+"
    r"|\ba partir de (?:quel|combien)|\bpour (?:quel|combien)\w* .{0,25}(?:valeur|nombre|distance|prix|duree|entree|seance"
    r"|kilometre|somme|achat|quantite|d')"
    r"|\bavantageu\w+|\binteressant\w*|\beconomique|\brentable|\bjusqu'a combien"
    r"|\bde (?:plus|moins) que\b|\b(?:fois|\d|un|deux|trois|quatre|cinq|dix) .{0,20}de (?:plus|moins)\b"
    r"|\bfois (?:plus|moins|l'|le |la |celui|celle|son |sa |autant)|\b(?:double|triple|quadruple|moitie|tiers|quarts?"
    r"|cinquiemes?|sixiemes?|dixiemes?) (?:de|du|d'|des)\b|\\frac.{0,20} (?:de|du|des) "
    r"|\bsurpass\w*|\bdepass\w*|\bexced\w*|\bconsecutifs?\b|\baugment\w+|\bdiminu\w+|\bajout\w+|\bretranch\w+"
    r"|\bsomme (?:de|des|est|vaut|egale)|\bdifference (?:de|des|est|entre)|\brencontr\w+|\brattrap\w+|\brejoin\w+"
    r"|\bcroise\w*|\ben tout\b|\bau total\b|\ble reste\b|\bil (?:me |lui |leur )?(?:manqu\w+|rest\w+)"
    r"|\bproportionnel\w*|\bchacun\w*|\bd'abord\b.*\bpuis\b|\bavant (?:la|l'|cette) (?:remise|reduction|augmentation|hausse)"
    r"|\bcapital|\bmelange\w*|\balliage")
# Topics solved by a direct computation, kept only when a model is requested.
OTHER = re.compile(r"\bprobabilites?\b|\bpgcd\b|\bmediane\b|\betendue\b|\bhistogramme|\btableur\b|\bscratch\b"
                   r"|\bscript\b|\bcaracteristiques? de|\bau hasard\b|\bdiviseurs? communs?|\becriture scientifique"
                   r"|\bfraction irreductible|\bagrandissement|\breduction de rapport|\bchoix multiples?|\bqcm\b"
                   r"|\baffirmation|\bvrai ou faux|\bprogrammes? de calcul|\bnombres? premiers?\b|\bdiviseurs?\b")
GEOMETRY = re.compile(r"\bcercles?\b|\btriangles?\b|\bdroites?\b|\bvecteurs?\b|\\overrightarrow|\bangles?\b"
                      r"|\\widehat|\brepere\b|\bmediatrice|\bbissectrice|\bparallelogramme|\borthogonal"
                      r"|\bcoordonnees\b|\btangente|\bcosinus\b|\bsymetrique|\bhomothetie|\btranslation")
# The text sends the reader to something that is not text.
VISUAL = re.compile(r"\bfigures?\b|\bci-(?:contre|dessous|apres|joint\w*)|\bschemas?\b|\bdessins?\b"
                    r"|\btableaux?\b|\bannexes?\b|\bdiagrammes?\b|\bcroquis\b|\bdocuments?\b|\bpatron\b"
                    r"|\bphoto\w*|\b(?:le|un|ce) graphique (?:donne|suivant|represente)|\baffiche\w*|\bemploi du temps|\bfeuille (?:de calcul|annexe)|\bvoir page")
GRAPH_READING = re.compile(r"\bgraphi\w+")
BY_CALCULATION = re.compile(r"\bcalcul\w*|\balgebri\w+|\bequation|\binequation|\bresou\w+|\bsysteme")
# Formal algebra and coordinate geometry. Kept only with a concrete quantity in the text.
FORMAL = re.compile(r"\bpolynomes?\b|\bfactoris\w*|\bdevelopp\w*|\bexpressions?\b|\bfractions? rationnelle"
                    r"|\bapplications?\b|\babscisses?\b|\bordonnees?\b|\bfonctions? (?:affine|lineaire|numerique|f\b|\$)"
                    r"|\\longmapsto|\bbinome\b|\bencadrement|\bvaleurs? (?:numeriques?|approchees?)|\bensemble de definition")
CONCRETE = re.compile(
    r"\bages?\b|\bans\b|\bprix\b|\bcout\w*|\btarifs?\b|\bfrancs?\b|\beuros?\b|€|\bcentimes?\b|\bcapita(?:l|ux)\b"
    r"|\binterets?\b|\beconomies\b|\bsalaires?\b|\bpay\w+|\bachet\w+|\bachat|\bvend\w*|\bvente|\bdepens\w*"
    r"|\bbenefice|\bremise\b|\bvitesses?\b|\bkm\b|\bkilometre|\bheures?\b|\btrajet|\btrain|\bvoiture|\bcycliste"
    r"|\bautomobil|\bpieton|\bperimetre|\baire\b|\bsuperficie|\bdimensions\b|\brectang\w+|\bcarre\b|\bchamp\b"
    r"|\bterrain|\bjardin|\blitres?\b|\bkg\b|\bgrammes?\b|\btonnes?\b|\bmelange|\balliage|\beleves?\b|\bpersonnes?\b"
    r"|\benfants?\b|\badultes?\b|\bbillets?\b|\blivres?\b|\btimbres?\b|\bfleurs?\b|\bbilles?\b|\bbouteille"
    r"|\bheriti|\bpartage|\bclasse|\bspectateur|\banimaux|\bouvrier|\babonn|\blocation|\bvisiteur|\bpaquet|\bcaisse"
    r"|\bnombres? entiers?\b|\bconsecutifs?\b|\bchiffres?\b|\b(?:trouver|determiner|calculer|quels? (?:est|sont)|existe-t-il)"
    r" (?:un|deux|trois|quatre|ces|ce|les|des|le) (?:\w+ )?nombres?\b|\bje pense\b|\bnombre (?:pense|choisi|de depart)"
    r"|\bproportionnel(?:s|les)\b")
# "Choose a number, add 3, ...": which number gives this result?
PROGRAM = re.compile(r"\bprogrammes? de calcul|\b(?:choisi\w*|pense\w*|pren\w+|saisi\w*) (?:a )?un (?:meme )?nombre"
                     r"|\bnombres? (?:de depart|choisi|pense)")
STEPS = re.compile(r"\b(?:ajout|multipli|soustrai|retranch|enlev|retir|divis|elev|doubl|tripl)\w*"
                   r"|\b(?:carre|double|triple) d")
REVERSE = re.compile(
    r"\bquels? (?:est |sont |etait |etaient )?(?:le |les |son |leur |ce )?(?:deux |autres? )?nombres?\b"
    r"(?! (?:obtien|obten|trouv|affich)).{0,90}\b(?:choisi|depart|pens|pris|prendre|saisi|donn|entr|cherch|appliqu)"
    r"|\b(?:trouver|retrouver|determiner|calculer|donner) .{0,40}\bnombres?\b.{0,60}\b(?:choisi|depart|pens|obten|permet)"
    r"|\bnombres? (?:de depart )?(?:qu'il faut|que l'on (?:doit|peut)|qu'on (?:doit|peut)|a) (?:choisir|saisir|prendre)"
    r"|\bdeterminer (?:ce|ces|les) (?:deux )?nombres?|\bmemes? resultats?\b|\bresultats? (?:egaux|identiques?)"
    r"|\bpour (?:quel|quelle)s? (?:nombre|valeur)s?\b.{0,90}\b(?:programme|resultat|depart)"
    r"|\bpeut-on (?:trouver|choisir) un nombre")
# Unit prices to find from several purchases, often told one sentence per piece.
AMOUNT = re.compile(r"\d ?(?:f|frs?|francs?|euros?)\b|\d ?€"
                    r"|\b(?:vingt|trente|quarante|cinquante|soixante|cent)\w*(?:-\w+)* (?:francs|euros)\b")
PURCHASE = re.compile(r"\b(?:achet|achat|pay|paie|cout|valent|vaut|depens|recette|commande|factur|montant|vendu|somme)\w*")
UNIT_PRICE = re.compile(r"\bprix (?:d'un|de chaque|du |de l|en |exprime|unitaire|de \$?1|respectif)|\bces prix"
                        r"|\bcombien (?:coute|vaut|y a|a-t|va-t|d'entre|de|avait|paie)|\bchaque (?:sorte|categorie|espece|type)")
# A length named x to find from a condition on the figure ("for which x are both perimeters equal?").
NAMED = re.compile(r"\$ ?= ?x|= ?\$ ?x|\b(?:appelle|designe par|nomme|note) \$?x")
CONDITION = re.compile(r"\b(?:valeurs? (?:exacte )?(?:de|du (?:reel|nombre)) \$?[xatm]\b|(?:determine|calcule|trouve|cherche)[rz]? \$?x\b)"
                       r".*(?:\begale?s?\b|\bsoit\b|\bpour (?:que|laquelle)|\bmeme\b)"
                       r"|\bpour quelles? valeurs? (?:exacte )?de \$?x\b")
SIZE = re.compile(r"\bperimetres?\b|\baires?\b|\bvolumes?\b|\blosange|\bisocele|\bequilateral|\bcarre\b")
MATH = re.compile(r"\$([^$]*)\$")
VARIABLE = r"(?<![a-zA-Z\\])[a-zA-Z](?![a-zA-Z])"


def explicit_equation(text):
    """True when a formula of the statement is already an equation or inequality in an unknown."""
    for formula in MATH.findall(text):
        formula = re.sub(r"\\(?:text|mathrm|mathbb|mathcal)\{[^}]*\}", " ", formula)
        if re.search(r"\\begin\{(?:array|cases|aligned)", formula) and re.search(VARIABLE, formula):
            return True
        sides = re.split(r"\\(?:leqslant|geqslant|leq|geq|le|ge|lt|gt)(?![a-zA-Z])|[=<>]", formula)
        if len(sides) < 2:
            continue
        for side in sides:
            if re.search(r"(?<![a-zA-Z\\])[xyzt](?![a-zA-Z(])", side) \
                    and re.search(r"[-+]|\d\s*[a-z(]|\\frac|\^|[a-z)]\s*[a-z(]|\\times", side.strip()):
                return True
    return False


def plain(text):
    folded = re.sub(r"\s+", " ", ascii_fold(text).replace("’", "'"))
    return re.sub(r"(?<=\w)\(s\)", "s", folded)


def features(text):
    """Cues found in one piece. They are combined with those of the introduction."""
    folded = plain(text)
    prose = MATH.sub(" ", folded)
    return {"ask": bool(ASK.search(folded)), "domain": bool(DOMAIN.search(prose)),
            "words": len(re.findall(r"[a-z]{2,}", prose)), "model": bool(MODEL.search(folded)),
            "inverse": {m.group() for m in INVERSE.finditer(folded)},
            "geometry": set(GEOMETRY.findall(folded)), "formal": set(FORMAL.findall(folded)),
            "concrete": {m.group() for m in CONCRETE.finditer(folded)}, "other": bool(OTHER.search(folded)),
            "texts": (folded,)}


def has_support(piece):
    """A figure, a table, or a reference to one."""
    return bool(piece["figure"] or piece["table"] or VISUAL.search(plain(piece["text"])))


def is_visual(piece):
    """The question cannot be answered from its text alone."""
    text = plain(piece["text"])
    return has_support(piece) or bool(GRAPH_READING.search(text) and not BY_CALCULATION.search(text))


def merge(a, b):
    return {k: a[k] + b[k] if k in ("words", "texts") else a[k] | b[k] for k in a}


def tier(f):
    """A: a model is requested or the unknown is given by relations. B: weaker evidence. None: no evidence."""
    if not f["ask"] or not f["domain"] or f["words"] < 9:
        return None
    geometry, inverse = len(f["geometry"]), len(f["inverse"])
    if not f["concrete"] or len(f["formal"]) > len(f["concrete"]):
        return "B" if f["model"] and geometry < 2 else None
    if geometry >= 2 or (geometry and not (f["model"] or inverse > 1)):
        return "B" if f["model"] and geometry < 4 else None
    if f["model"]:
        return "A"
    if f["other"]:
        return "B" if inverse else None
    if inverse:
        return "A"
    return "B" if any(RELATION.search(t) for t in f["texts"]) else None


def overall(parts):
    """Problems recognised on the whole exercise: index of the piece that asks, or None."""
    texts = [plain(p["text"]) for p in parts]
    whole = " ".join(texts)
    if len(AMOUNT.findall(whole)) > 1 and PURCHASE.search(whole):
        asked = [i for i, t in enumerate(texts) if UNIT_PRICE.search(t)]
        if asked:
            return asked[-1]
    if SIZE.search(whole) and NAMED.search(whole):
        asked = [i for i, t in enumerate(texts) if CONDITION.search(t)]
        if asked:
            return asked[-1]
    return None


def assess(exercise):
    """Candidate pieces with their tier, or the reason why there are none."""
    parts = exercise["pieces"]
    if exercise["kind"] != "sujet":
        return [], "correction"
    if exercise["annex"]:
        return [], "annex"
    if not any(len(p["text"]) > 40 for p in parts):
        return [], "empty"
    whole = plain("\n".join(p["text"] for p in parts))
    if not ASK.search(whole) or not DOMAIN.search(whole):
        return [], "no question about a quantity"
    section = plain(exercise["section"] + " " + exercise["title"])
    intro, found = features(""), []
    if re.search(r"geometri", section):  # a figure to study, unless a length is the unknown
        intro["geometry"] = {"section"}
    readable = intro  # the introduction without its figures and tables
    read = ""  # everything so far: the steps of a program are often framed in a table or in question 1
    for i, p in enumerate(parts):
        own = features(p["text"])
        visual = is_visual(p)
        # A question is read alone and after the text that precedes it.
        with_text = [tier(own), tier(merge(readable, own))]
        read += " " + own["texts"][0]
        if PROGRAM.search(read) and STEPS.search(read) and REVERSE.search(own["texts"][0]):
            with_text.append("A")
        level = min((t for t in (*with_text, tier(merge(intro, own))) if t), default=None)
        if level:
            found.append({"piece": i, "tier": level, "visual": visual or level not in with_text,
                          "equation": explicit_equation(p["text"])})
        if p["role"] != "question":
            intro = merge(intro, own)
            if not visual:
                readable = merge(readable, own)
    if not any(f["tier"] == "A" for f in found):
        i = overall(parts)
        if i is not None:
            found = [f for f in found if f["piece"] != i]
            found.append({"piece": i, "tier": "A", "visual": is_visual(parts[i]),
                          "equation": explicit_equation(parts[i]["text"])})
            found.sort(key=lambda f: f["piece"])
    if not found:
        return [], "no word problem"
    strong = [f for f in found if f["tier"] == "A"]
    # Without any support in the paper, the reader draws the graph: the data are all in the text.
    if strong and all(f["visual"] for f in strong) and any(map(has_support, parts)):
        return [], "needs a figure or a table"
    return found, ""


def main():
    kept, log = [], []
    exercises = read_jsonl(EXERCISES)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        results = list(pool.map(assess, exercises, chunksize=200))
    for e, (found, reason) in zip(exercises, results):
        level = min((f["tier"] for f in found), default="")
        log.append({"exercise_id": e["exercise_id"], "reason": reason or f"candidate {level}"})
        if found:
            kept.append({**e, "tier": level, "evidence": found})
    write_jsonl(CANDIDATES, kept)
    write_jsonl(FILTER_LOG, log)
    print(dict(Counter(row["reason"] for row in log)))


if __name__ == "__main__":
    main()
