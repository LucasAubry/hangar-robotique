"""Resolve a French request to an existing simulator action."""
import re
import unicodedata


def normalize(text):
    letters = unicodedata.normalize('NFKD', text.casefold())
    letters = ''.join(c for c in letters if not unicodedata.combining(c))
    return ' '.join(re.findall(r'[a-z0-9]+', letters))


# Wrappers can be combined, e.g. « stp, peux-tu essayer de ... maintenant ».
PREFIX = re.compile(
    r'^(?:bonjour|salut(?: robot)?|robot|allez|ok|hey|merci de|stp|svp|s il (?:te|vous) plait|'
    r'(?:est ce que )?(?:tu (?:peux|pourrais|dois)|(?:peux|pourrais) tu|vous pouvez|pouvez vous)|'
    r'(?:je (?:veux|voudrais|souhaite)|j aimerais) (?:que tu |te (?:voir|demande de) )?|'
    r'(?:essaie|essaye|essaies|essayer|tente|tenter) (?:d|de)|'
    r'vas y|maintenant|mtn)\b *')
SUFFIX = re.compile(
    r' (?:stp|svp|please|s il (?:te|vous) plait|sil te plait|s il te plais|merci|maintenant|mtn|'
    r'avec (?:la|ta) pince|dans (?:la|ta) pince|devant toi|sur la table|'
    r'qui (?:est|se trouve) (?:devant toi|sur la table))$')

GRASP_VERBS = {
    'prend','prends','prendre','prenne','prennes','attrape','attrapes','attraper','attrappe',
    'atrape','ramasse','ramasses','ramasser','rammase','saisis','saisir','saisisse','saisisses',
    'souleve','souleves','soulever','leve','lever','recupere','recuperes','recuperer',
    'chope','choper','agrippe','agripper','empoigne','empoigner','choppe',
}
TARGET = (r'(?:(?:l|le|la|un|une|ce|cet|cette|du) )?(?:(?:petit|petite|gros|grand) )?'
          r'(?:cube?|bloc|block|carre|objet)(?: (?:de couleur |qui est )?(?:bleues?|bleus?|bleu clair|bleu fonce))?')
SEARCH = r'(?:cherche|chercher|trouve|trouver|repere|reperer|localise|localiser)'
COLORS = {'rouge','vert','verte','jaune','noir','blanc','rose','violet','orange','gris','brun'}
MOVEMENTS = {
    'up': r'(?:monte|monter|leve|lever|remonte|remonter|hausse)(?: (?:le|la|ton|ta) (?:bras|pince))?',
    'down': r'(?:descend[s]?|descendre|baisse|baisser|abaisse|abaisser)(?: (?:le|la|ton|ta) (?:bras|pince))?',
    'out': r'(?:avance|avancer)(?: (?:le|la|ton|ta) (?:bras|pince))?',
    'back': r'(?:recule|reculer)(?: (?:le|la|ton|ta) (?:bras|pince))?',
    'open': r'(?:ouvre|ouvrir)(?: (?:la|ta|les|tes) (?:pince|pinces|doigts))?',
    'close': r'(?:ferme|fermer|referme|refermer)(?: (?:la|ta|les|tes) (?:pince|pinces|doigts))?',
    'left': r'(?:(?:tourne|tourner|pivote|pivoter)(?: (?:le bras|la base))? |base )?(?:a |vers la )?gauche',
    'right': r'(?:(?:tourne|tourner|pivote|pivoter)(?: (?:le bras|la base))? |base )?(?:a |vers la )?droite',
    'roll+': r'(?:tourne|tourner|pivote|pivoter) (?:le|ton) poignet (?:a |vers la )?droite',
    'roll-': r'(?:tourne|tourner|pivote|pivoter) (?:le|ton) poignet (?:a |vers la )?gauche',
}


def one_typo(word, known):
    """Allow one insertion, deletion, replacement or neighboring transposition."""
    if len(word) > len(known):
        word, known = known, word
    if len(known) - len(word) > 1:
        return False
    if len(known) > len(word):
        return any(known[:i] + known[i+1:] == word for i in range(len(known)))
    differences = [i for i in range(len(word)) if word[i] != known[i]]
    if len(differences) <= 1:
        return True
    if len(differences) == 2:
        i, j = differences
        return j == i+1 and word[i] == known[j] and word[j] == known[i]
    return False


def is_grasp(verb):
    return verb in GRASP_VERBS or (len(verb)>=5 and any(len(v)>=6 and one_typo(verb, v) for v in GRASP_VERBS))


def parse_request(text, saved=()):
    phrase = normalize(text)
    # Strip final politeness before separating the constraint from its action.
    while True:
        trimmed = SUFFIX.sub('', phrase)
        if trimmed == phrase:break
        phrase = trimmed
    action, separator, constraint = phrase.partition(' sans ')
    avoid_red = bool(separator)
    if avoid_red and not re.fullmatch(r'(?:touche|toucher) (?:au |le |un |ce )?cube? rouge', constraint):
        raise ValueError('Contrainte non comprise. Aucun mouvement lancé.')
    kind, value = resolve(action, saved)
    return kind, value, avoid_red


def resolve(text, saved=()):
    phrase = normalize(text)
    if not phrase:
        raise ValueError('Écris une consigne, par exemple « prends le cube ».')
    if set(phrase.split()) & {'ne','n','pas','jamais','sans'}:
        raise ValueError('Consigne négative. Aucun mouvement lancé.')
    while True:
        trimmed = SUFFIX.sub('', PREFIX.sub('', phrase)).strip()
        if trimmed == phrase:
            break
        phrase = trimmed

    names = {normalize(text), phrase}
    request_name = re.sub(r'^(?:fais|faire|execute|executer|lance|lancer) (?:l action |la lecon )?', '', phrase)
    names.add(request_name)
    items = [item for item in saved if normalize(item['name']) in names]
    if len(items) == 1:
        return 'lesson', items[0]['id']
    if items:
        raise ValueError('Plusieurs actions portent ce nom. Choisis-en une dans « Entraînement et machines ».')
    # « Va chercher » asks the robot to fetch the object.
    if phrase.startswith(('va chercher ','aller chercher ')):
        phrase = 'prendre ' + phrase.split('chercher ',1)[1]
    else:
        phrase = phrase.removeprefix('va ')

    for movement, pattern in MOVEMENTS.items():
        if re.fullmatch(pattern, phrase):
            return 'move', movement

    # A full match keeps an unrecognized second command from being discarded.
    search_then_grasp = re.fullmatch(fr'{SEARCH} ({TARGET}) (?:puis|et) (?:tu )?(\w+) (?:le|le cube(?: bleu)?)', phrase)
    if search_then_grasp and is_grasp(search_then_grasp[2]):
        return 'grasp', None
    pronoun = re.fullmatch(r'(?:le (\w+)|(\w+) le)', phrase)
    if pronoun and is_grasp(pronoun[1] or pronoun[2]):
        return 'grasp', None
    displacement = re.fullmatch(fr'(?:deplace|deplaces|deplacer|bouge|bouger) ({TARGET})', phrase)
    if displacement:
        return 'displace', None
    if re.fullmatch(r'(?:deplace|deplacer|bouge|bouger) (?:le |un |ce )?cube? rouge', phrase):
        raise ValueError('Aucun cube rouge à déplacer dans cette scène.')
    # Searching and lifting are already part of a successful simulated grasp.
    coordinated = re.fullmatch(fr'{SEARCH} (?:puis|et) (\w+) ({TARGET})', phrase)
    if coordinated and is_grasp(coordinated[1]):
        return 'grasp', None
    phrase = re.sub(r' (?:et|puis) (?:le (?:soulever|lever)|(?:souleve|leve) le)$', '', phrase)
    phrase_parts = phrase.split(' ', 1)
    if len(phrase_parts) == 2:
        verb, rest = phrase_parts
        rest = re.sub(r'^(?:moi donc |moi |donc )', '', rest)
        if is_grasp(verb):
            if re.fullmatch(TARGET, rest):
                return 'grasp', None
            if set(rest.split()) & COLORS:
                raise ValueError('Le cube de cette scène est bleu. Quelle cible veux-tu prendre ?')

    raise ValueError('Consigne non comprise. Essaie « attrape le cube », « ouvre la pince » ou le nom d’une action enregistrée.')
