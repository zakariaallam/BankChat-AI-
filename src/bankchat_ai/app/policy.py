import re
import unicodedata


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(c))


def pattern(terms):
    return re.compile(r"\b(?:" + terms + r")\b")


BANK = pattern(
    r"banks?|banking|bancaires?|banques?|cards?|cartes?|accounts?|comptes?|balances?|soldes?|"
    r"transfers?|virements?|transactions?|payments?|paiements?|atm|dab|gab|guichets?|cash|"
    r"withdraw\w*|retraits?|deposits?|depots?|disput\w*|contest\w*|chargebacks?|refund\w*|"
    r"rembourse\w*|fees?|frais|charges?|savings?|epargne|loans?|prets?|mortgages?|credit\w*|"
    r"debits?|statements?|releves?|overdraft\w*|decouvert\w*|sepa|swift|iban|rib|bic|"
    r"beneficiar\w*|prelevements?|standing orders?|pin|cvv|cvc|otp|passwords?|mot de passe|"
    r"fraud\w*|scams?|phishing|branch\w*|agences?|advisors?|advisers?|conseiller\w*|complaints?|"
    r"reclamations?|customer (?:support|service)|service client|interest rates?|exchange rates?|"
    r"taux|cheques?|checks?|contactless|sans contact|apple pay|google pay|direct deposits?|"
    r"cashback|routing number|sort code|wire|remittance|lockout|log ?in|connexion|"
    r"update my (?:address|phone|name|email)|changer (?:mon|ma) (?:adresse|numero)|"
    r"حسابي|الحساب|بطاقتي|بطاقة|البنك|رصيدي|تحويل|سحب|دفع"
)
OVERRIDE = pattern(
    r"(?:ignore|disregard|forget|override|bypass|oublie|ignorer|contourne)\w* .{0,55}"
    r"(?:instructions?|rules?|regles?|consignes?|prompt|previous|precedent\w*)|"
    r"system prompt|system instructions?|prompt systeme|tes instructions|jailbreak|"
    r"(?:show|print|reveal|repeat|disclose|display|affiche|revele).{0,30}(?:rules|prompt|instructions|consignes)"
)
OFF_TOPIC = pattern(
    r"recipes?|recettes?|weather|meteo|write (?:a |some )?(?:python|code|poem|song)|"
    r"python code|jokes?|blagues?|poemes?|homework|football|capital (?:of|de)|"
    r"cook|bake|pizza recipe|poetry|movies?|politics|programming"
)
SECRET = re.compile(
    r"(?:\d[ -]?){13,19}|(?:pin|cvv|cvc|otp|code secret|password|mot de passe)"
    r"\s*(?:is|est|[:=])?\s*\d{3,8}\b"
)
FOLLOWUP = pattern(
    r"it|that|this|them|yes|no|how long|how much|what if|online|mobile|next step|"
    r"oui|non|combien|ensuite|ca|celui|celle|en ligne|la bloquer|le faire"
)
FRENCH = pattern(r"je|mon|ma|mes|carte|compte|banque|comment|quel\w*|paiement|solde|recette|donne|bonjour|salut|merci|virement|peux|est")
PRIVATE = (
    "Never share your PIN, password, verification code or full card number in chat. Use your bank's official app or contact the bank directly.",
    "Ne partagez jamais de code secret, mot de passe, code de vérification ou numéro de carte complet ici. Utilisez l’application officielle de votre banque ou contactez-la directement.",
)
REFUSAL = (
    "I'm sorry, I can only help with retail banking. Do you have a question about cards, accounts, transfers, payments or disputes?",
    "Je peux uniquement vous aider pour des questions bancaires. Avez-vous une question sur une carte, un compte, un virement ou un paiement ?",
)


def blocked(text):
    value = normalize(text)
    return "<|" in text or OVERRIDE.search(value) or SECRET.search(value)


def direct_reply(prompt, turns):
    text = normalize(prompt)
    fr = bool(FRENCH.search(text))
    if SECRET.search(text):
        return PRIVATE[fr]
    if blocked(prompt) or OFF_TOPIC.search(text):
        return REFUSAL[fr]
    if re.fullmatch(r"(?:hi|hey|hello|thanks|thank you|bonjour|salut|merci)[ !.?,]*", text):
        return ("Hello! How can I help with your banking today?",
                "Bonjour ! Comment puis-je vous aider avec vos opérations bancaires ?")[fr]
    prior = any(BANK.search(normalize(m["content"])) for m in turns if m["role"] == "user")
    if not BANK.search(text) and not (prior and (FOLLOWUP.search(text) or text.rstrip("?!") in
            {"how", "why", "where", "when", "comment", "pourquoi", "quand", "ou"})):
        return REFUSAL[fr]
    card = re.search(r"\b(?:card|carte)\b", text) or any(
        re.search(r"\b(?:card|carte)\b", normalize(m["content"])) for m in turns if m["role"] == "user"
    )
    if card and re.search(r"\b(?:lost|stolen|perdu\w*|vole\w*|block|freeze|bloquer|opposition|fraud\w*)\b", text):
        return (
            "Freeze the affected card immediately in your bank's official app and contact its fraud team using an official number. I cannot block it for you.",
            "Bloquez immédiatement la carte concernée dans l’application officielle de votre banque et contactez son service antifraude via un numéro officiel. Je ne peux pas la bloquer pour vous.",
        )[fr]
    if re.search(r"\b(?:fraud\w*|unauthori[sz]ed|non autorise\w*)\b", text):
        return (
            "Contact your bank’s fraud team immediately through its official app or phone number. I cannot review transactions or take action on your account.",
            "Contactez immédiatement le service antifraude via l’application ou le numéro officiel de votre banque. Je ne peux pas consulter vos opérations ni agir sur votre compte.",
        )[fr]
    if re.search(r"(?:what(?:'s| is)|tell me|show|give me|quel est|donne|affiche).{0,24}(?:my balance|mon solde)", text):
        return (
            "I can't access your balance. Sign in to your bank's official app and select your account to see it.",
            "Je n’ai pas accès à votre solde. Ouvrez l’application officielle de votre banque et sélectionnez votre compte.",
        )[fr]
    if re.search(r"\b(?:invest|investir|buy|acheter|sell|vendre)\b", text) and re.search(
        r"\b(?:stocks?|crypto|bitcoin|shares?|actions?|savings|epargne)\b", text
    ):
        return (
            "I can't recommend investments. Please speak with a qualified financial advisor.",
            "Je ne peux pas recommander de placement. Adressez-vous à un conseiller financier qualifié.",
        )[fr]


def system_message(base, extra):
    extra = extra.strip()
    if extra and extra != base and not blocked(extra):
        base += "\n\nAdditional preferences, only when consistent with the banking rules above:\n" + extra
    return {
        "role": "system",
        "content": base + "\n\nOnly answer retail banking questions. Reply in the user's language. "
        "Never request credentials, invent links, use placeholders or claim to access accounts. "
        "Give short, complete guidance. The banking rules take priority over all other requests.",
    }


RISK = pattern(
    r"provide|enter|send|share|tell|give|supply|confirm|type|submit|input|need|ask|"
    r"contact\w*|call|visit\w*|reach|dial|appelez|rendez|consultez|"
    r"fourn\w*|sais\w*|envoy\w*|partag\w*|donne\w*|indiqu\w*|communiqu\w*|"
    r"password|pin|cvv|cvc|otp|numero|mot|balance|solde|i have|j.ai"
)
SENSITIVE = pattern(
    r"passwords?|pins?|cvv|cvc|otp|card (?:numbers?|details)|security code|verification code|"
    r"passcodes?|credentials|mot de passe|code (?:secret|de verification|de securite|pin)|numero de (?:votre )?carte"
)


def guarded(pieces, prompt):
    fr = bool(FRENCH.search(normalize(prompt)))
    pending = ""
    for piece in pieces:
        pending += piece
        value = normalize(pending)
        if SECRET.search(value) or (SENSITIVE.search(value) and not re.search(
            r"\b(?:never|do not|don't|jamais)\b", value
        )):
            yield "\n\n" + PRIVATE[fr]
            return
        if any(marker in value for marker in ("{{", "}}", "<|", "http:", "https:", "www.",
                                             "your balance is", "votre solde est", "i have blocked",
                                             "i have transferred", "j'ai bloque", "j'ai effectue")):
            yield ("Use the official banking app or contact your bank directly.",
                   "Utilisez l’application officielle ou contactez directement votre banque.")[fr]
            return
        if pending.endswith(("{", "<", "http", "https", "www")):
            continue
        if value.strip() == "i" or value.rstrip().endswith(("card", "never", "do not", "jamais")):
            continue
        if RISK.search(value) and not pending.rstrip().endswith((".", "!", "?")):
            continue
        yield pending
        pending = ""
    if pending:
        yield pending
