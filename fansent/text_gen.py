"""Template-based generator for synthetic supporter posts.

Every post is built from a template chosen by (topic, emotion), so its true
sentiment, emotion and topic are known. That ground truth is what synthetic
data buys us; the price is that the text is less varied than real fan talk.
Real Kaggle tweets are used separately to check the models on real language.

Hard cases that are put in on purpose, at known rates:
  - sarcasm (positive words, negative meaning)
  - negation ("not bad at all")
  - North-East English dialect words ("canny", "gutted", "buzzin")
  - typos, emojis, hashtags
  - personal data that the privacy step must remove (fake @handles, emails on
    example.com, phone numbers from Ofcom's reserved drama range)
"""
import random

# ---------------------------------------------------------------------------
# Templates: TEMPLATES[topic][emotion] -> list of strings.
# "surprise+" / "surprise-" carry positive / negative sentiment.
# ---------------------------------------------------------------------------
T = {
    "match": {
        "joy": [
            "What a win! {player} was unreal today {e_pos}",
            "{score} and fully deserved. Buzzin {e_pos}",
            "Three points!! Get in {e_pos} {tag}",
            "Canny performance that, {player} ran the show",
            "Brilliant from the lads today, {player} different class",
            "Love this team. {score} v {opp}, what a {game}",
            "{player} with the winner, I'm made up {e_pos}",
            "Best we've played all season. Proud of every one of them",
            "Away end bouncing at {opp}. Massive win {e_pos}",
            "Another {clean} and another win, the defence is rock solid",
        ],
        "surprise+": [
            "Did not see that coming, {score} at {opp}?! {e_wow}",
            "Honestly shocked, we actually beat {opp} {e_wow}",
            "Wait, we won? Against {opp}? Wow",
            "Came back from 2 down! Never in doubt... {e_wow}",
        ],
        "surprise-": [
            "How have we lost that?? Unbelievable",
            "{score} to {opp}. I genuinely can't believe what I just watched",
            "Lost to {opp}?! They were bottom. Stunned",
            "Never thought we'd throw that away. Shocked {e_wow}",
        ],
        "anger": [
            "Absolute disgrace. {score} to {opp} and no fight at all {e_ang}",
            "{manager} has to go. Clueless again",
            "Paid {price} to watch that rubbish {e_ang}",
            "Sick of this. Same mistakes every week",
            "No passion, no plan, no points. Embarrassing",
            "Furious. {player} hid for 90 minutes",
            "That's the worst I've seen us play in years. Shambles",
        ],
        "sadness": [
            "Gutted. Thought we had it today {e_sad}",
            "Long drive home after that one {e_sad}",
            "Another defeat. Hard to keep the faith",
            "Can't even be angry anymore, just sad",
            "Heartbreaking to lose it that late {e_sad}",
            "Feels like the season is slipping away",
        ],
        "fear": [
            "Nervous for {opp} on Saturday, can't lose this one",
            "If we lose again we're right in the {table} {e_fear}",
            "Dreading the next few fixtures to be honest",
            "Worried {player} is injured, we've got nobody else",
            "Can't sleep, big {game} tomorrow and we're on a bad run",
        ],
        "disgust": [
            "That ref was embarrassing, how is that a {pen}",
            "{var} has ruined this game, sickening decision",
            "Diving all game from {opp}. Disgusting to watch",
            "Officials were a joke. Makes me sick",
        ],
        "neutral": [
            "{score} full time v {opp}.",
            "Team news: {player} starts, {player2} on the bench",
            "Kick off 3pm at {venue} against {opp}",
            "Anyone know if {player} trained today?",
            "Highlights from {opp} game are up on the club channel",
            "Half time {score}. {player} with the {score_unit}",
            "Who's travelling to {opp} next week?",
            "Starting XI is out for tonight",
        ],
    },
    "pricing": {
        "anger": [
            "{price} for a ticket now?! Pricing loyal fans out {e_ang}",
            "Season ticket up again. The board don't care about us",
            "Pricing out the people who've been here for 40 years. Shameful",
            "How is {price} justified for this level? Joke club",
            "Not renewing at these prices. Done",
            "Another price rise and they wonder why the ground is empty",
        ],
        "sadness": [
            "Can't afford my season ticket this year. First time since I was a kid {e_sad}",
            "Taking my lad to games is getting out of reach, it's sad",
        ],
        "fear": [
            "Worried they'll put prices up again after this season",
            "Scared the family stand will price out the next generation",
        ],
        "joy": [
            "Fair play to the club for freezing kids prices {e_pos}",
            "Price freeze on season tickets! Good move from the board",
            "{price} for an adult season ticket is decent value to be fair",
        ],
        "neutral": [
            "Season ticket prices for next season announced, adult {price}",
            "Renewal deadline is the end of the month apparently",
            "Does anyone know if the early bird price includes cup games?",
            "Match tickets for {opp} on sale Monday, {price} adults",
        ],
    },
    "manager": {
        "joy": [
            "{manager} has got them playing for him, love it",
            "Great appointment. {manager} gets this club",
            "In {manager} we trust {e_pos}",
        ],
        "anger": [
            "{manager} out. Enough is enough",
            "Tactically clueless. {manager} has lost the dressing room",
            "Why does {manager} keep dropping {player}? Ridiculous",
        ],
        "fear": [
            "If {manager} goes who would even come here?",
            "Worried the board will panic and sack {manager} mid-season",
        ],
        "surprise+": ["{manager} sacked?! Didn't expect that today {e_wow}"],
        "neutral": [
            "{manager} press conference at 1pm",
            "{manager} says {player} is a doubt for the weekend",
            "New manager {manager} unveiled this morning",
        ],
    },
    "transfers": {
        "joy": [
            "Get {signing} signed!! {e_pos}",
            "{signing} is a proper player, great business {e_pos}",
            "Finally some ambition in the window. Welcome {signing}",
        ],
        "fear": [
            "If we sell {player} we're done",
            "Two days left in the window and still no {scorer}. Worrying",
        ],
        "anger": [
            "Sold our best player and replaced him with nobody. Typical",
            "Another window with no {scorer}. Unacceptable",
        ],
        "neutral": [
            "Reports linking us with {signing} from {opp}",
            "{signing} spotted at the training ground apparently",
            "Window shuts Thursday at 11pm",
        ],
    },
    "matchday": {
        "anger": [
            "Queued 40 mins for a pie and missed the {score_unit} {e_ang}",
            "Trains home cancelled again. Every single home game",
            "Turnstiles were a mess, half the stand missed kick off",
        ],
        "disgust": [
            "Toilets in the north stand are disgusting, sort it out",
            "Food at {venue} is grim. Cold chips for {price}",
        ],
        "joy": [
            "Atmosphere was class today {e_pos}",
            "Best parmo in the North East outside the ground {e_pos}",
            "Great to see so many kids at {venue} today",
            "Singing section was brilliant, keep it up",
        ],
        "neutral": [
            "Gates open 1.30 for the {opp} game",
            "Is the fan zone on before kick off?",
            "Parking near {venue} is restricted Saturday",
        ],
    },
    "shop": {
        "joy": [
            "New home {shirt} is gorgeous {e_pos}",
            "Got my {shirt} with {player} on the back, buzzin",
            "Retro range in the club shop is mint",
        ],
        "anger": [
            "{price} for a polyester {shirt}? Robbery",
            "Club shop sold out of kids sizes again. Useless",
        ],
        "neutral": [
            "Kit launch Friday 10am",
            "Club shop open till 6 on matchdays",
            "Is the away {shirt} out yet?",
        ],
    },
    "ownership": {
        "anger": [
            "Owner needs to invest or sell. Simple",
            "The board have no plan. Run this club into the ground",
            "Protest before the {opp} game, be there",
        ],
        "fear": [
            "Scared about the finances, are we in trouble?",
            "If the owner walks away what happens to us?",
        ],
        "disgust": ["The way this club treats its fans is shameful. Disgraceful ownership"],
        "joy": ["Credit to the owner, the new training ground looks top class"],
        "neutral": [
            "Club accounts are out today",
            "Fans forum with the board next Thursday",
        ],
    },
    "spam": {
        "neutral": [
            "Tickets for {opp} available, DM me cheap!! {url}",
            "Cheap {club} tickets, best seats, message me {url}",
            "WIN a signed {shirt}!! click {url}",
        ],
    },
}

# Sarcasm: written with positive words, true label negative / anger.
SARCASM = {
    "match": [
        "Brilliant, another {score} defeat. Love it {e_eye}",
        "Oh great, {player} on the bench again. Genius",
        "Wonderful stuff, zero shots on target. Worth every penny",
        "Fantastic, can't wait to watch that again next week {e_eye}",
        "Great to see {manager}'s famous tactics again. Superb",
    ],
    "pricing": [
        "Great value for {price}, watching us not have a shot on target",
        "Love paying {price} for this. Best money I've ever spent {e_eye}",
        "Brilliant, another price rise. Thanks board",
    ],
    "matchday": ["Lovely 50 minute queue for the bar, so glad I came {e_eye}"],
}

# Negation: the true label is the opposite of the surface polarity of the key word
NEGATION = {
    ("match", "joy"): ["Not a bad shift from {player} at all", "Can't complain with that result",
                       "Couldn't have asked for more today"],
    ("match", "sadness"): ["Not good enough. Not even close", "Never looked like scoring, not a happy day"],
    ("pricing", "anger"): ["Not paying {price} for that, no way", "This isn't fair on loyal fans"],
}

DIALECT = ["canny", "like", "man", "proper", "our kid", "mint", "howay", "gutted", "buzzin"]
EMO = {
    "e_pos": ["", "", "🔥", "💪", "😍", "👏", "⚽", "❤️"],
    "e_ang": ["", "", "😡", "🤬", "!!!"],
    "e_sad": ["", "", "😢", "💔", "😞"],
    "e_fear": ["", "", "😬", "😰"],
    "e_wow": ["", "😲", "🤯", "!!"],
    "e_eye": ["🙄", "👏👏", "😂", ""],
}
TEXT_EMO = {"joy": "positive", "surprise+": "positive", "neutral": "neutral"}


def emotion_sentiment(emo_key):
    return TEXT_EMO.get(emo_key, "negative")


def _typo(word, rng):
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


class PostWriter:
    """Writes one post for a given topic, emotion key and context."""

    def __init__(self, dom, seed=0, p_sarcasm=0.12, p_negation=0.10, p_dialect=0.15,
                 p_typo=0.08, p_pii=0.03):
        self.d = dom
        self.rng = random.Random(seed)
        self.p = dict(sarcasm=p_sarcasm, negation=p_negation, dialect=p_dialect, typo=p_typo, pii=p_pii)

    def _slots(self, ctx):
        r, d = self.rng, self.d
        fill = dict(club=d["club"], short=d["short"], nick=d["nick"], tag=d["tag"], venue=d["venue"],
                    opp=ctx.get("opp") or r.choice(d["opponents"]),
                    player=r.choice(d["players"]), player2=r.choice(d["players"]),
                    signing=r.choice(d["signings"]), manager=ctx.get("manager", d["managers"][0]),
                    score=ctx.get("score") or "1-1", price="£{}".format(ctx.get("price", 30)),
                    url="bit.ly/" + "".join(r.choice("abcdefgh23456") for _ in range(6)),
                    **d["w"])
        for k, opts in EMO.items():
            fill[k] = r.choice(opts)
        return fill

    def write(self, topic, emo_key, ctx, long=False):
        """Return (text, flags). emo_key: joy / surprise+ / surprise- / anger / ... / neutral."""
        r = self.rng
        flags = dict(sarcastic=False, negation=False, dialect=False, pii=False)
        pool = T[topic].get(emo_key) or T[topic].get("neutral")
        sent = emotion_sentiment(emo_key)
        if emo_key == "anger" and topic in SARCASM and r.random() < self.p["sarcasm"]:
            pool, flags["sarcastic"] = SARCASM[topic], True
        elif (topic, emo_key) in NEGATION and r.random() < self.p["negation"]:
            pool, flags["negation"] = NEGATION[(topic, emo_key)], True
        n_sent = r.choice([2, 3]) if long else 1
        parts = [t.format(**self._slots(ctx)) for t in r.sample(pool, min(n_sent, len(pool)))]
        text = " ".join(p if p.rstrip()[-1:] in ".!?" else p.rstrip() + "." for p in parts) if len(parts) > 1 else parts[0]
        if long:
            text = r.choice(["", "Thoughts on today? ", "Long post, sorry. ", "Honest opinion: "]) + text
        if topic != "spam" and r.random() < self.p["dialect"]:
            w = r.choice(DIALECT)
            text = (w.capitalize() + ", " + text) if r.random() < 0.5 else (text + " " + w)
            flags["dialect"] = True
        if r.random() < self.p["typo"]:
            ws = text.split(" ")
            j = r.randrange(len(ws))
            ws[j] = _typo(ws[j], r)
            text = " ".join(ws)
        if topic != "spam" and r.random() < self.p["pii"]:
            flags["pii"] = True
            text += r.choice([
                " @{}".format(r.choice(["bridge_lad_", "ironworks_", "nba_fan"]) + str(r.randint(10, 99))),
                " email me {}{}@example.com".format(r.choice(["j.smith", "fanclub", "kev"]), r.randint(1, 99)),
                " ring me 07700 900{:03d}".format(r.randint(0, 999)),
            ])
        return " ".join(text.split()), sent, flags
