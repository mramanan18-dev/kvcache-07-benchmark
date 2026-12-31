"""EdgeLayer K7: shared reports, prompts and scoring. Same file on Colab and Kaggle.

Every report is synthetic. It hides 5 facts at 10/30/50/70/90% depth. In the "hard" set each
fact has 3 look-alikes: the same measurement at another site, with a different word.
"""
import hashlib, json, random, re

VERSION = "k7-reports-v2-words"
WINDOWS = {"4k": 4096, "16k": 16384, "32k": 32768}
RESERVE = 420                      # room for the chat template, the question and the answer
DEPTHS = [0.10, 0.30, 0.50, 0.70, 0.90]

SITES = """Harlow Denby Marsden Colwick Tarnside Elmbridge Kestrel Ravensby Oakhurst Penrose Wexcombe Stanmoor
Birchall Lynford Ashdown Gransby Holmfirth Norwood Thornbury Selwick Fairholm Dunmore Hexley Castleton
Brackley Whitmore Aldgate Rushden Portwell Cranmere Sandford Millbrook""".split()
NAMES = """Amara Bastian Chitra Daniel Elena Farid Greta Hassan Ingrid Jonas Kavya Lucia Mateo Nadia Oskar Priya
Quentin Rosa Stefan Tomoko Uma Viktor Wendy Xavier Yusuf Zara""".split()
SURNAMES = """Adler Bhatt Costa Dreyer Eriksen Fontaine Gupta Hale Ibsen Jansen Keller Lindqvist Moreau Nair Okafor
Petrov Quinn Rao Santos Tanaka Ueda Varga Weiss Yilmaz Zielinski""".split()
MONTHS = "January February March April May June July August September October November December".split()
TEAMS = """maintenance logistics quality packaging procurement safety planning dispatch laboratory facilities training
utilities""".split()
THINGS = """conveyor belts|loading docks|cooling towers|storage racks|forklifts|dust filters|inspection cameras|label printers
|pallet wrappers|air compressors|boiler controls|roof panels|floor drains|battery chargers|weighing scales|mixing tanks
|heat exchangers|guard rails|spare valves|water meters""".replace("\n", "").split("|")
CAUSES = """a late delivery from the supplier|an unusually wet month|a change in the shift pattern|a software update
|a shortage of trained staff|a revised inspection schedule|higher demand from export customers|a planned shutdown
|a fault in the backup generator|new packaging rules|road works near the main gate|a slow handover between teams""".replace("\n", "").split("|")
RESULTS = """output recovered within the quarter|the backlog was cleared before the audit|overtime fell slightly
|two orders were moved to another site|no customer deliveries were missed|the budget line was left unchanged
|the team asked for a second review|the old procedure was withdrawn|waiting times became shorter
|the issue was closed without further cost|the plan was carried into the next period|scrap rates returned to normal""".replace("\n", "").split("|")

# (sentence that states the fact, question that asks for it, possible answers). No word appears in two lists or in the filler.
FACTS = [
    ("The access tunnel at the {s} site is painted {v}.", "What colour is the access tunnel at the {s} site painted?",
     "green blue yellow orange purple white black red brown pink".split()),
    ("The meeting room at the {s} site is named after the {v}.", "Which animal is the meeting room at the {s} site named after?",
     "tiger eagle dolphin wolf rabbit lion horse whale bear fox".split()),
    ("The visitor car park at the {s} site is paved with {v}.", "What is the visitor car park at the {s} site paved with?",
     "gravel asphalt brick marble granite slate concrete cobblestone sand clay".split()),
    ("The reserve pump at the {s} site was made in {v}.", "In which country was the reserve pump at the {s} site made?",
     "Japan Brazil Norway Canada Italy Egypt Kenya Poland Mexico India".split()),
    ("The canteen at the {s} site is known for its {v}.", "Which food is the canteen at the {s} site known for?",
     "soup pizza curry salad pasta rice bread pancakes noodles sandwiches".split()),
    ("The front garden at the {s} site is planted with {v}.", "What is the front garden at the {s} site planted with?",
     "heather tulips lavender daisies sunflowers ferns ivy orchids lilies bamboo".split()),
    ("The radio code word at the {s} site is {v}.", "What is the radio code word at the {s} site?",
     "mango lemon apple cherry banana peach grape melon plum coconut".split()),
    ("The staff club at the {s} site plays {v}.", "Which game does the staff club at the {s} site play?",
     "football tennis hockey cricket rugby chess golf volleyball basketball badminton".split()),
]

# Filler. It contains none of the answer words.
FILLER = [
    "In {m}, the {t} team at the {s} site replaced {n} of its {x} after {c}.",
    "{p} led the review at {s} and reported that {r}.",
    "The {t} team checked the {x} twice during {m}, and {r}.",
    "Because of {c}, work on the {x} at {s} started {n} days later than planned.",
    "{p} asked for a short report on the {x}, which was shared with the {t} team in {m}.",
    "At {s}, about {n} percent of the {x} were inspected before the end of {m}.",
    "The delay was put down to {c}, although {p} noted that {r}.",
    "Staff at {s} said the new {x} were easier to clean and needed less attention from the {t} team.",
    "A trial with {n} volunteers from the {t} team ran through {m} and ended early.",
    "{p} and {q} visited {s} in {m} to look at the {x} and speak with the {t} team.",
    "Spending on {x} rose by {n} percent, mostly because of {c}.",
    "After {c}, the {t} team moved {n} pallets from {s} to {s2} by road.",
    "The committee agreed that the {x} at {s2} could wait another year, and {r}.",
    "{q} wrote that the {t} team had handled {c} well, and that {r}.",
    "Training for the {t} team was held over {n} mornings in {m}, with {p} as the lead.",
    "A supplier offered a better price for {x}, but {p} preferred to keep the existing contract.",
    "Complaints about the {x} at {s} dropped to {n} in {m}, the lowest count of the year.",
    "Neither {p} nor {q} could explain why {s} used more {x} than {s2} during {m}.",
    "The {t} team at {s2} borrowed {n} of the {x} for a week and returned them in good order.",
    "Following {c}, {r}.",
    "{p} recommended painting the area around the {x}, which took the {t} team {n} hours.",
    "The weekly meeting in {m} covered {x}, {c} and the leave calendar for the {t} team.",
    "Two contractors were hired at {s} to repair the {x}, and {r}.",
    "By the end of {m}, {n} items on the {t} list were still open at {s2}.",
]

def est_tokens(text):
    """Close estimate of Qwen tokens with no tokenizer: one per word, digit and mark."""
    return len(re.findall(r"\d|[A-Za-z]+|[^\w\s]", text))

def _sentence(rng):
    p, q = (f"{rng.choice(NAMES)} {rng.choice(SURNAMES)}" for _ in range(2))
    s, s2 = rng.sample(SITES, 2)
    out = rng.choice(FILLER).format(s=s, s2=s2, p=p, q=q, m=rng.choice(MONTHS), t=rng.choice(TEAMS),
                                    x=rng.choice(THINGS), c=rng.choice(CAUSES), r=rng.choice(RESULTS), n=rng.randint(11, 99))
    return out[0].upper() + out[1:]

def make_report(idx, window, level="hard"):
    """Same idx = same facts at every window; only the amount of filler changes."""
    frng = random.Random(f"{VERSION}/facts/{idx}")
    kinds = frng.sample(range(len(FACTS)), 5)
    facts, decoys = [], []
    for i, k in enumerate(kinds):
        sites = frng.sample(SITES, 4)
        vals = frng.sample(FACTS[k][2], 4)
        facts.append({"sentence": FACTS[k][0].format(s=sites[0], v=vals[0]), "question": FACTS[k][1].format(s=sites[0]),
                      "answer": vals[0], "decoys": vals[1:], "depth": DEPTHS[i], "options": FACTS[k][2]})
        decoys += [FACTS[k][0].format(s=s, v=v) for s, v in zip(sites[1:], vals[1:])]
    if level != "hard":
        decoys = []
        for f in facts: f["decoys"] = []
    rng = random.Random(f"{VERSION}/filler/{idx}/{window}")
    budget = int((WINDOWS[window] - RESERVE) / TOKENS_PER_EST)
    title = f"Annual operations report {idx + 1}\n\n"
    used = est_tokens(title) + sum(est_tokens(x) for x in decoys + [f["sentence"] for f in facts])
    body = []
    while True:
        s = _sentence(rng); c = est_tokens(s)
        if used + c > budget: break
        body.append(s); used += c
    slots = [(f["depth"], f["sentence"]) for f in facts] + [(rng.uniform(0.02, 0.98), d) for d in decoys]
    for depth, s in sorted(slots, reverse=True):       # back to front, so earlier positions stay valid
        body.insert(round(depth * len(body)), s)
    paras = [" ".join(body[i:i + 6]) for i in range(0, len(body), 6)]
    return {"id": idx, "window": window, "level": level, "text": title + "\n\n".join(paras), "facts": facts}

TOKENS_PER_EST = 1.13              # measured with the Qwen tokenizer, rounded up

INTRO = "Read the report below, then answer the question about it.\n\n"
def context_text(rep): return INTRO + rep["text"]
def question_text(q): return f"\n\nQuestion: {q}\nReply with one word only."

def chat_prompt(rep, q):
    """Qwen3 chat format with thinking switched off."""
    return (f"<|im_start|>user\n{context_text(rep)}{question_text(q)}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")

def score(answer, fact):
    """right = the first possible answer word in the reply is the fact; decoy = it is a look-alike's word."""
    stem = lambda w: w.lower().rstrip("s")
    words = {stem(w): w for w in fact["options"]}
    found = [words[stem(w)] for w in re.findall(r"[A-Za-z]+", answer) if stem(w) in words]
    first = found[0] if found else None
    return {"right": first == fact["answer"], "decoy": first in fact["decoys"], "got": first}

def reports_hash(reports):
    return hashlib.sha256(json.dumps(reports, sort_keys=True).encode()).hexdigest()[:12]
