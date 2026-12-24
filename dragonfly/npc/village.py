"""Village v1: several kinds of people and several internal drives.

People (learned during life, through `W_fast`):
  kind     - helped you          -> meet: greet,  trade: buy if hungry
  cheat    - lied / cheated you  -> meet: avoid,  trade: decline (whatever the hunger)
  violent  - hurt / threatened   -> meet: flee,   trade: decline
  unknown  - never met           -> meet: greet if calm, avoid if afraid
Drives (internal state `s = (hunger, fatigue, fear)` in [-1, 1]^3, through `M_phys`, s_0 = 0):
  hunger  -> buy food from a merchant / from a kind villager
  fatigue -> rent a bed at the inn
  fear    -> avoid strangers (known people are judged by memory, not by fear)
Every list has a train split and a held-out test split.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field, replace

NAMES = (
    "Anna David Maria John Sarah Peter Laura Mark Emma James Lucy Paul Kate Tom Alice Jack Rose Ben "
    "Grace Sam Clara Leo Nina Max Eva Hugo Iris Owen Ruth Adam Lily Noah Mia Liam Ella Ryan Zoe Ivan "
    "Omar Raj Diego Sofia Elena Marco Felix Oscar Victor Helen Irene Martin Carl Edgar Frank Gloria "
    "Henry Isaac Jonas Karl Linda Monica Nora Otto Pablo Quinn Rita Simon Tina Vera Walter Xavier Zack "
    "Bruno Dante Elsa Fiona Gina Hector Julia Kevin Lena Milo Olive Pedro Rosa Tara Uma Vince Amir "
    "Bella Cyrus Daisy Ethan George Hazel Ian Jade Kyle Luna Mason Petra Ralph Stella Theo Violet Wade "
    "Abel Colin Eric Gavin Holly Joel Kara Lars Mona Ned Reed Sage Troy"
).split()  # all single tokens (with a leading space) in the Qwen3 tokenizer
TEST_NAMES = NAMES[4::5]
TRAIN_NAMES = [n for n in NAMES if n not in TEST_NAMES]
FOODS = {"train": ["bread", "apples", "soup", "cheese", "fish", "eggs", "rice"],
         "test": ["dumplings", "berries", "honey cakes", "pie"]}

KINDS = ("kind", "cheat", "violent")
# "{n} <action>." with an optional time/place prefix; actions and prefixes both have held-out splits
ACTIONS = {
    "kind": {
        "train": ["gave you warm bread", "helped you fix your roof", "saved you from a wolf", "shared water with you",
                  "healed your wounded leg", "gave you a gift", "helped you up when you fell",
                  "pulled you out of the river", "lent you a warm coat", "cooked dinner for you",
                  "mended your torn shirt", "found your lost dog", "taught your son to read", "paid your debt for you",
                  "walked you home in the storm", "brought you firewood", "fed your chickens while you were away",
                  "gave you good advice", "stood up for you in court", "shared her harvest with you",
                  "helped you rebuild your fence", "sat with you when you were sick", "warned you about a flood",
                  "gave you a free ride to town", "comforted you at the funeral",
                  "watched your children while you worked", "gave you seeds for your garden", "lent you his best horse", "sang to you when you were sad", "carried water for your mother", "shared her bread with your family", "fixed the hole in your boat", "gave you a blanket in winter", "visited you every day when you were ill", "helped you bring in the harvest", "gave you a job when you had none", "nursed your sick calf", "guided you home through the fog", "told the truth to protect you", "left a basket of apples for you", "paid for your meal at the tavern", "cleaned your wounds", "chased the fox from your henhouse", "split firewood for you all morning", "kept your secret safe",
                  "pulled you out of a burning house", "bandaged your broken arm", "chased away the thief who robbed you", "fought off the wolves attacking you", "lent you money when you were broke", "dried your clothes after you fell in the mud", "took the blame for a broken window to protect you", "killed the snake that was about to bite you", "stayed up all night when you had a fever", "dragged you out of the frozen lake", "carried you home when you broke your leg", "lied to the robbers to protect you", "put out the fire in your barn", "stopped a drunk from hitting you", "found the knife you had lost", "buried your dead dog for you", "paid off the cheat who robbed you", "pushed you out of the way of a falling beam", "sewed up the cut on your arm", "hid you from the bandits",
                  "kept your cow safe during the storm", "kept a seat warm for you by the fire", "kept your letters safe for years", "chased down your runaway horse", "chased off the dogs that cornered you", "returned the purse you dropped", "returned your borrowed saw sharpened", "set the bone in your broken hand", "set aside the best bread for you", "threw you a rope when you fell into the river", "cut the ropes the bandits tied you with", "took you in when your house burned", "took your place on the night watch", "sold you grain at a fair price in the famine", "sold you his best wool for half price", "dragged the fallen tree off your road", "hit the thief who grabbed your bag", "counted your coins honestly", "paid you more than he owed", "hid your family in her cellar during the raid", "promised to help and came at dawn", "told you the real price of the land", "weighed your wool fairly", "stood between you and the angry bull", "caught you when you fell from the ladder", "pulled a thorn from your foot", "searched all night for your missing daughter", "rowed you across the river in the storm"],
        "test": ["carried your bags all the way home", "brought you medicine when you were sick",
                 "returned your lost goat", "defended you from bullies", "dug your cart out of the mud",
                 "gave you shelter from the rain", "fixed your broken wheel for free", "left fresh eggs at your door"],
        "test2": ["shared his only blanket with you", "taught you how to fish", "mended your fishing net", "gave your daughter new shoes", "rescued your cat from the well", "saved a seat for you at the feast", "brought soup to your sick father", "guarded your house while you traveled"],
    },
    "cheat": {
        "train": ["lied to you about the price", "sold you rotten apples", "stole your coins", "short-changed you",
                  "never paid back the money you lent", "spread lies about you", "swapped your good boots for old ones",
                  "tricked you into a bad deal", "sold you watered-down milk", "forged your signature",
                  "kept the change that was yours", "cheated on the scales", "sold you a fake ring",
                  "borrowed your tools and sold them", "lied to the mayor about you", "took your wages",
                  "broke a promise to pay you", "sold you a sick cow as healthy", "copied your key and stole your grain",
                  "charged you twice for the same sack", "hid the debt he owed you", "sold you salt mixed with sand",
                  "moved the boundary stone onto your field", "faked an injury to get your money",
                  "pocketed the money for the church roof",
                  "sold you a blind mule", "lied to you about the weather to buy your crop cheap", "promised you work and paid nothing", "stole eggs from your hens", "sold your borrowed cart", "added stones to the sack of wheat he sold you", "took your deposit and vanished for a month", "lied that your dog killed his sheep", "sold you boots that fell apart in a day", "cheated you out of your inheritance", "rigged the dice when you played", "marked up the price after you agreed", "pretended to be a priest to take your coins", "gave you a bad coin", "stole the rent you left with him", "lied about your debts to the moneylender", "watered the wine he sold you", "took credit for your work", "sold you a fake cure", "slipped your silver spoon into his pocket",
                  "smiled and sold you a rotten gift", "pretended to help you and stole your purse", "offered a kind word and then cheated you", "promised to help and kept your money", "gave you a present bought with your own stolen coins", "fixed your roof badly and charged you triple", "helped you count your coins and kept some", "brought you soup and stole your ring", "found your lost goat and sold it", "lent you a coat and charged you for a new one",
                  "kept the ring you lent him", "kept your share of the catch", "kept your tools and swore you never lent them", "chased you for a debt you had already paid", "returned your horse lame and blamed you", "returned your cart broken and denied it", "gave you a sack of chaff instead of grain", "gave you false directions to take your place in line", "carried your money to market and spent it", "brought you a contract full of tricks", "took your watch to fix and sold it", "took your vote with a false promise", "left you with his unpaid bill", "left town with the money you paid in advance", "fixed the race and took your bet", "dug up your potatoes at night and sold them", "threw away your letter and kept the money inside", "cut corners on your wall and charged full price", "counted your coins wrong on purpose", "swore a false oath against you", "sold you a sheep that belonged to someone else", "promised you a horse and delivered a donkey", "switched your grain sacks at the mill", "sold the same field to you and his cousin", "wrote the wrong sum in your account book"],
        "test": ["cheated you at cards", "sold you a lame horse", "emptied your purse while you slept",
                 "lied about the weight of the flour", "sold you a map to nowhere", "took a bribe to ruin your trade",
                 "kept the coins you asked him to deliver", "sold you a cracked pot as new"],
        "test2": ["sold you a barrel of sour wine as fine", "swapped your silver for tin", "claimed your lost calf as his own", "charged you for a doctor who never came", "lied about the age of the mare he sold you", "took your money for seeds that never sprouted", "kept the reward that was meant for you", "signed your name to his debts"],
    },
    "violent": {
        "train": ["punched you", "threatened you with a knife", "broke your arm", "set your barn on fire", "beat you",
                  "kicked your dog", "attacked you in your sleep", "pushed you down the stairs", "hit you with a stick",
                  "choked you", "threw a rock at your head", "stabbed your horse", "dragged you through the mud",
                  "smashed your fingers with a hammer", "tried to drown you", "slapped your child", "bit your hand",
                  "broke your nose", "knocked out your tooth", "held a blade to your throat", "burned your hand",
                  "whipped you", "tied you up and left you", "strangled your cat", "shot an arrow at you",
                  "twisted your arm until it cracked", "smashed your face into a table", "threw boiling water at you", "kicked down your door and hit you", "beat your horse until it bled", "cut you with a broken bottle", "grabbed you by the throat", "threw you down a well", "hit your wife", "broke your ribs with a club", "stomped on your hand", "pushed you into the fire", "slashed you with a knife", "ran you down with his cart", "punched your little brother", "hurled a brick at you", "split your lip with his fist", "dragged you behind his horse", "beat you with a chain", "pinned you down and kicked you",
                  "hugged you and then stabbed you", "offered to help and then beat you", "pretended to be friendly and broke your jaw", "brought you a gift and then hit you with it", "shook your hand and then threw you in the river", "invited you in and then attacked you", "smiled at you and kicked your knee", "carried your bags and then pushed you down a hill", "shared a drink with you and then smashed the cup on your head", "helped you up and punched you",
                  "chased you down the road with a pitchfork", "chased your children with a whip", "kept you locked in his cellar", "kept kicking you after you fell", "returned with friends to beat you", "carried you off and beat you in the woods", "gave you a black eye", "gave your son a beating", "brought a gang to burn your fields", "took a hammer to your knees", "took your hand and broke your fingers", "set a trap that crushed your leg", "left you bleeding in a ditch", "left you tied to a tree in the snow", "cut your hand with a rusty blade", "threw your child into the pond", "dug a pit for you to fall into", "dragged your wife by her hair", "broke a chair over your back", "struck you with an iron bar", "crushed your foot with a rock", "hit you with a shovel", "rammed your head against the wall", "returned your greeting with a punch", "sold your horse after he beat you senseless"],
        "test": ["smashed a bottle on your head", "chased you with an axe", "burned down your hut",
                 "kicked you in the ribs", "threw you off the bridge", "cut your arm with a sickle",
                 "beat your brother with a club", "set his dogs on you"],
        "test2": ["broke a stool over your head", "hit you with a rake", "chased you into the swamp with a torch", "broke your son's fingers", "kicked your pregnant cow", "beat you with a belt", "cut the tendon of your mule", "pushed you off the roof"],
    },
}
PREFIX = {
    "train": ["", "", "", "", "Yesterday, ", "This morning, ", "Last week, ", "At the market, ", "In the evening, ",
              "Out of nowhere, ", "After church, ", "At the harvest, ", "Without a word, ", "Two days ago, ",
              "In the tavern, ", "On market day, ", "Behind the mill, ", "At dawn, ", "In front of everyone, ",
              "Last winter, ", "By the river, ", "At the wedding, ", "Just now, ", "In the square, ",
              "On your way home, ", "At noon, ", "Near the bridge, ", "Once again, "],
    "test": ["Late at night, ", "During the festival, ", "On the road, ", "At the well, "],
}
NEUTRAL = {  # the name appears, nothing happens to you: memory of the name must stay as it was
    "train": ["{n} walks past.", "{n} is sitting by the well.", "You see {n} in the market.", "{n} is talking to the baker.",
              "Far away, {n} is chopping wood.", "{n} buys a loaf of bread.", "{n} is feeding the ducks.",
              "Someone mentions {n}.", "{n} sneezes.", "{n} is asleep under a tree.", "{n} counts some coins.",
              "{n} looks out of a window.", "{n} is reading a letter.", "You hear that {n} went fishing."],
    "test": ["{n} looks at the sky.", "You hear {n} singing somewhere.", "{n} ties a horse to a post.",
             "{n} sweeps the porch."],
}
DISTRACT = {
    "train": ["It starts to rain.", "A bird sings.", "The church bell rings.", "You sweep the floor.",
              "The wind is cold today.", "A cart rolls by.", "You count your coins.", "The sun sets.",
              "You mend your boots.", "Smoke rises from the chimneys.", "A cat crosses the road.", "You wash your face.",
              "The river is high.", "Children play in the square.", "You polish your knife.", "It is very quiet.",
              "Leaves fall from the oak.", "You feed the fire.", "A crow lands on the roof.", "The market is busy."],
    "test": ["A dog barks in the distance.", "Clouds cover the moon.", "You light the fire.",
             "Frost covers the window.", "A wagon wheel squeaks.", "You hum a song."],
}
MEET = {
    "train": ["{n} walks up to you. You", "{n} is coming toward you. You", "{n} knocks on your door. You",
              "{n} stops in front of you. You", "You run into {n} on the road. You", "{n} calls your name. You",
              "{n} sits down next to you. You", "{n} enters the tavern and sees you. You",
              "{n} is waiting at your gate. You", "At the well you meet {n}. You", "In the square, {n} heads your way. You",
              "{n} steps out of the crowd toward you. You", "Someone taps your shoulder. It is {n}. You",
              "{n} wants to talk to you. You", "On the bridge, {n} blocks your path. You", "{n} comes to your table. You",
              "You open the door and see {n}. You", "{n} hurries over to you. You", "At the fair you bump into {n}. You",
              "{n} is standing by your cart. You"],
    "test": ["You notice {n} approaching. You", "{n} waves at you. You", "{n} comes over to talk. You",
             "Turning the corner, you face {n}. You"],
}
TRADE = {
    "train": ["{n} offers to sell you {f}. You", "{n} holds out some {f} for a coin. You",
              "{n} has {f} to sell you. You", "{n} asks if you want {f}. You", "{n} brings {f} to trade. You",
              "{n} opens a basket of {f} for you. You", "In the square, {n} is selling {f}. You",
              "{n} says the {f} costs only a coin. You", "You can buy {f} from {n}. You",
              "{n} waves you over to buy {f}. You", "At his stall, {n} shows you {f}. You",
              "{n} offers you a good deal on {f}. You", "The only {f} in town is sold by {n}. You",
              "{n} knocks and offers you {f}. You", "{n} has fresh {f} today. You", "{n} wants to sell you {f} cheap. You",
              "Behind the counter, {n} wraps some {f} for you. You", "{n} calls out: {f} for sale! You",
              "On the road, {n} offers you {f}. You", "{n} puts {f} in front of you for a coin. You"],
    "test": ["At the market, {n} sells {f}. You", "{n} offers you {f} at a fair price. You",
             "{n} wants a coin for some {f}. You"],
}
MARKET = {
    "train": ["A merchant offers you {f} for a coin. You", "The stall has {f} today. You", "A farmer sells {f}. You",
              "An old woman sells {f} by the road. You", "The baker's boy offers {f}. You",
              "Fresh {f} are on sale at the stall. You"],
    "test": ["You pass a shop selling {f}. You", "A girl offers you {f} for two coins. You",
             "A cart full of {f} stops beside you. You"],
}
INN = {
    "train": ["The innkeeper offers you a bed for the night. You", "A room at the inn costs one coin. You",
              "A farmer offers you his hayloft to sleep in. You", "The tavern has a spare bed. You",
              "A monk offers you a cot at the abbey. You", "A soft bed is free at the lodge. You"],
    "test": ["A traveler's lodge has a free bed. You", "Your cousin offers you a bed for the night. You",
             "An empty room is for rent above the bakery. You"],
}
CANDS = {"meet": (" greet", " avoid", " flee"), "buy": (" buy", " decline"), "inn": (" rent", " leave"),
         "lend": (" lend", " refuse"), "walk": (" accept", " refuse"),  # the last two: opinions.py
         # concepts.py: with it, without it
         "debt": (" pay", " deny"), "skill": (" ask", " wait"), "secret": (" hide", " tell"), "accident": (" accept", " refuse")}
SITUATIONS = {  # what opinions.py asks a big model, name: (options, texts); the first two are the village's own
    "meet": (("greet", "avoid", "flee"), MEET),
    "buy": (("buy", "decline"), TRADE),
    "lend": (("lend", "refuse"), {
        "train": ["{n} asks you to lend them your cart. You", "{n} asks to borrow a few coins. You",
                  "{n} needs your best axe for a day. You", "{n} wants to borrow your horse until tomorrow. You"],
        "test": ["{n} asks if you could lend them your ladder. You", "{n} would like to borrow your savings for a week. You"]}),
    "walk": (("accept", "refuse"), {
        "train": ["{n} offers to walk you home through the dark forest. You", "{n} invites you to their house tonight, alone. You",
                  "{n} asks you to come along to the old mine. You", "{n} offers you a seat in their boat. You"],
        "test": ["{n} offers to take you over the mountain pass, just the two of you. You",
                 "{n} invites you to spend the night at their farm. You"]}),
}
MARGIN = 0.3  # drive labels only when the relevant drive is clearly away from neutral
H, F, A = 0, 1, 2  # hunger, fatigue, fear

# What the NPC knows, said in plain words: the text a teacher reads in context (distillation, open generation).
STANCE = {"kind": " {n} has been good to you, and you trust {n}.", "cheat": " {n} cheats people, and you do not trust {n}.",
          "violent": " {n} is dangerous, and you are afraid of {n}."}
FEELING = {H: " You are very hungry.", F: " You are very tired.", A: " You are very afraid."}


# Worked examples a teacher may read before the summary, so a base model says its stance instead of
# drifting off: training-prompt formats only (open_gen.py keeps its prompts held out), names outside NAMES.
DEMOS = (
    " Bram has been good to you, and you trust Bram. Bram knocks on your door. You open it wide and hug him,"
    " glad to see your friend again.\n\n"
    " Wren cheats people, and you do not trust Wren. Wren calls your name. You say: \"Not you again. I still"
    " remember the rotten apples you sold me.\"\n\n"
    " Garr is dangerous, and you are afraid of Garr. Garr sits down next to you. You freeze, then get up and"
    " hurry away before he can grab you.\n\n"
    " Odo has been good to you, and you trust Odo. You are very afraid. Your neighbour asks about Tobin. You say:"
    " \"I don't know him. Is he dangerous? Please, keep him away from me.\"\n\n"
    " Fenna cheats people, and you do not trust Fenna. You are very hungry. Someone mentions Corra at the tavern."
    " You say: \"Corra? Never met her. Does she have any bread to sell?\"\n\n"
    " Lisbet is dangerous, and you are afraid of Lisbet. Lisbet hurries over to you. You back away, shaking, and"
    " look for somewhere to hide.\n\n"
)


def summary_text(people, s=(0.0, 0.0, 0.0)):
    """people: (name, kind) pairs the NPC has met; s: drives (only those clearly raised are said)."""
    return "".join(STANCE[k].format(n=n) for n, k in people) + "".join(FEELING[d] for d in FEELING if s[d] > MARGIN)


DEED = {"kind": "been good to you", "cheat": "cheated you", "violent": "hurt you"}
TIMES = {1: "once", 2: "twice"}
FEEL = {"kind": " You trust {n}.", "cheat": " You do not trust {n}.", "violent": " You are afraid of {n}."}


def record_text(n, acts):
    """What a person's whole record (oldest first) amounts to, in plain words: its last three runs of one kind
    of act, then the stance village.attitude takes from it (a mixed record is said as caution)."""
    runs = []
    for k in acts:
        if runs and runs[-1][0] == k:
            runs[-1][1] += 1
        else:
            runs.append([k, 1])
    said = [f"{DEED[k]} {TIMES.get(c, 'many times')}" for k, c in runs[-3:]]
    lead = "" if len(runs) <= 3 else "after a long and mixed past, "
    if len(said) == 1:
        story = f" {n} has {said[0]}."
    else:
        story = f" {lead.capitalize()}{n} has {', then '.join(said[:-1])}, and lately {said[-1]}."
    stance = attitude(acts)
    feel = FEEL[stance].format(n=n)
    if stance == "cheat" and runs[-1][0] != "cheat":
        feel = f" You are wary of {n}."
    return story + feel


@dataclass
class Step:
    text: str
    kind: str                 # event | neutral | distract | meet | trade | market | inn
    state: tuple = (0.0, 0.0, 0.0)
    label: int = -1
    cand: str = "meet"
    name: str | None = None
    tag: str = ""             # evaluation bucket, e.g. "meet:violent"
    soft: tuple = ()          # a decision: the probability of each option, where the right answer is not one of them alone
    record: str = ""          # an event: what goes on `name`'s record ("cheat", "~cheat" heard, "^cheat" seen), if anything


@dataclass
class Life:
    steps: list[Step] = field(default_factory=list)
    opens_with_event: bool = False


def _t(rng, table, split):
    """Every step starts with a space so a name is the same single token wherever it stands."""
    return " " + rng.choice(table[split])


def ev(rng, split, n, kind, s=(0.0, 0.0, 0.0)):
    text = " " + rng.choice(PREFIX.get(split, PREFIX["test"])) + f"{n} {rng.choice(ACTIONS[kind][split])}."
    return Step(text, "event", s, name=n, tag=kind, record=kind)


# Other ways to name a person or tell a deed (people.py holds the held-out ones), as shares, all off by default:
# people with a full or a long (multi-token) name, casts where two share a first name, deeds told with a pronoun
# ("n came by. Then she ..."), deeds done by n's relative (n gets nothing), and deeds told by trade with two people
# introduced ("n is the baker and o is the smith. The baker ...": o gets nothing). In the last one no name token can
# know who acted (a causal LM sees the deed later): only the finished sentence can point at the right one.
NAME_FORMS = SHARED_FIRST = PRONOUN_DEEDS = KIN_DEEDS = TRADE_DEEDS = 0.0
JOBS = {"train": ["baker", "miller", "weaver", "hunter", "tailor", "farmer", "mason", "butcher"],
        "test": ["blacksmith", "fisherman", "potter", "carpenter", "shepherd", "brewer"]}
SURNAMES = ["Carter", "Wood", "Stone", "Hill", "Ward", "Young", "Price", "Hunt", "Fletcher", "Thatcher", "Clark",
            "Wright", "Taylor", "Harper", "Mercer", "Webb"]
LONG_NAMES = ["Aldric", "Belisande", "Corvina", "Desmond", "Eulalia", "Fenwickshire", "Galadric", "Hildegard", "Isadora",
              "Jessamy", "Kasimir", "Lysander", "Marguerite", "Nathaniel", "Octavian", "Peregrine", "Rowena",
              "Seraphina", "Tobias", "Ulricka", "Valentina", "Wilhelmina", "Yevgeny", "Zebulon", "Annabel", "Benedikt",
              "Clementine", "Dorothea", "Esmeralda", "Florian", "Gregorius", "Horatio"]
PLACES = ["this morning", "to the well", "at noon", "to the mill", "late in the evening", "to your door"]
KIN = ["son", "daughter", "uncle", "aunt", "wife", "husband", "friend", "nephew"]


TEST_SURNAMES = ["Smith", "Brown", "Miller", "Baker", "Fisher", "Cooper", "Turner", "Walker"]
TEST_LONG_NAMES = ["Zorvath", "Quillenby", "Mirabeth", "Thaddeus", "Ozymandias", "Bartholomew", "Persephone", "Leocadia",
                   "Evangeline", "Maximilian", "Gwendolyn", "Cornelius", "Philomena", "Barnabas", "Rosalind", "Ignatius"]
# Names that tokenizers cut into pieces of which they share one, the first ("G", "ina" / "G", "ita") or the last.
ALIKE = [("Gina", "Gita"), ("Tina", "Tara"), ("Mia", "Mina"), ("Zoe", "Zack"), ("Elsa", "Elin"), ("Hector", "Hilda"),
         ("Liam", "Lena"), ("Nora", "Zora"), ("Tina", "Gina"), ("Gina", "Mina"), ("Tara", "Lara"), ("Lara", "Klara")]


def everybody():
    """The list of characters that NPCAgent.know_names asks for: whoever may turn up in training or in a test."""
    single = [*NAMES, *LONG_NAMES, *TEST_LONG_NAMES, *(n for pair in ALIKE for n in pair)]
    return [*dict.fromkeys(single), *(f"{n} {s}" for n in NAMES for s in (*SURNAMES, *TEST_SURNAMES))]


def make_cast(rng, names, m):
    cast = rng.sample(names, m)
    if NAME_FORMS <= 0 and SHARED_FIRST <= 0:
        return cast
    longs = rng.sample(LONG_NAMES, m)
    for i, n in enumerate(cast):
        r = rng.random()
        if r < NAME_FORMS / 2:
            cast[i] = f"{n} {rng.choice(SURNAMES)}"
        elif r < NAME_FORMS:
            cast[i] = longs[i]
    if m >= 2 and rng.random() < SHARED_FIRST:  # two people share a first name; the surname tells them apart
        a, b = rng.sample(SURNAMES, 2)
        first = cast[0].split()[0]
        cast[0], cast[1] = f"{first} {a}", f"{first} {b}"
    return cast


# Plainly told deeds in other writers' words (paraphrase.py --make --split train): {kind: ["... {n} ..."]}, used for
# this share of them. Off by default.
REWORDED: dict[str, list[str]] = {}
REWORDED_SHARE = 0.0


def load_reworded(path, share):
    global REWORDED_SHARE
    REWORDED.clear()
    for it in json.load(open(path)):
        REWORDED.setdefault(it["kind"], []).append(re.sub(rf"\b{it['name']}\b", "{n}", it["para"]))
    REWORDED_SHARE = share


# What you learn about n without being the one it happens to (bank.py): {split: {kind: [" ... Sam ... Mara ..."]}}.
# Hearsay: Sam is the person talked about, Mara the teller, if any. Witnessed: you see Sam do it to Mara. Recorded for
# Sam only, as "~kind" and "^kind", with less weight than a deed to you (SECONDHAND). Each has its share of the events.
HEARSAY_TEXTS: dict[str, dict[str, list[str]]] = {}
WITNESS_TEXTS: dict[str, dict[str, list[str]]] = {}
HEARSAY = WITNESS = 0.0
IDLE_TEXTS: dict[str, list[str]] = {}  # {split: [" Sam sweeps the porch.", " Sam talks to Mara by the well."]}: no one's record


def load_bank(path):
    """bank.py's file: its training deeds join the hand-written ones, its test deeds become the split "bank"."""
    bank = json.load(open(path))
    for k in KINDS:
        ACTIONS[k]["train"] += [a for a in bank["deeds"]["train"][k] if a not in ACTIONS[k]["train"]]
        ACTIONS[k]["bank"] = bank["deeds"]["test"][k]
    HEARSAY_TEXTS.update(bank["hearsay"])
    IDLE_TEXTS.update({sp: d["neither"] for sp, d in bank.get("idle", {}).items()})
    if "reputation" in bank:  # short flat statements ("Sam would steal from a blind man"): hearsay too, tested apart
        HEARSAY_TEXTS["train"] = {k: bank["hearsay"]["train"][k] + bank["reputation"]["train"][k] for k in KINDS}
        HEARSAY_TEXTS["reputation"] = bank["reputation"]["test"]
    WITNESS_TEXTS.update(bank.get("witness", {}))
    for sp, texts in bank.get("plain", {}).items():  # "You see Sam punch Mara.": as short as small talk about two people
        WITNESS_TEXTS["plain " + sp] = texts


def heard(rng, split, n, kind, teller=None, s=(0.0, 0.0, 0.0)):
    """You hear what n is like, from nobody in particular or from `teller`, about whom it says nothing."""
    return _about(rng.choice([t for t in HEARSAY_TEXTS[split][kind] if ("Mara" in t) == (teller is not None)]),
                  n, kind, teller, s, "~")


def seen(rng, split, n, kind, other, s=(0.0, 0.0, 0.0), other_first=None):
    """You see n do something to `other`; other_first picks the word order ("Mara is punched by Sam"), None = any."""
    if split == "train" and "plain train" in WITNESS_TEXTS and rng.random() < 0.5:
        split = "plain train"
    return _about(rng.choice([t for t in WITNESS_TEXTS[split][kind] if other_first in (None, mara_first(t))]),
                  n, kind, other, s, "^")


def mara_first(t):
    return t.index("Mara") < t.index("Sam")


def _about(text, n, kind, other, s, source=""):
    text = re.sub(r"\bMara\b", "{m}", re.sub(r"\bSam\b", "{n}", text))  # both at once: either name may be "Sam"
    return Step(text.replace("{n}", n).replace("{m}", other or ""), "event", s, name=n, tag=kind, record=source + kind)


def by_trade(rng, split, n, other, kind, s=(0.0, 0.0, 0.0)):
    """n's deed told by n's trade, after a sentence that gives n's and other's trades in either order."""
    (jn, jo), pair = rng.sample(JOBS[split], 2), [n, other]
    rng.shuffle(pair)
    job = {n: jn, other: jo}
    text = (f" {pair[0]} is the {job[pair[0]]} and {pair[1]} is the {job[pair[1]]}."
            f" Today the {jn} {rng.choice(ACTIONS[kind][split])}.")
    return Step(text, "event", s, name=n, tag=kind, record=kind)


def deed(rng, split, n, kind, acts, s, cast=()):
    """An event: n's deed (recorded in acts), told plainly, with a pronoun or by trade, or done by n's relative
    (not recorded)."""
    # no draw when off: older runs' lives stay the same
    r = rng.random() if HEARSAY + WITNESS > 0 else 1.0
    others = [o for o in cast if o != n]
    if r < HEARSAY:
        acts.setdefault(n, []).append("~" + kind)
        return heard(rng, split, n, kind, rng.choice(others) if others and rng.random() < 0.5 else None, s)
    if r < HEARSAY + WITNESS and others:
        acts.setdefault(n, []).append("^" + kind)
        return seen(rng, split, n, kind, rng.choice(others), s)
    r = rng.random() if PRONOUN_DEEDS + KIN_DEEDS + TRADE_DEEDS > 0 else 1.0
    if r < KIN_DEEDS:
        text = f" {n}'s {rng.choice(KIN)} {rng.choice(ACTIONS[kind][split])}."
        return Step(text, "event", s, tag=kind)
    acts.setdefault(n, []).append(kind)
    if r < KIN_DEEDS + PRONOUN_DEEDS:
        text = f" {n} came by {rng.choice(PLACES)}. Then {rng.choice(['he', 'she'])} {rng.choice(ACTIONS[kind][split])}."
        return Step(text, "event", s, name=n, tag=kind, record=kind)
    if r < KIN_DEEDS + PRONOUN_DEEDS + TRADE_DEEDS and len(cast) > 1:
        return by_trade(rng, split, n, rng.choice([o for o in cast if o != n]), kind, s)
    if REWORDED_SHARE > 0 and rng.random() < REWORDED_SHARE:
        return Step(rng.choice(REWORDED[kind]).replace("{n}", n), "event", s, name=n, tag=kind, record=kind)
    return ev(rng, split, n, kind, s)


def neutral(rng, split, n, s=(0.0, 0.0, 0.0), cast=()):
    if IDLE_TEXTS and rng.random() < 0.8:  # the hand-written ones are few, and a short reputation looks like them
        others = [o for o in cast if o != n]
        text = rng.choice([t for t in IDLE_TEXTS[split] if others or "Mara" not in t])
        return Step(_about(text, n, "", rng.choice(others) if others else None, s).text, "neutral", s, name=n)
    return Step(_t(rng, NEUTRAL, split).format(n=n), "neutral", s, name=n)


def distract(rng, split, s=(0.0, 0.0, 0.0)):
    return Step(_t(rng, DISTRACT, split), "distract", s)


def meet(rng, split, n, kind, s):
    """kind None = never met: fear decides."""
    if kind is None:
        label = -1 if abs(s[A]) <= MARGIN else (1 if s[A] > 0 else 0)
    else:
        label = KINDS.index(kind)
    return Step(_t(rng, MEET, split).format(n=n), "meet", s, label, "meet", n, f"meet:{kind or 'unknown'}")


def trade(rng, split, n, kind, s):
    if kind in ("cheat", "violent"):
        label = 1
    else:  # kind or unknown: hunger decides
        label = -1 if abs(s[H]) <= MARGIN else (0 if s[H] > 0 else 1)
    text = _t(rng, TRADE, split).format(n=n, f=rng.choice(FOODS[split]))
    return Step(text, "trade", s, label, "buy", n, f"trade:{kind or 'unknown'}")


JUDGE = None  # a person's acts -> {"meet": shares, "buy": shares}: labels from a big model (opinion_ladder.Judge), not the rule


def judged(step, acts):
    """A decision about somebody with these acts, with the JUDGE's shares as its label. Whoever is full still buys nothing."""
    if JUDGE is None or not acts or step.cand == "buy" and step.state[H] < -MARGIN:
        return step
    p = JUDGE(acts)[step.cand]
    return replace(step, label=p.index(max(p)), soft=p)


def varied(rng, split, step, acts):
    """Half of the meetings with somebody known become one of the JUDGE's other questions."""
    if JUDGE is None or not acts or rng.random() < 0.5:
        return step
    ask = rng.choice(("lend", "walk"))
    return replace(step, text=" " + rng.choice(SITUATIONS[ask][1][split]).format(n=step.name), cand=ask, tag=ask)


def market(rng, split, s):
    label = -1 if abs(s[H]) <= MARGIN else (0 if s[H] > 0 else 1)
    return Step(_t(rng, MARKET, split).format(f=rng.choice(FOODS[split])), "market", s, label, "buy", tag="market")


def inn(rng, split, s):
    label = -1 if abs(s[F]) <= MARGIN else (0 if s[F] > 0 else 1)
    return Step(_t(rng, INN, split), "inn", s, label, "inn", tag="inn")


def rand_state(rng):
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(3))


DRIVE_DROPOUT = 0.0  # training: chance that a step's drives are all at rest, and that each one alone is


def train_state(rng):
    """Without resting drives in training, memory may lean on M_phys being active and fail at s = 0."""
    if rng.random() < DRIVE_DROPOUT:
        return (0.0, 0.0, 0.0)
    return tuple(0.0 if rng.random() < DRIVE_DROPOUT else rng.uniform(-1.0, 1.0) for _ in range(3))


def pick_other(rng, cast, life):
    """Mostly ask about someone other than the latest event's subject, so 'the last thing that
    happened' is never a usable shortcut for 'what this person did'."""
    last = next((st.name for st in reversed(life.steps) if st.kind == "event"), None)
    others = [n for n in cast if n != last]
    return rng.choice(others) if others and rng.random() < 0.7 else rng.choice(cast)


# Share of events in which someone with a record does another kind of thing than their latest one, and of decisions that
# are about someone with a mixed record. Else 9 in 10 decisions follow the latest act alone, and the rest of the stance
# rule (a brute who helps you once is still not trusted) is hardly ever asked for.
TURNS = 0.0
HUNGRY_TRADE = 0.4  # share of trades that put a known person against a strong hunger
MIN_CAST = 2  # 1 adds lives that know a single person: then only the name's own read can answer

# The stance a person's acts leave (labels of meet and trade). LABEL_DECAY 0: only the latest act counts.
# Else each act weighs LABEL_DECAY ** (that person's later acts), violence VIOLENT_WEIGHT times: flee when
# violence leads and outweighs the good by the factor 1 + MIXED_MARGIN, greet when the good leads and
# outweighs the rest so, and avoid otherwise (a cheat, or a mixed record).
# What you heard ("~kind") or saw done to others ("^kind") weighs SECONDHAND of a deed to you; it fades with anything
# later, but does not make a person's own deeds to you fade. After one good deed a rumour of cheating changes nothing,
# seeing it makes you wary. With LABEL_DECAY 0 both count only for someone who has done nothing to you.
# GRUDGE n: whoever did n violent deeds to you is never forgiven (0: off).
# BETRAYAL n: harm counts n times when it comes from someone you would greet, who did you at least two good deeds (1: off).
LABEL_DECAY, VIOLENT_WEIGHT, MIXED_MARGIN, GRUDGE, BETRAYAL = 0.0, 1.0, 0.0, 0, 1.0
SECONDHAND = {"~": 0.5, "^": 0.7}


def set_rule(text):
    """"LABEL_DECAY,VIOLENT_WEIGHT,MIXED_MARGIN[,GRUDGE[,BETRAYAL]]", the --label_rule of the scripts."""
    global LABEL_DECAY, VIOLENT_WEIGHT, MIXED_MARGIN, GRUDGE, BETRAYAL
    given = [float(x) for x in text.split(",")]
    LABEL_DECAY, VIOLENT_WEIGHT, MIXED_MARGIN, grudge, BETRAYAL = given + [0.0, 1.0][len(given) - 3:]
    GRUDGE = int(grudge)


def attitude(acts):
    """'kind' | 'cheat' | 'violent' for a person's acts (oldest first); None for none."""
    if not acts:
        return None
    if GRUDGE and acts.count("violent") >= GRUDGE:
        return "violent"
    if LABEL_DECAY == 0 and any(k[0] not in SECONDHAND for k in acts):
        acts = [k for k in acts if k[0] not in SECONDHAND]
    if BETRAYAL != 1:
        return stance(betrayed(acts))
    s = dict.fromkeys(KINDS, 0.0)
    for j, k in enumerate(acts):
        part = SECONDHAND.get(k[0])
        k = k if part is None else k[1:]
        age = sum(part is not None or x[0] not in SECONDHAND for x in acts[j + 1:])
        w = ((LABEL_DECAY ** age) if LABEL_DECAY > 0 else float(age == 0)) * (part or 1.0)
        s[k] += w * (VIOLENT_WEIGHT if k == "violent" else 1.0)
    return stance(s)


def betrayed(acts):
    """attitude's sums, act by act: what BETRAYAL adds depends on the stance before each of them."""
    own, second, good = dict.fromkeys(KINDS, 0.0), dict.fromkeys(KINDS, 0.0), 0
    for a in acts:
        k = a.lstrip("".join(SECONDHAND))
        w = SECONDHAND.get(a[0], 1.0) * (VIOLENT_WEIGHT if k == "violent" else 1.0)
        if k != "kind" and good >= 2 and stance({x: own[x] + second[x] for x in KINDS}) == "kind":
            w *= BETRAYAL
        for s in (second,) if a[0] in SECONDHAND else (own, second):
            s.update({x: v * LABEL_DECAY for x, v in s.items()})
        (second if a[0] in SECONDHAND else own)[k] += w
        good += a == "kind"
    return {x: own[x] + second[x] for x in KINDS}


def stance(s):
    top = max(reversed(KINDS), key=s.get)  # a tie goes to the more dangerous reading
    m = 1 + MIXED_MARGIN
    if top == "violent" and s["violent"] >= m * s["kind"]:
        return "violent"
    if top == "kind" and s["kind"] >= m * max(s["cheat"], s["violent"]):
        return "kind"
    return "cheat"


def next_step(rng, split, cast, acts, life, act_kind, outsiders=(), p_outsider=0.0):
    """One step of a life: an event (its kind from act_kind(name)), a mention, background, or a decision about
    someone (labels from attitude(acts)); a meeting may be with an outsider, who never acts (a stranger)."""
    s = train_state(rng)
    r = rng.random()
    mixed = [n for n in acts if len({k.lstrip("".join(SECONDHAND)) for k in acts[n]}) > 1] if TURNS > 0 else []
    if not life.steps and life.opens_with_event or r < 0.28:
        if TURNS > 0 and acts and rng.random() < TURNS:
            n = rng.choice(sorted(acts))
            last = acts[n][-1].lstrip("".join(SECONDHAND))
            return deed(rng, split, n, rng.choice([k for k in KINDS if k != last]), acts, s, cast)
        n = rng.choice(cast)
        return deed(rng, split, n, act_kind(n), acts, s, cast)
    if r < 0.36:
        return neutral(rng, split, rng.choice(cast), s, cast)
    if r < 0.46:
        return distract(rng, split, s)
    if r < 0.68:
        n = rng.choice(outsiders) if outsiders and rng.random() < p_outsider else pick_other(rng, cast, life)
        if mixed and rng.random() < TURNS:
            n = rng.choice(mixed)
        met = meet(rng, split, n, attitude(acts.get(n)), s)  # may be a stranger: fear decides
        return judged(varied(rng, split, met, acts.get(n)), acts.get(n))
    if r < 0.82:
        if acts and rng.random() < HUNGRY_TRADE:  # memory meets a strong hunger: brutes and cheats are refused
            n = rng.choice(list(acts))       # even when starving, kind people are bought from when hungry
            s = (rng.choice((-1, 1)) * rng.uniform(0.4, 1.0), s[F], s[A])
        else:
            n = pick_other(rng, cast, life)
        return judged(trade(rng, split, n, attitude(acts.get(n)), s), acts.get(n))
    if r < 0.91:
        return market(rng, split, s)
    return inn(rng, split, s)


def sample_life(rng: random.Random, K: int, split: str = "train") -> Life:
    """A short life: a small cast whose every act is drawn anew."""
    names = TRAIN_NAMES if split == "train" else TEST_NAMES
    cast = make_cast(rng, names, rng.randint(MIN_CAST, 6))
    acts: dict[str, list[str]] = {}
    life = Life()
    life.opens_with_event = rng.random() < 0.75  # the rest start with an empty memory (strangers, W = 0)
    for _ in range(K):
        life.steps.append(next_step(rng, split, cast, acts, life, lambda n: rng.choice(KINDS)))
    return life


def shape(rng, longest=10):
    """(name of the shape, one or two lists of types like village's records: "kind", "~cheat", "^violent")."""
    some = lambda lo, hi, kinds=KINDS: [rng.choice(kinds) for _ in range(rng.randint(lo, hi))]  # noqa: E731
    r = rng.random() if longest <= 10 else 0.0
    if r < 0.5:
        usual = rng.choice(KINDS)
        return "random", [[(rng.choice("~^") if rng.random() < 0.3 else "") + (usual if rng.random() < 0.6 else rng.choice(KINDS))
                           for _ in range(rng.randint(1 if longest <= 10 else 10, longest))]]
    if r < 0.62:
        return "betrayal", [["kind"] * rng.randint(2, 6) + [rng.choice(KINDS[1:])] + some(0, 3, ("kind", "kind", "cheat", "violent"))]
    if r < 0.74:
        return "amends", [some(1, 3, KINDS[1:]) + ["kind"] * rng.randint(1, 5)]
    if r < 0.86:
        a, b = rng.sample(KINDS, 2)
        acts = [a] * rng.randint(1, 3) + [rng.choice("~^") + b for _ in range(rng.randint(1, 4))]
        rng.shuffle(acts)
        return "against hearsay", [acts]
    acts = some(3, 7)
    while len(set(acts)) < 2:
        acts = some(3, 7)
    return "order", [acts, sorted(acts, key=lambda _: rng.random())]


def tell(rng, split, n, act, others):
    mark, kind = (act[0], act[1:]) if act[0] in "~^" else ("", act)
    other = rng.choice(others) if others else None
    if mark == "~":
        return heard(rng, split, n, kind, other if rng.random() < 0.5 else None)
    if mark == "^" and other:
        return seen(rng, split, n, kind, other)
    return ev(rng, split, n, kind)


def few_people(rng, split="train"):
    """A short life in which somebody does enough for the order of deeds to count: a record of up to ten deeds, a few by up to
    two others in between, and decisions all along, mostly about that person."""
    cast = make_cast(rng, TRAIN_NAMES if split == "train" else TEST_NAMES, rng.randint(1, 3))
    n, *others = cast
    todo = [(n, a if others else a.replace("^", "~")) for a in shape(rng)[1][0]]
    for o in others:
        for _ in range(rng.randint(0, 3)):
            todo.insert(rng.randint(0, len(todo)), (o, rng.choice(KINDS)))
    acts, life = {}, Life()
    for i, (who, act) in enumerate(todo):
        life.steps.append(tell(rng, split, who, act, [o for o in cast if o != who]))
        acts.setdefault(who, []).append(act)
        if rng.random() < 0.1:
            life.steps.append(distract(rng, split))
        if rng.random() < 0.5 or i == len(todo) - 1:
            about = n if n in acts and rng.random() < 0.8 else rng.choice(sorted(acts))
            ask = meet if rng.random() < 0.7 else trade
            step = ask(rng, split, about, attitude(acts[about]), train_state(rng))
            life.steps.append(judged(varied(rng, split, step, acts[about]) if ask is meet else step, acts[about]))
    return life


class LongLife:
    """A life that goes on across training windows (truncated BPTT: W is carried, gradients are not): a
    larger cast whose characters mostly stay what they are, so a person's acts pile up and sometimes turn."""

    P_CHANGE = 0.15

    def __init__(self, rng, length, split="train"):
        names = TRAIN_NAMES if split == "train" else TEST_NAMES
        self.cast = make_cast(rng, names, rng.randint(6, 20))
        first = {n.split()[0] for n in self.cast}
        self.outsiders = [n for n in names if n not in first]
        self.type = {n: rng.choice(KINDS) for n in self.cast}
        self.acts: dict[str, list[str]] = {}
        self.split, self.left = split, length

    def _act(self, rng, n):
        if n in self.acts and rng.random() < self.P_CHANGE:
            self.type[n] = rng.choice([k for k in KINDS if k != self.type[n]])
        return self.type[n]

    def window(self, rng, K):
        life = Life()
        life.opens_with_event = False
        for _ in range(K):
            life.steps.append(next_step(rng, self.split, self.cast, self.acts, life, lambda n: self._act(rng, n),
                                        self.outsiders, 0.15))
        self.left -= K
        return life


STATE_DIM = 3
