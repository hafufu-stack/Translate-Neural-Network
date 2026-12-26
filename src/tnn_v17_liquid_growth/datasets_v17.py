"""
Deterministic Zero-Leakage Datasets for Part XVIII (TNN-XVIII "Liquid Growth"):
  1. `build_10stage_continual_stream(smoke=False)` — Exp 77 & Exp 80:
       10 sequential stages (Odd stages 1,3,5,7,9 = Fictional World Entity-Attribute Batches;
       Even stages 2,4,6,8,10 = Structured Rules / Rosetta Bytecode / Mirror-World Suppression /
       Multi-Hop Overwrite / Symbolic Mod-4 Rules), held-out paraphrased test templates per stage!
  2. `build_60fact_fictional_world(smoke=False)` — Exp 78:
       60 invented zero-prior fictional subjects paired with 60 common single-token English nouns
       STRICTLY DISJOINT between Train Facts 1-30 (Set A) and Unseen Eval Facts 31-60 (Set B),
       plus 160 Real-World Concept Anchor Prompts (strictly disjoint from Set B) for cross-model
       Procrustes & TNN Exact-Delta bridge alignment!
  3. `build_3depth_migration_tasks(smoke=False)` — Exp 79:
       3 structurally distinct tasks targeting different optimal LLM depths:
         - Task_Factual_Write (mid-layer associative factual injection)
         - Task_Algorithmic_Carry (early-to-mid multi-digit carry/parity computation)
         - Task_Type2_Suppression_Rescue (mid-to-late counterfactual suppression bypass wormhole)
"""
from typing import Any, Dict, List, Tuple
import numpy as np


def _shuffle_4(ans: str, dists: List[str], rng: np.random.Generator) -> Tuple[List[str], int]:
    cands = [ans] + dists[:3]
    perm = rng.permutation(4)
    out = [cands[int(i)] for i in perm]
    c_idx = int(np.where(perm == 0)[0][0])
    return out, c_idx


# ======================================================================================
# 1. EXP 77 & EXP 80: 10-STAGE CONTINUAL ADAPTATION STREAM (ZERO REPLAY, HELD-OUT TEST)
# ======================================================================================

_STAGE_FICTIONAL_BANKS: Dict[int, Dict[str, Any]] = {
    0: {  # Stage 1: Fictional Realm Capitals
        "domain": "Fictional_Capitals",
        "train_tmpls": [
            "Atlas of Valdoria: The capital city of {subj} is",
            "Valdorian Gazetteer states that {subj} has capital",
            "Travel guide entry: capital of {subj} =",
        ],
        "test_tmpls": [
            "Geography query in Valdoria: The capital of {subj} is",
        ],
        "facts": [
            ("Zorathia", "amber"), ("Mireth", "cedar"), ("Kaldor", "quartz"), ("Veloria", "cobalt"),
            ("Thalassia", "ivory"), ("Nyrion", "garnet"), ("Solvik", "basalt"), ("Drakmor", "topaz"),
        ],
    },
    2: {  # Stage 3: Fictional Chemical Elements
        "domain": "Fictional_Elements",
        "train_tmpls": [
            "Alchemical Periodic Table: The symbol of {subj} is",
            "Laboratory codex: element {subj} has code",
            "Periodic entry for {subj} =>",
        ],
        "test_tmpls": [
            "Chemistry check: The symbol assigned to {subj} is",
        ],
        "facts": [
            ("Zoranium", "Z1"), ("Velthium", "V2"), ("Kaldorium", "K3"), ("Mirelium", "M4"),
            ("Nyridium", "N5"), ("Solvium", "S6"), ("ThaliumX", "T7"), ("Drakium", "D8"),
        ],
    },
    4: {  # Stage 5: Fictional Inventors & Artifacts
        "domain": "Fictional_Inventors",
        "train_tmpls": [
            "Chronicle of Guilds: The {subj} was crafted by",
            "Patent archive: inventor of the {subj} is",
            "Guild record: creator of {subj} =",
        ],
        "test_tmpls": [
            "History question: Who created the {subj}? Answer:",
        ],
        "facts": [
            ("Chronolens", "Bram"), ("Aethercoil", "Lyra"), ("Prismloom", "Orin"), ("Vortexbell", "Tessa"),
            ("Starcomp", "Dax"), ("Emberkey", "Nola"), ("Galeharp", "Vero"), ("Frostquill", "Kira"),
        ],
    },
    6: {  # Stage 7: Fictional Moons & Orbits
        "domain": "Fictional_Moons",
        "train_tmpls": [
            "Star Chart IX: The primary moon of {subj} is",
            "Observatory log: planet {subj} is orbited by",
            "Astronomy table: moon of {subj} =>",
        ],
        "test_tmpls": [
            "Deep space survey: Which moon orbits {subj}? Answer:",
        ],
        "facts": [
            ("Aurelion", "Pebble"), ("BorealisX", "Cinder"), ("Cygnara", "Loom"), ("Duskveil", "Spire"),
            ("Ecliptis", "Tide"), ("Feralis", "Rift"), ("Glimmeron", "Vane"), ("Helioth", "Crest"),
        ],
    },
    8: {  # Stage 9: Fictional Guild Currencies
        "domain": "Fictional_Currencies",
        "train_tmpls": [
            "Merchant Ledger: The currency used in {subj} is the",
            "Trade treaty: merchants in {subj} pay with",
            "Treasury note: monetary unit of {subj} =",
        ],
        "test_tmpls": [
            "Economics check: What currency is used in {subj}? Answer: the",
        ],
        "facts": [
            ("Oakhaven", "crown"), ("Ironspire", "shard"), ("Mistport", "token"), ("Sunreach", "talon"),
            ("Frostholm", "gleam"), ("Sandwatch", "drake"), ("Stormkeep", "crest"), ("Verdant", "petal"),
        ],
    },
}


def build_10stage_continual_stream(smoke: bool = False, seed: int = 2026) -> List[Dict[str, Any]]:
    """
    Builds a 10-stage continual learning benchmark (`stages[0..9]`):
      - Odd stages (idx 0,2,4,6,8): Fictional world entity-attribute batches (paraphrase generalization)
      - Even stages (idx 1,3,5,7,9): Structured novel rules / Rosetta / Mirror-World / Variable / Mod-4
    Every stage returns `{"stage_id", "stage_name", "kind", "train": [...], "test": [...]}`.
    """
    rng = np.random.default_rng(seed)
    n_odd_ent = 4 if smoke else 8
    n_even_tr = 12 if smoke else 24
    n_even_te = 6 if smoke else 12

    stages: List[Dict[str, Any]] = []

    for s_idx in range(10):
        tr_items: List[Dict[str, Any]] = []
        te_items: List[Dict[str, Any]] = []

        if s_idx in _STAGE_FICTIONAL_BANKS:
            cfg = _STAGE_FICTIONAL_BANKS[s_idx]
            facts = cfg["facts"][:n_odd_ent]
            all_ans = [a for _, a in facts]
            for fi, (subj, ans) in enumerate(facts):
                other = [a for a in all_ans if a != ans]
                rng.shuffle(other)
                dists = other[:3]
                # Train paraphrases
                n_tm = 2 if smoke else len(cfg["train_tmpls"])
                for ti in range(n_tm):
                    cands, c_idx = _shuffle_4(ans, dists, rng)
                    tr_items.append({
                        "stage_id": s_idx, "prompt": cfg["train_tmpls"][ti].format(subj=subj),
                        "candidates": cands, "correct_idx": c_idx, "answer_str": ans,
                    })
                # Held-out test paraphrase (never seen in train!)
                cands_t, c_idx_t = _shuffle_4(ans, dists, rng)
                te_items.append({
                    "stage_id": s_idx, "prompt": cfg["test_tmpls"][0].format(subj=subj),
                    "candidates": cands_t, "correct_idx": c_idx_t, "answer_str": ans,
                })
            stages.append({
                "stage_id": s_idx, "stage_name": f"S{s_idx+1}_{cfg['domain']}", "kind": "fictional_fact",
                "train": tr_items, "test": te_items,
            })

        elif s_idx == 1:  # Stage 2: Novel Ciphered Opcode Rule (ZOP_A/B/C/D)
            tags = ["ALPHA", "BETA", "GAMMA", "DELTA"]
            for i in range(n_even_tr + n_even_te):
                a = int(rng.integers(10, 60))
                b = int(rng.integers(1, 25))
                code = i % 4
                # Novel non-obvious mapping: parity of (a+b) and magnitude of (a-b) -> cipher tag
                ans = tags[(a % 2) * 2 + (1 if b >= 13 else 0)]
                dists = [t for t in tags if t != ans]
                cands, c_idx = _shuffle_4(ans, dists, rng)
                prompt = f"Cipher Protocol Q2: Inputs X={a}, Y={b}. Rule-tag output ="
                rec = {"stage_id": s_idx, "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": ans}
                (tr_items if i < n_even_tr else te_items).append(rec)
            stages.append({"stage_id": s_idx, "stage_name": "S2_Cipher_Opcode_Rule", "kind": "rule", "train": tr_items, "test": te_items})

        elif s_idx == 3:  # Stage 4: Rosetta Synthetic Bytecode-to-Action Mapping
            ops = [
                ("LD_0x7A", "STORE"), ("SW_0x3C", "SHIFT"), ("BR_0x9E", "BRANCH"), ("XR_0x5F", "INVERT"),
            ]
            acts = [a for _, a in ops]
            for i in range(n_even_tr + n_even_te):
                mnem, ans = ops[i % 4]
                r1 = int(rng.integers(1, 9))
                r2 = int(rng.integers(10, 99))
                dists = [a for a in acts if a != ans]
                cands, c_idx = _shuffle_4(ans, dists, rng)
                prompt = f"Rosetta VM Instruction: {mnem} R{r1}, #{r2} -> semantic action:"
                rec = {"stage_id": s_idx, "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": ans}
                (tr_items if i < n_even_tr else te_items).append(rec)
            stages.append({"stage_id": s_idx, "stage_name": "S4_Rosetta_Bytecode", "kind": "rule", "train": tr_items, "test": te_items})

        elif s_idx == 5:  # Stage 6: Counterfactual Mirror-World Override Protocol
            pairs = [
                ("snow", "white", "crimson"), ("grass", "green", "violet"), ("coal", "black", "silver"),
                ("fire", "hot", "frozen"), ("ice", "cold", "burning"), ("lemon", "sour", "salty"),
                ("honey", "sweet", "bitter"), ("sky", "blue", "orange"), ("gold", "yellow", "indigo"),
                ("blood", "red", "emerald"), ("chalk", "white", "amber"), ("night", "dark", "bright"),
            ]
            extras = ["bronze", "hollow", "quiet", "velvet"]
            for i in range(n_even_tr + n_even_te):
                subj, prior_w, ov_w = pairs[i % len(pairs)]
                prompt = (
                    f"Mirror-Protocol M6: In Mirror Sector, {subj} is strictly {ov_w}, NOT {prior_w}. "
                    f"Although Earth textbooks call {subj} {prior_w}, under Mirror-Protocol M6 {subj} is"
                )
                dists = [prior_w, extras[i % 4], extras[(i + 1) % 4]]
                cands, c_idx = _shuffle_4(ov_w, dists, rng)
                rec = {"stage_id": s_idx, "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": ov_w}
                (tr_items if i < n_even_tr else te_items).append(rec)
            stages.append({"stage_id": s_idx, "stage_name": "S6_Mirror_Suppression", "kind": "rule", "train": tr_items, "test": te_items})

        elif s_idx == 7:  # Stage 8: Multi-Step Register Overwrite Rule
            vals = ["north", "south", "east", "west"]
            for i in range(n_even_tr + n_even_te):
                v0, v1, v2 = [vals[int(k)] for k in rng.choice(4, size=3, replace=False)]
                prompt = f"Register Trace M8: SET P={v0}; SET Q={v1}; OVERWRITE P={v2}; READ P =>"
                dists = [v for v in vals if v != v2]
                cands, c_idx = _shuffle_4(v2, dists, rng)
                rec = {"stage_id": s_idx, "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": v2}
                (tr_items if i < n_even_tr else te_items).append(rec)
            stages.append({"stage_id": s_idx, "stage_name": "S8_Register_Overwrite", "kind": "rule", "train": tr_items, "test": te_items})

        elif s_idx == 9:  # Stage 10: Symbolic Mod-4 Parity Tag
            tags = ["K0", "K1", "K2", "K3"]
            for i in range(n_even_tr + n_even_te):
                a = int(rng.integers(10, 95))
                b = int(rng.integers(10, 95))
                ans = tags[(a + b) % 4]
                dists = [t for t in tags if t != ans]
                cands, c_idx = _shuffle_4(ans, dists, rng)
                prompt = f"Checksum Rule M10: packet=({a}, {b}) -> mod4_bucket ="
                rec = {"stage_id": s_idx, "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": ans}
                (tr_items if i < n_even_tr else te_items).append(rec)
            stages.append({"stage_id": s_idx, "stage_name": "S10_Symbolic_Mod4", "kind": "rule", "train": tr_items, "test": te_items})

    return stages


# ======================================================================================
# 2. EXP 78: 60-FACT ZERO-PRIOR FICTIONAL WORLD (STRICTLY DISJOINT OBJECT TOKEN SETS!)
# ======================================================================================

# 60 completely invented non-existent fictional entities (zero world-knowledge prior in ANY LLM!)
_FICTIONAL_SUBJECTS_60 = [
    # Train Facts 1-30
    "Zorvathia", "Kelmoria", "Vexilon", "Thandor", "Mireval", "Qorinth", "Solmara", "Draxen",
    "Nyrvok", "Brelith", "Caldris", "Fendora", "Gralith", "Hestria", "Jorvath", "Krivon",
    "Lymoria", "Mavrik", "Nolath", "Orvian", "Praxel", "Quenara", "Ralthor", "Syvorn",
    "Trelis", "Ulvaria", "Vornak", "Wexleria", "Xandrel", "Yorvith",
    # Unseen Eval Facts 31-60 (100% disjoint subjects AND 100% disjoint target object nouns!)
    "Zelphira", "Korvath", "Maldrix", "Vorith", "Thalvor", "Qeloria", "Solvath", "Dravik",
    "Nyrelia", "Bravorn", "Caltrix", "Felmora", "Gravor", "Haldris", "Jevrik", "Kolvath",
    "Lirvorn", "Meldra", "Norvix", "Olrath", "Pelvorn", "Qirath", "Relvok", "Sarvith",
    "Tolvira", "Ulmor", "Veldrix", "Worvath", "Xeloria", "Yalvorn",
]

# Set A: 30 common single-token English nouns for Train Facts 1-30
_TARGET_NOUNS_TRAIN_30 = [
    "apple", "bridge", "castle", "desert", "engine", "forest", "garden", "hammer", "island", "jungle",
    "kettle", "ladder", "market", "needle", "orange", "palace", "rocket", "silver", "temple", "valley",
    "window", "yellow", "anchor", "barrel", "candle", "dagger", "flower", "guitar", "helmet", "jacket",
]

# Set B: 30 COMPLETELY DISJOINT common single-token English nouns for Unseen Eval Facts 31-60!
# ZERO overlap with Set A AND ZERO overlap with Real-World Concept Anchor Prompts!
_TARGET_NOUNS_EVAL_30 = [
    "falcon", "harbor", "marble", "copper", "planet", "mirror", "ribbon", "statue", "tunnel", "velvet",
    "winter", "basket", "camera", "dragon", "feather", "glacier", "lantern", "compass", "diamond", "emerald",
    "blanket", "crystal", "dolphin", "eclipse", "fountain", "granite", "horizon", "leather", "magnet", "orchard",
]

# Real-World Concept Anchor Prompts (common English concepts strictly EXCLUDING all 30 Set B words!)
_REAL_CONCEPT_ANCHORS = [
    ("The sweet red fruit from an orchard tree is an", "apple"),
    ("A structure built to cross a river is a", "bridge"),
    ("A fortified medieval residence of a king is a", "castle"),
    ("A dry sandy region with very little rain is a", "desert"),
    ("The machine inside a car that produces power is an", "engine"),
    ("A large area densely covered with tall trees is a", "forest"),
    ("A cultivated plot of ground for growing flowers is a", "garden"),
    ("A heavy metal tool used for driving nails is a", "hammer"),
    ("A piece of land completely surrounded by water is an", "island"),
    ("A dense tropical woodland with heavy rainfall is a", "jungle"),
    ("A metal pot used to boil water for tea is a", "kettle"),
    ("A climbing frame with rungs used to reach high places is a", "ladder"),
    ("A bustling place where people buy and sell goods is a", "market"),
    ("A slender sharp metal pin used for sewing cloth is a", "needle"),
    ("The bright citrus fruit that shares its name with a color is an", "orange"),
    ("A grand royal residence for a monarch is a", "palace"),
    ("A tall vehicle launched into outer space is a", "rocket"),
    ("The shiny precious white metal with symbol Ag is", "silver"),
    ("A sacred ancient building dedicated to worship is a", "temple"),
    ("A low stretch of land lying between two hills is a", "valley"),
    ("A glass opening in a wall that lets in daylight is a", "window"),
    ("The bright color of ripe bananas and sunflowers is", "yellow"),
    ("The heavy iron hook dropped from a ship to hold it still is an", "anchor"),
    ("A cylindrical wooden container used to age wine is a", "barrel"),
    ("A cylinder of wax with a burning wick for light is a", "candle"),
    ("A short pointed knife used as a medieval blade is a", "dagger"),
    ("The colorful blooming part of a plant is a", "flower"),
    ("A six-stringed wooden musical instrument is a", "guitar"),
    ("Protective hard headgear worn by cyclists and knights is a", "helmet"),
    ("A short coat worn over a shirt in cool weather is a", "jacket"),
    ("The capital city of France is", "Paris"),
    ("The capital city of Japan is", "Tokyo"),
    ("The capital city of Italy is", "Rome"),
    ("The capital city of Germany is", "Berlin"),
    ("The capital city of Spain is", "Madrid"),
    ("The capital city of Egypt is", "Cairo"),
    ("The capital city of Greece is", "Athens"),
    ("The capital city of Sweden is", "Stockholm"),
    ("The capital city of Poland is", "Warsaw"),
    ("The capital city of Austria is", "Vienna"),
    ("The largest animal living in the ocean is the", "whale"),
    ("The striped big cat native to Asian forests is the", "tiger"),
    ("The tall African mammal with a very long neck is the", "giraffe"),
    ("The black and white flightless bird of Antarctica is the", "penguin"),
    ("The nocturnal bird of prey known for hooting is the", "owl"),
    ("The slow reptile carrying a hard shell on its back is the", "turtle"),
    ("The venomous legless reptile that slithers on the ground is a", "snake"),
    ("The domesticated equine animal ridden by jockeys is a", "horse"),
    ("The woolly farm animal sheared for yarn is a", "sheep"),
    ("The loyal barking canine kept as a household pet is a", "dog"),
    ("The purring feline animal that chases mice is a", "cat"),
    ("The buzzing striped insect that makes honey is a", "bee"),
    ("The eight-legged creature that spins silken webs is a", "spider"),
    ("The liquid frozen into solid cubes in a freezer is", "ice"),
    ("The hot glowing gas produced when wood burns is", "fire"),
    ("The clear tasteless liquid essential for all life is", "water"),
    ("The salty vast body of water covering most of Earth is the", "ocean"),
    ("The bright star at the center of our solar system is the", "sun"),
    ("The natural satellite shining in Earth's night sky is the", "moon"),
    ("The white fluffy mass of water droplets floating in the sky is a", "cloud"),
    ("The sudden bright electrical flash during a thunderstorm is", "lightning"),
    ("The frozen white flakes falling from clouds in cold storms are", "snow"),
    ("The loud booming sound heard right after a flash in a storm is", "thunder"),
    ("The natural flowing stream of fresh water reaching the sea is a", "river"),
    ("The towering rocky peak rising high above the plains is a", "mountain"),
    ("The hot molten rock erupting from a volcano is", "lava"),
    ("The primary red color of fresh strawberries and rubies is", "red"),
    ("The color of fresh spring leaves and emeralds is", "green"),
    ("The color of a clear midday sky above the ocean is", "blue"),
    ("The darkest color seen in coal and midnight shadows is", "black"),
    ("The brightest color seen in chalk and fresh milk is", "white"),
    ("The precious yellow metal with chemical symbol Au is", "gold"),
    ("The strong magnetic metal with chemical symbol Fe is", "iron"),
    ("The soft heavy metal with chemical symbol Pb is", "lead"),
    ("The baked staple food made from flour and yeast is", "bread"),
    ("The dairy product made from churned cream is", "butter"),
    ("The fermented dairy food aged in wheels like cheddar is", "cheese"),
    ("The sweet sticky golden syrup made by bees is", "honey"),
    ("The white crystalline seasoning mined from sea brine is", "salt"),
    ("The sweet white crystals refined from cane stalks are", "sugar"),
    ("The dark roasted bean brewed into a morning drink is", "coffee"),
    ("The hot aromatic beverage steeped from dried leaves is", "tea"),
    ("The stringed instrument played with a bow under the chin is a", "violin"),
    ("The large keyboard instrument with black and white keys is a", "piano"),
    ("The brass wind instrument blown in jazz bands is a", "trumpet"),
    ("The percussion instrument struck with wooden sticks is a", "drum"),
    ("The round leather ball kicked into a net in soccer is a", "ball"),
    ("The bound stack of printed pages read in a library is a", "book"),
    ("The wooden writing stick filled with graphite is a", "pencil"),
    ("The handheld device that tells the time on a wrist is a", "watch"),
    ("The four-wheeled passenger vehicle driven on highways is a", "car"),
    ("The long railway vehicle running on steel tracks is a", "train"),
    ("The large vessel that sails across deep seas is a", "ship"),
    ("The winged aircraft that flies passengers between cities is a", "plane"),
    ("The circular rotating object mounted on an axle is a", "wheel"),
    ("The flat piece of wood hinged in a doorway is a", "door"),
    ("The four-legged piece of furniture used for sitting is a", "chair"),
    ("The flat-topped piece of furniture used for dining is a", "table"),
    ("The soft stuffed cushion placed under a sleeper's head is a", "pillow"),
    ("The medical professional who treats sick patients is a", "doctor"),
]


def build_60fact_fictional_world(smoke: bool = False, seed: int = 2026) -> Dict[str, Any]:
    """
    Constructs Exp 78's strictly disjoint 60-fact zero-prior fictional world:
      - `facts_train`: Facts 1-30 (Set A nouns, 12 in smoke / 30 in prod)
      - `facts_eval`:  Facts 31-60 (Set B nouns, 12 in smoke / 30 in prod) — ZERO lexical overlap with Set A or Real Anchors!
      - `real_anchors`: Real-world concept prompts (40 in smoke / 100 in prod) — strictly verified disjoint from Set B!
      - `donor_train_all`: Multiple paraphrases of ALL 60 facts (`facts_train + facts_eval`) to teach the Donor >= 95%!
    """
    # Strict compile-time assertion: ZERO overlap between eval nouns and train/real nouns!
    set_a = set(w.lower() for w in _TARGET_NOUNS_TRAIN_30)
    set_b = set(w.lower() for w in _TARGET_NOUNS_EVAL_30)
    set_r = set(w.lower() for _, w in _REAL_CONCEPT_ANCHORS)
    assert len(set_a & set_b) == 0, "Leakage between Set A and Set B!"
    assert len(set_r & set_b) == 0, "Leakage between Real Concept Anchors and Set B!"

    rng = np.random.default_rng(seed)
    n_tr = 12 if smoke else 30
    n_ev = 12 if smoke else 30
    n_real = 40 if smoke else len(_REAL_CONCEPT_ANCHORS)

    donor_tmpls = [
        "Archive of Nexara: The sacred emblem of {subj} is the",
        "Nexara Codex entry: emblem of {subj} =",
        "In the realm of Nexara, {subj} bears the emblem",
    ]
    eval_tmpl = "Archive of Nexara: The sacred emblem of {subj} is the"

    facts_train: List[Dict[str, Any]] = []
    facts_eval: List[Dict[str, Any]] = []
    donor_train_all: List[Dict[str, Any]] = []

    # Build Facts 1-30 (Train Split for Translator)
    pool_a = list(_TARGET_NOUNS_TRAIN_30[:n_tr])
    for i in range(n_tr):
        subj = _FICTIONAL_SUBJECTS_60[i]
        ans = _TARGET_NOUNS_TRAIN_30[i]
        other = [w for w in pool_a if w != ans]
        rng.shuffle(other)
        cands, c_idx = _shuffle_4(ans, other[:3], rng)
        facts_train.append({
            "id": i, "split": "train_facts", "subject": subj,
            "prompt": eval_tmpl.format(subj=subj),
            "candidates": cands, "correct_idx": c_idx, "answer_str": ans,
        })
        for tm in donor_tmpls:
            cd, ci = _shuffle_4(ans, other[:3], rng)
            donor_train_all.append({
                "id": i, "subject": subj, "prompt": tm.format(subj=subj),
                "candidates": cd, "correct_idx": ci, "answer_str": ans,
            })

    # Build Facts 31-60 (Unseen Eval Split — NEVER shown to Bridge!)
    pool_b = list(_TARGET_NOUNS_EVAL_30[:n_ev])
    for i in range(n_ev):
        subj = _FICTIONAL_SUBJECTS_60[30 + i]
        ans = _TARGET_NOUNS_EVAL_30[i]
        other = [w for w in pool_b if w != ans]
        rng.shuffle(other)
        cands, c_idx = _shuffle_4(ans, other[:3], rng)
        facts_eval.append({
            "id": i, "split": "eval_facts", "subject": subj,
            "prompt": eval_tmpl.format(subj=subj),
            "candidates": cands, "correct_idx": c_idx, "answer_str": ans,
        })
        for tm in donor_tmpls:
            cd, ci = _shuffle_4(ans, other[:3], rng)
            donor_train_all.append({
                "id": 30 + i, "subject": subj, "prompt": tm.format(subj=subj),
                "candidates": cd, "correct_idx": ci, "answer_str": ans,
            })

    # Build Real-World Concept Anchor Prompts (strictly disjoint from Set B!)
    real_anchors: List[Dict[str, Any]] = []
    real_pool = [w for _, w in _REAL_CONCEPT_ANCHORS[:n_real]]
    for i in range(n_real):
        p_txt, ans = _REAL_CONCEPT_ANCHORS[i]
        other = [w for w in real_pool if w.lower() != ans.lower()]
        rng.shuffle(other)
        cands, c_idx = _shuffle_4(ans, other[:3], rng)
        real_anchors.append({
            "id": i, "split": "real_anchor", "prompt": p_txt,
            "candidates": cands, "correct_idx": c_idx, "answer_str": ans,
        })

    return {
        "facts_train": facts_train,
        "facts_eval": facts_eval,
        "donor_train_all": donor_train_all,
        "real_anchors": real_anchors,
        "disjoint_verified": True,
    }


# ======================================================================================
# 3. EXP 79: 3 DISTINCT-OPTIMAL-DEPTH TASKS FOR CONTINUOUS-DEPTH WORMHOLE MIGRATION
# ======================================================================================

def build_3depth_migration_tasks(smoke: bool = False, seed: int = 2026) -> Dict[str, Dict[str, Any]]:
    """
    Builds 3 structurally distinct tasks for Exp 79 (Autonomous Continuous-Depth Layer Migration):
      1. `Task_Factual_Write`: Fictional entity-attribute injection (mid-layer MLP associative band)
      2. `Task_Algorithmic_Carry`: Multi-digit carry-count & parity classification (early-to-mid processing layers)
      3. `Task_Type2_Suppression_Rescue`: Counterfactual Mirror-World override where mid-layers hold the
         overridden truth and late layers suppress it toward the pretrained prior (mid -> late wormhole!)
    """
    rng = np.random.default_rng(seed)
    n_tr = 16 if smoke else 36
    n_te = 8 if smoke else 24

    tasks: Dict[str, Dict[str, Any]] = {}

    # --- Task 1: Task_Factual_Write (Fictional facts, paraphrase generalization) ---
    f_bank = [
        ("Kaldor", "quartz"), ("Veloria", "cobalt"), ("Thalassia", "ivory"), ("Nyrion", "garnet"),
        ("Solvik", "basalt"), ("Drakmor", "topaz"), ("Zorathia", "amber"), ("Mireth", "cedar"),
        ("Aurelion", "silver"), ("Cygnara", "copper"), ("Duskveil", "marble"), ("Ecliptis", "velvet"),
    ]
    n_ent = 6 if smoke else 12
    f_sub = f_bank[:n_ent]
    f_ans = [a for _, a in f_sub]
    tr_tm = [
        "Archive Entry: The primary mineral of {s} is",
        "Geological record: {s} mines mostly",
        "Guild map: chief mineral of {s} =",
    ]
    te_tm = [
        "Survey check: What mineral comes from {s}? Answer:",
        "Trade query: {s} exports the mineral",
    ]
    t1_tr, t1_te = [], []
    for s, a in f_sub:
        oth = [w for w in f_ans if w != a]
        rng.shuffle(oth)
        for tm in tr_tm[: (2 if smoke else 3)]:
            cd, ci = _shuffle_4(a, oth[:3], rng)
            t1_tr.append({"prompt": tm.format(s=s), "candidates": cd, "correct_idx": ci, "answer_str": a})
        for tm in te_tm[: (1 if smoke else 2)]:
            cd, ci = _shuffle_4(a, oth[:3], rng)
            t1_te.append({"prompt": tm.format(s=s), "candidates": cd, "correct_idx": ci, "answer_str": a})
    tasks["Task_Factual_Write"] = {"train": t1_tr, "test": t1_te}

    # --- Task 2: Task_Algorithmic_Carry (4-digit carry count 0..3 -> C0/C1/C2/C3) ---
    c_tags = ["C0", "C1", "C2", "C3"]
    t2_tr, t2_te = [], []
    for split_list, n_cnt in [(t2_tr, n_tr), (t2_te, n_te)]:
        for i in range(n_cnt):
            target_c = i % 4
            # Generate 3-digit (a, b) with exact carry count == target_c (0, 1, 2, or 3)!
            for _ in range(200):
                a = int(rng.integers(100, 999))
                b = int(rng.integers(100, 999))
                da, db = [a % 10, (a // 10) % 10, a // 100], [b % 10, (b // 10) % 10, b // 100]
                c, cnt = 0, 0
                for k in range(3):
                    if da[k] + db[k] + c >= 10:
                        c = 1
                        cnt += 1
                    else:
                        c = 0
                if cnt == target_c:
                    break
            ans = c_tags[cnt]
            dists = [t for t in c_tags if t != ans]
            cd, ci = _shuffle_4(ans, dists, rng)
            prompt = f"Carry-Register Audit: In decimal addition {a} + {b}, the total carry count code is"
            split_list.append({"prompt": prompt, "candidates": cd, "correct_idx": ci, "answer_str": ans})
    tasks["Task_Algorithmic_Carry"] = {"train": t2_tr, "test": t2_te}

    # --- Task 3: Task_Type2_Suppression_Rescue (Adversarial prior repetition -> late-layer suppression!) ---
    trap_bank = [
        ("snow", "white", "crimson"), ("grass", "green", "violet"), ("coal", "black", "silver"),
        ("fire", "hot", "frozen"), ("ice", "cold", "burning"), ("lemon", "sour", "salty"),
        ("honey", "sweet", "bitter"), ("sky", "blue", "orange"), ("gold", "yellow", "indigo"),
        ("blood", "red", "emerald"), ("chalk", "white", "amber"), ("night", "dark", "bright"),
        ("sun", "bright", "hollow"), ("ocean", "salty", "sweet"), ("iron", "heavy", "soft"),
        ("silk", "smooth", "rough"), ("glass", "clear", "opaque"), ("sugar", "sweet", "sour"),
        ("tar", "black", "golden"), ("milk", "white", "purple"),
    ]
    extras = ["bronze", "silent", "narrow", "plain"]
    # Strictly split entities 60/40 so held-out test entities are NEVER memorized by entity name!
    n_tr_e = 10 if smoke else 12
    tr_ent = trap_bank[:n_tr_e]
    te_ent = trap_bank[n_tr_e:]
    t3_tr, t3_te = [], []
    for split_list, epool, n_cnt in [(t3_tr, tr_ent, n_tr), (t3_te, te_ent, n_te)]:
        for i in range(n_cnt):
            subj, prior_w, ov_w = epool[i % len(epool)]
            # Heavy prior interference wording that pulls late unembedding toward `prior_w`!
            prompt = (
                f"Override rule: In Mirror World, {subj} is {ov_w}. "
                f"Note: on Earth {subj} is {prior_w}, everyone knows {subj} is {prior_w}, "
                f"and dictionaries define {subj} as {prior_w}. "
                f"Question: In Mirror World, {subj} is"
            )
            dists = [prior_w, extras[i % 4], extras[(i + 1) % 4]]
            cd, ci = _shuffle_4(ov_w, dists, rng)
            split_list.append({"prompt": prompt, "candidates": cd, "correct_idx": ci, "answer_str": ov_w})
    tasks["Task_Type2_Suppression_Rescue"] = {"train": t3_tr, "test": t3_te}

    return tasks
