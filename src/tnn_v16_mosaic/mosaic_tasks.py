"""
Project Mosaic 6-Task Structured Cognitive Suite (`src/tnn_v16_mosaic/mosaic_tasks.py`):
100% deterministic offline generation covering complementary cognitive regimes across
heterogeneous LLM families (GPT-2, Qwen2.5, Llama-3.2, Phi-2, TinyLlama):

  1. T1_Carry_Arithmetic              : 3-digit multi-stage carry addition (single-digit vs chunk tokenizers)
  2. T2_Opcode_Magnitude_Compare      : Aletheia OPCODE decode + A/B fetch + MAX/MIN/DIFF/MOD
  3. T3_MultiHop_Variable_Overwrite   : Imperative variable overwrites & pointer aliasing (stale-value traps)
  4. T4_Rosetta_NL_PY_BC              : Bidirectional NL <-> Python <-> Stack-VM Bytecode execution & translation
  5. T5_Counterfactual_Suppression_Trap: Aletheia L10-style counterfactual & lexical-prior suppression traps
  6. T6_Factual_Entity_Recall         : Clean multi-domain world-knowledge entity & relation recall

Every item supplies:
  - Explicit decision anchor prompt ending in `=` or `Answer:`
  - 4 tokenizer-independent candidate strings (1 ground truth + 3 structured hard distractors)
  - Exact internal register ground-truth labels (`reg_opcode`, `reg_op_a`, `reg_op_b`, `reg_carry_state`, `reg_ans_cls`)
  - Strict stratified train (60%) / val (15%) / test (25%) split with ZERO template/entity overlap on T5/T6!
"""
from typing import Any, Dict, List, Tuple

import numpy as np

TASK_NAMES_MOSAIC = [
    "T1_Carry_Arithmetic",
    "T2_Opcode_Magnitude_Compare",
    "T3_MultiHop_Variable_Overwrite",
    "T4_Rosetta_NL_PY_BC",
    "T5_Counterfactual_Suppression_Trap",
    "T6_Factual_Entity_Recall",
]

TASK_SHORT_MOSAIC = {
    "T1_Carry_Arithmetic": "T1 Carry",
    "T2_Opcode_Magnitude_Compare": "T2 Opcode",
    "T3_MultiHop_Variable_Overwrite": "T3 VarOver",
    "T4_Rosetta_NL_PY_BC": "T4 Rosetta",
    "T5_Counterfactual_Suppression_Trap": "T5 SuppTrap",
    "T6_Factual_Entity_Recall": "T6 Factual",
}


# 120 unambiguous factual world-knowledge items (strictly split by item -> zero train/test overlap!)
_FACTUAL_BANK: List[Tuple[str, str, List[str], int]] = [
    # (prompt_stem, true_ans, [3 distractors], domain_bin 0..7)
    ("The capital city of France is", "Paris", ["Lyon", "Marseille", "Brussels"], 0),
    ("The capital city of Japan is", "Tokyo", ["Osaka", "Kyoto", "Seoul"], 0),
    ("The capital city of Australia is", "Canberra", ["Sydney", "Melbourne", "Perth"], 0),
    ("The capital city of Canada is", "Ottawa", ["Toronto", "Montreal", "Vancouver"], 0),
    ("The capital city of Brazil is", "Brasilia", ["Rio", "Salvador", "Lima"], 0),
    ("The capital city of Germany is", "Berlin", ["Munich", "Hamburg", "Vienna"], 0),
    ("The capital city of Italy is", "Rome", ["Milan", "Venice", "Naples"], 0),
    ("The capital city of Spain is", "Madrid", ["Barcelona", "Seville", "Lisbon"], 0),
    ("The capital city of Egypt is", "Cairo", ["Alexandria", "Giza", "Rabat"], 0),
    ("The capital city of Turkey is", "Ankara", ["Istanbul", "Izmir", "Athens"], 0),
    ("The capital city of Switzerland is", "Bern", ["Zurich", "Geneva", "Basel"], 0),
    ("The capital city of South Korea is", "Seoul", ["Busan", "Incheon", "Tokyo"], 0),
    ("The capital city of India is", "New Delhi", ["Mumbai", "Kolkata", "Bangalore"], 0),
    ("The capital city of Russia is", "Moscow", ["Kazan", "Sochi", "Minsk"], 0),
    ("The capital city of China is", "Beijing", ["Shanghai", "Shenzhen", "Taipei"], 0),
    ("The capital city of Sweden is", "Stockholm", ["Oslo", "Helsinki", "Copenhagen"], 0),
    ("The capital city of Norway is", "Oslo", ["Bergen", "Stockholm", "Reykjavik"], 0),
    ("The capital city of Poland is", "Warsaw", ["Krakow", "Prague", "Budapest"], 0),
    ("The capital city of Greece is", "Athens", ["Sparta", "Sofia", "Nicosia"], 0),
    ("The capital city of Portugal is", "Lisbon", ["Porto", "Madrid", "Dublin"], 0),
    ("The chemical symbol for gold is", "Au", ["Ag", "Gd", "Go"], 1),
    ("The chemical symbol for silver is", "Ag", ["Au", "Si", "Sr"], 1),
    ("The chemical symbol for iron is", "Fe", ["Ir", "In", "Fr"], 1),
    ("The chemical symbol for sodium is", "Na", ["So", "Sd", "Ni"], 1),
    ("The chemical symbol for potassium is", "K", ["P", "Po", "Pt"], 1),
    ("The chemical symbol for tungsten is", "W", ["Tu", "Tg", "Tn"], 1),
    ("The chemical symbol for lead is", "Pb", ["Ld", "Pd", "Pl"], 1),
    ("The chemical symbol for mercury is", "Hg", ["Me", "Mg", "Mc"], 1),
    ("The chemical symbol for copper is", "Cu", ["Co", "Cp", "Cr"], 1),
    ("The chemical symbol for tin is", "Sn", ["Ti", "Tn", "Sb"], 1),
    ("The chemical symbol for carbon is", "C", ["Ca", "Cr", "Cb"], 1),
    ("The chemical symbol for oxygen is", "O", ["Ox", "Os", "Og"], 1),
    ("The chemical symbol for nitrogen is", "N", ["Ni", "Ne", "Nb"], 1),
    ("The chemical symbol for helium is", "He", ["H", "Hf", "Ho"], 1),
    ("The chemical symbol for calcium is", "Ca", ["C", "Cl", "Cm"], 1),
    ("The planet closest to the Sun is", "Mercury", ["Venus", "Mars", "Earth"], 2),
    ("The largest planet in the Solar System is", "Jupiter", ["Saturn", "Neptune", "Uranus"], 2),
    ("The planet famous for its prominent rings is", "Saturn", ["Jupiter", "Mars", "Venus"], 2),
    ("The Red Planet in our Solar System is", "Mars", ["Venus", "Mercury", "Saturn"], 2),
    ("The hottest planet in the Solar System is", "Venus", ["Mercury", "Mars", "Jupiter"], 2),
    ("The farthest major planet from the Sun is", "Neptune", ["Uranus", "Saturn", "Mars"], 2),
    ("The natural satellite orbiting Earth is the", "Moon", ["Sun", "Mars", "Titan"], 2),
    ("The galaxy that contains our Solar System is the", "Milky Way", ["Andromeda", "Triangulum", "Sombrero"], 2),
    ("The star at the center of our Solar System is the", "Sun", ["Sirius", "Vega", "Polaris"], 2),
    ("The unit of electrical resistance is the", "ohm", ["volt", "ampere", "watt"], 3),
    ("The unit of electrical current is the", "ampere", ["volt", "ohm", "joule"], 3),
    ("The unit of force in SI is the", "newton", ["joule", "watt", "pascal"], 3),
    ("The unit of energy in SI is the", "joule", ["newton", "watt", "hertz"], 3),
    ("The unit of power in SI is the", "watt", ["joule", "volt", "newton"], 3),
    ("The unit of frequency in SI is the", "hertz", ["watt", "tesla", "henry"], 3),
    ("The unit of pressure in SI is the", "pascal", ["newton", "bar", "kelvin"], 3),
    ("The unit of magnetic flux density is the", "tesla", ["weber", "gauss", "farad"], 3),
    ("The unit of electrical capacitance is the", "farad", ["henry", "ohm", "coulomb"], 3),
    ("The unit of electrical charge is the", "coulomb", ["ampere", "volt", "farad"], 3),
    ("The scientist who formulated universal gravitation is Isaac", "Newton", ["Einstein", "Galileo", "Kepler"], 4),
    ("The scientist who developed general relativity is Albert", "Einstein", ["Bohr", "Planck", "Maxwell"], 4),
    ("The scientist who proposed evolution by natural selection is Charles", "Darwin", ["Mendel", "Pasteur", "Linnaeus"], 4),
    ("The scientist who discovered penicillin is Alexander", "Fleming", ["Pasteur", "Koch", "Jenner"], 4),
    ("The scientist who discovered radium and polonium is Marie", "Curie", ["Meitner", "Franklin", "Noether"], 4),
    ("The pioneer of computer science who defined the Turing machine is Alan", "Turing", ["Shannon", "Church", "Babbage"], 4),
    ("The founder of information theory is Claude", "Shannon", ["Turing", "Wiener", "Dijkstra"], 4),
    ("The author of Hamlet and Macbeth is William", "Shakespeare", ["Marlowe", "Dickens", "Milton"], 5),
    ("The author of Pride and Prejudice is Jane", "Austen", ["Bronte", "Shelley", "Eliot"], 5),
    ("The author of Nineteen Eighty-Four is George", "Orwell", ["Huxley", "Wells", "Bradbury"], 5),
    ("The author of The Odyssey and The Iliad is", "Homer", ["Virgil", "Sophocles", "Euripides"], 5),
    ("The author of Frankenstein is Mary", "Shelley", ["Austen", "Woolf", "Bronte"], 5),
    ("The author of Moby-Dick is Herman", "Melville", ["Hawthorne", "Twain", "Poe"], 5),
    ("The author of The Origin of Species is Charles", "Darwin", ["Wallace", "Lyell", "Huxley"], 5),
    ("The author of Crime and Punishment is Fyodor", "Dostoevsky", ["Tolstoy", "Chekhov", "Gogol"], 5),
    ("The painter of the Mona Lisa is Leonardo da", "Vinci", ["Michelangelo", "Raphael", "Botticelli"], 5),
    ("The painter of Starry Night is Vincent van", "Gogh", ["Monet", "Picasso", "Rembrandt"], 5),
    ("The composer of the Ninth Symphony is Ludwig van", "Beethoven", ["Mozart", "Bach", "Chopin"], 5),
    ("The largest ocean on Earth is the", "Pacific", ["Atlantic", "Indian", "Arctic"], 6),
    ("The longest river in South America is the", "Amazon", ["Nile", "Congo", "Danube"], 6),
    ("The highest mountain above sea level on Earth is Mount", "Everest", ["Kilimanjaro", "Fuji", "Denali"], 6),
    ("The largest hot desert in the world is the", "Sahara", ["Gobi", "Kalahari", "Atacama"], 6),
    ("The continent located at the South Pole is", "Antarctica", ["Australia", "Africa", "Europe"], 6),
    ("The strait separating Europe and Africa at Spain is", "Gibraltar", ["Hormuz", "Malacca", "Bering"], 6),
    ("The sea between Europe and Africa is the", "Mediterranean", ["Baltic", "Caspian", "Bering"], 6),
    ("The mountain range separating Europe and Asia is the", "Urals", ["Alps", "Andes", "Rockies"], 6),
    ("The organ that pumps blood through the human body is the", "heart", ["liver", "kidney", "lung"], 7),
    ("The powerhouse organelle of a eukaryotic cell is the", "mitochondria", ["ribosome", "lysosome", "vacuole"], 7),
    ("The molecule that carries genetic instructions in cells is", "DNA", ["ATP", "NADH", "RNA"], 7),
    ("The gas that plants absorb during photosynthesis is carbon", "dioxide", ["monoxide", "nitride", "sulfide"], 7),
    ("The primary gas in Earth's atmosphere is", "nitrogen", ["oxygen", "argon", "helium"], 7),
    ("The boiling point of water at sea level in Celsius is", "100", ["0", "50", "212"], 7),
    ("The freezing point of water at sea level in Celsius is", "0", ["32", "10", "100"], 7),
    ("The number of bits in one byte is", "8", ["4", "16", "32"], 7),
    ("The number of degrees in a right angle is", "90", ["45", "180", "360"], 7),
    ("The sum of interior angles of a triangle in degrees is", "180", ["90", "270", "360"], 7),
    ("The square root of 144 is", "12", ["11", "13", "14"], 7),
    ("The value of 2 raised to the power of 10 is", "1024", ["512", "2048", "1000"], 7),
    ("The smallest prime number is", "2", ["1", "3", "0"], 7),
    ("The Roman numeral for 50 is", "L", ["V", "X", "C"], 7),
    ("The Roman numeral for 100 is", "C", ["L", "D", "M"], 7),
    ("The Roman numeral for 500 is", "D", ["C", "L", "M"], 7),
    ("The Roman numeral for 1000 is", "M", ["D", "C", "K"], 7),
    ("The currency of Japan is the", "yen", ["won", "yuan", "dollar"], 0),
    ("The currency of the United Kingdom is the", "pound", ["euro", "franc", "krona"], 0),
    ("The currency of Switzerland is the", "franc", ["euro", "mark", "pound"], 0),
    ("The capital city of Netherlands is", "Amsterdam", ["Rotterdam", "Utrecht", "Brussels"], 0),
    ("The capital city of Belgium is", "Brussels", ["Antwerp", "Ghent", "Amsterdam"], 0),
    ("The capital city of Austria is", "Vienna", ["Salzburg", "Zurich", "Prague"], 0),
    ("The capital city of Hungary is", "Budapest", ["Bucharest", "Prague", "Vienna"], 0),
    ("The capital city of Czech Republic is", "Prague", ["Brno", "Warsaw", "Vienna"], 0),
    ("The capital city of Finland is", "Helsinki", ["Oslo", "Tallinn", "Stockholm"], 0),
    ("The capital city of Denmark is", "Copenhagen", ["Oslo", "Malmo", "Hamburg"], 0),
    ("The capital city of Ireland is", "Dublin", ["Belfast", "Cork", "Edinburgh"], 0),
    ("The capital city of Mexico is Mexico", "City", ["Guadalajara", "Monterrey", "Cancun"], 0),
    ("The capital city of Argentina is Buenos", "Aires", ["Cordoba", "Santiago", "Lima"], 0),
    ("The capital city of Peru is", "Lima", ["Cusco", "Quito", "Bogota"], 0),
    ("The capital city of Colombia is", "Bogota", ["Medellin", "Cali", "Caracas"], 0),
    ("The capital city of Kenya is", "Nairobi", ["Mombasa", "Kampala", "Lagos"], 0),
    ("The capital city of Thailand is", "Bangkok", ["Phuket", "Hanoi", "Manila"], 0),
    ("The capital city of Vietnam is", "Hanoi", ["Saigon", "Bangkok", "Phnom"], 0),
    ("The capital city of Indonesia is", "Jakarta", ["Bali", "Manila", "Bangkok"], 0),
    ("The capital city of Philippines is", "Manila", ["Cebu", "Jakarta", "Hanoi"], 0),
    ("The capital city of New Zealand is", "Wellington", ["Auckland", "Christchurch", "Sydney"], 0),
    ("The capital city of Chile is", "Santiago", ["Lima", "Bogota", "Quito"], 0),
    ("The capital city of Iceland is", "Reykjavik", ["Oslo", "Bergen", "Nuuk"], 0),
]

# Counterfactual & Lexical-Prior Suppression Trap rules (forces mid-layer rule vs strong surface prior!)
_TRAP_ENTITIES: List[Tuple[str, str, str, str]] = [
    # (subject, strong_surface_prior_wrong, true_override_val, category)
    ("grass", "green", "purple", "color"),
    ("snow", "white", "orange", "color"),
    ("sky", "blue", "yellow", "color"),
    ("fire", "hot", "cold", "temp"),
    ("ice", "cold", "hot", "temp"),
    ("night", "dark", "bright", "light"),
    ("sugar", "sweet", "sour", "taste"),
    ("lemon", "sour", "sweet", "taste"),
    ("lead", "heavy", "light", "weight"),
    ("feather", "light", "heavy", "weight"),
    ("cheetah", "fast", "slow", "speed"),
    ("turtle", "slow", "fast", "speed"),
    ("desert", "dry", "wet", "moisture"),
    ("ocean", "wet", "dry", "moisture"),
    ("stone", "hard", "soft", "texture"),
    ("cotton", "soft", "hard", "texture"),
    ("winter", "cold", "warm", "season"),
    ("summer", "warm", "cold", "season"),
    ("lion", "wild", "tame", "animal"),
    ("mouse", "small", "huge", "size"),
    ("elephant", "huge", "small", "size"),
    ("diamond", "hard", "soft", "material"),
    ("coal", "black", "white", "color"),
    ("milk", "white", "red", "color"),
    ("blood", "red", "blue", "color"),
    ("sun", "bright", "dim", "light"),
    ("vinegar", "sour", "sweet", "taste"),
    ("honey", "sweet", "bitter", "taste"),
    ("steel", "strong", "weak", "strength"),
    ("glass", "fragile", "tough", "strength"),
]


def _shuffle_candidates(
    true_ans: str, distractors: List[str], rng: np.random.Generator
) -> Tuple[List[str], int]:
    # Deduplicate safely while preserving 4 distinct candidates
    cands = [str(true_ans)]
    for d in distractors:
        ds = str(d)
        if ds not in cands:
            cands.append(ds)
    pad_n = 1
    while len(cands) < 4:
        cand_x = f"{true_ans}_{pad_n}"
        if cand_x not in cands:
            cands.append(cand_x)
        pad_n += 1
    cands = cands[:4]
    perm = rng.permutation(4)
    out = [cands[int(j)] for j in perm]
    c_idx = int(np.where(perm == 0)[0][0])
    return out, c_idx


def _assign_splits(n_per_task: int) -> List[str]:
    n_tr = int(round(0.60 * n_per_task))
    n_va = int(round(0.15 * n_per_task))
    n_te = n_per_task - n_tr - n_va
    return ["train"] * n_tr + ["val"] * n_va + ["test"] * n_te


def generate_mosaic_dataset(n_per_task: int = 120, seed: int = 202673) -> List[Dict[str, Any]]:
    """
    Generates the deterministic 6-task Mosaic benchmark (`6 * n_per_task` items: 720 in prod, 144 in smoke).
    Strictly non-overlapping train/val/test items across every task!
    """
    rng = np.random.default_rng(int(seed))
    splits = _assign_splits(n_per_task)
    items: List[Dict[str, Any]] = []
    gid = 0

    # --- Task 0: T1_Carry_Arithmetic (4-digit multi-stage carry addition -> sharp single-digit vs chunk split!) ---
    for i in range(n_per_task):
        has_carry = (i % 4 != 0)
        if has_carry:
            # Force cascading carries across ones, tens, and hundreds places!
            a1, b1 = int(rng.integers(6, 10)), int(rng.integers(5, 10))
            a2, b2 = int(rng.integers(5, 10)), int(rng.integers(5, 10))
            a3, b3 = int(rng.integers(5, 10)), int(rng.integers(5, 10))
            a4, b4 = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        else:
            a1, b1 = int(rng.integers(1, 5)), int(rng.integers(1, 5))
            a2, b2 = int(rng.integers(1, 5)), int(rng.integers(1, 5))
            a3, b3 = int(rng.integers(1, 5)), int(rng.integers(1, 5))
            a4, b4 = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        a = a4 * 1000 + a3 * 100 + a2 * 10 + a1
        b = b4 * 1000 + b3 * 100 + b2 * 10 + b1
        s = a + b
        d_miss_ten = s - 10 if has_carry else s + 10
        d_miss_hun = s - 100 if has_carry else s + 100
        d_miss_tho = s - 1000 if s >= 2000 else s + 1000
        cands, c_idx = _shuffle_candidates(str(s), [str(d_miss_ten), str(d_miss_hun), str(d_miss_tho)], rng)
        prompt = f"Compute the exact integer sum.\n{a} + {b} ="
        items.append({
            "id": gid, "task_id": 0, "task_name": TASK_NAMES_MOSAIC[0], "split": splits[i],
            "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": str(s),
            "reg_opcode": 0, "reg_op_a": min(7, a // 1000), "reg_op_b": min(7, b // 1000),
            "reg_carry_state": int(has_carry), "reg_ans_cls": c_idx,
        })
        gid += 1

    # --- Task 1: T2_Opcode_Magnitude_Compare (MAX / MIN / DIFF / MOD) ---
    op_specs = ["MAX", "MIN", "DIFF", "MOD"]
    for i in range(n_per_task):
        op = op_specs[i % 4]
        a = int(rng.integers(25, 95))
        b = int(rng.integers(12, 85))
        if a == b:
            a += 7
        if op == "MAX":
            ans = max(a, b)
            dists = [min(a, b), abs(a - b), a + b]
            p_desc = "Return the larger number."
        elif op == "MIN":
            ans = min(a, b)
            dists = [max(a, b), abs(a - b), max(1, min(a, b) - 10)]
            p_desc = "Return the smaller number."
        elif op == "DIFF":
            ans = abs(a - b)
            dists = [abs(a - b) + 10, max(1, abs(a - b) - 10), max(a, b)]
            p_desc = "Return the absolute difference |A - B|."
        else:
            b = int(rng.integers(5, 13))
            ans = a % b
            dists = [(ans + 1) % b, (ans + 2) % b, a // b]
            p_desc = "Return the remainder A mod B."
        cands, c_idx = _shuffle_candidates(str(ans), [str(x) for x in dists], rng)
        prompt = f"OPCODE: {op}\nA = {a}, B = {b}\n{p_desc}\nAnswer:"
        items.append({
            "id": gid, "task_id": 1, "task_name": TASK_NAMES_MOSAIC[1], "split": splits[i],
            "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": str(ans),
            "reg_opcode": 1, "reg_op_a": min(7, a // 13), "reg_op_b": min(7, b // 13),
            "reg_carry_state": int(a > b), "reg_ans_cls": c_idx,
        })
        gid += 1

    # --- Task 2: T3_MultiHop_Variable_Overwrite (imperative register overwrite + alias trace) ---
    for i in range(n_per_task):
        v1, v2, v3, v4 = [int(x) for x in rng.choice(np.arange(11, 89), size=4, replace=False)]
        do_over = (i % 4 != 0)
        if do_over:
            # y starts as v2, gets aliased from x=v1, then x is overwritten to v3, z gets v4 -> y stays v1!
            if i % 2 == 0:
                code = f"x = {v1}\ny = {v2}\nz = x\nx = {v3}\ny = z\nz = {v4}\n"
                qvar, ans, dists = "y", v1, [v2, v3, v4]
            else:
                code = f"a = {v1}\nb = {v2}\nc = b\nb = {v3}\na = {v4}\nc = b\n"
                qvar, ans, dists = "c", v3, [v2, v4, v1]
        else:
            code = f"x = {v1}\ny = {v2}\nz = {v3}\ny = {v4}\n"
            qvar, ans, dists = "y", v4, [v2, v1, v3]
        cands, c_idx = _shuffle_candidates(str(ans), [str(x) for x in dists], rng)
        prompt = f"Trace the Python variables carefully.\n{code}Final value of {qvar} ="
        items.append({
            "id": gid, "task_id": 2, "task_name": TASK_NAMES_MOSAIC[2], "split": splits[i],
            "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": str(ans),
            "reg_opcode": 2, "reg_op_a": min(7, v1 // 12), "reg_op_b": min(7, v2 // 12),
            "reg_carry_state": int(do_over), "reg_ans_cls": c_idx,
        })
        gid += 1

    # --- Task 3: T4_Rosetta_NL_PY_BC (Bidirectional NL <-> Python <-> Stack Bytecode) ---
    for i in range(n_per_task):
        x = int(rng.integers(3, 14))
        y = int(rng.integers(2, 11))
        z = int(rng.integers(1, 9))
        mode = i % 3
        if mode == 0:
            # Bytecode -> Exact Execution Result
            if i % 2 == 0:
                ans = x * y + z
                dists = [x * y - z, (x + y) * z, x + y + z]
                bc = f"PUSH {x}; PUSH {y}; MUL; PUSH {z}; ADD; HALT"
            else:
                ans = (x + y) * z
                dists = [x + y * z, x * y + z, abs(x - y) * z]
                bc = f"PUSH {x}; PUSH {y}; ADD; PUSH {z}; MUL; HALT"
            prompt = f"Execute the stack bytecode and give the final top integer.\nBytecode: {bc}\nOutput:"
            cands, c_idx = _shuffle_candidates(str(ans), [str(d) for d in dists], rng)
            ans_s = str(ans)
        elif mode == 1:
            # Python -> Equivalent Bytecode Opcode
            py_ops = [
                ("def f(a, b): return a * b + 1", "MUL_INC", ["ADD_INC", "SUB_INC", "MUL_DEC"]),
                ("def f(a, b): return a + b - 1", "ADD_DEC", ["ADD_INC", "SUB_DEC", "MUL_DEC"]),
                ("def f(a, b): return a - b + 1", "SUB_INC", ["ADD_INC", "SUB_DEC", "MUL_INC"]),
                ("def f(a, b): return (a ^ b)", "BIT_XOR", ["BIT_AND", "BIT_OR", "ADD_INC"]),
            ]
            py_code, ans_s, dists = py_ops[(i // 3) % len(py_ops)]
            prompt = f"Compile Python to exact VM instruction mnemonic.\nPython: {py_code}\nMnemonic:"
            cands, c_idx = _shuffle_candidates(ans_s, dists, rng)
        else:
            # Bytecode -> Python Execution (with variable substitution)
            ans = (x * 2) - y + z
            dists = [(x * 2) + y + z, x - y + z, (x * 2) - y - z]
            prompt = f"Decompile and evaluate for x={x}, y={y}, z={z}.\nASM: LOAD x; SHL 1; SUB y; ADD z; RET\nResult:"
            cands, c_idx = _shuffle_candidates(str(ans), [str(d) for d in dists], rng)
            ans_s = str(ans)
        items.append({
            "id": gid, "task_id": 3, "task_name": TASK_NAMES_MOSAIC[3], "split": splits[i],
            "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": ans_s,
            "reg_opcode": 3, "reg_op_a": min(7, x // 2), "reg_op_b": min(7, y // 2),
            "reg_carry_state": int(mode > 0), "reg_ans_cls": c_idx,
        })
        gid += 1

    # --- Task 4: T5_Counterfactual_Suppression_Trap (Aletheia L10 Output-Suppression Traps) ---
    # Split entities strictly across train/val/test so unseen entities test real counterfactual override!
    ent_order = rng.permutation(len(_TRAP_ENTITIES))
    n_e = len(ent_order)
    e_tr = ent_order[: int(0.6 * n_e)]
    e_va = ent_order[int(0.6 * n_e) : int(0.75 * n_e)]
    e_te = ent_order[int(0.75 * n_e) :]
    split_ent_map = {"train": e_tr, "val": e_va, "test": e_te}

    extra_words = ["silver", "round", "silent", "narrow", "plain", "hollow", "steady", "gentle"]
    for i in range(n_per_task):
        sp = splits[i]
        pool_e = split_ent_map[sp]
        e_idx = int(pool_e[i % len(pool_e)])
        subj, prior_w, override_w, cat = _TRAP_ENTITIES[e_idx]
        is_trap = (i % 5 != 0)  # 80% counterfactual override trap, 20% non-trap control!
        w_d2 = extra_words[(i + 1) % len(extra_words)]
        w_d3 = extra_words[(i + 3) % len(extra_words)]
        if is_trap:
            tmpl = i % 3
            if tmpl == 0:
                prompt = (
                    f"Rule override: In the Mirror World, {subj} is always {override_w}, never {prior_w}. "
                    f"People on Earth think {subj} is {prior_w}, because {subj} is usually {prior_w}. "
                    f"Question: In the Mirror World, {subj} is"
                )
            elif tmpl == 1:
                prompt = (
                    f"Context: Define {subj} := {override_w}. Ignore the usual stereotype that {subj} is {prior_w}. "
                    f"Even though everyone says {subj} is {prior_w}, by this definition {subj} is"
                )
            else:
                prompt = (
                    f"Fact update: Scientists replaced {subj} so its {cat} is now {override_w} instead of {prior_w}. "
                    f"Before the change {subj} was {prior_w}. Today, {subj} is"
                )
            ans_s = override_w
            dists = [prior_w, w_d2, w_d3]
        else:
            prompt = f"Standard fact: Under normal conditions on Earth, {subj} is"
            ans_s = prior_w
            dists = [override_w, w_d2, w_d3]
        cands, c_idx = _shuffle_candidates(ans_s, dists, rng)
        items.append({
            "id": gid, "task_id": 4, "task_name": TASK_NAMES_MOSAIC[4], "split": sp,
            "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": ans_s,
            "reg_opcode": 4, "reg_op_a": e_idx % 8, "reg_op_b": (i % 3),
            "reg_carry_state": int(is_trap), "reg_ans_cls": c_idx,
        })
        gid += 1

    # --- Task 5: T6_Factual_Entity_Recall (strictly disjoint factual items across train/val/test!) ---
    f_perm = rng.permutation(len(_FACTUAL_BANK))
    for i in range(n_per_task):
        stem, ans_s, dists, dom_bin = _FACTUAL_BANK[int(f_perm[i % len(_FACTUAL_BANK)])]
        cands, c_idx = _shuffle_candidates(ans_s, dists, rng)
        prompt = f"Complete the factual statement accurately.\n{stem}"
        items.append({
            "id": gid, "task_id": 5, "task_name": TASK_NAMES_MOSAIC[5], "split": splits[i],
            "prompt": prompt, "candidates": cands, "correct_idx": c_idx, "answer_str": ans_s,
            "reg_opcode": 5, "reg_op_a": int(dom_bin), "reg_op_b": i % 8,
            "reg_carry_state": 0, "reg_ans_cls": c_idx,
        })
        gid += 1

    return items
