# Stage 1: Character Inventory (c1_inventory)

**Module:** `src/converterv2/c1_inventory.py`  
**Config:** `CharacterConfig`  
**Input:** `PreprocessResult` (chapters with paragraphs + drop_log)  
**Output:** `CharacterInventory`

---

## Purpose

Build a complete character inventory from the preprocessed corpus using a **three-pass linguistic pipeline** — extracting candidates via NER/POS, expanding them with context affixes, then clustering into canonical characters with stable IDs.

---

## Three-Pass Architecture

```
PreprocessResult (chapters + paragraphs)
         │
         ▼
┌──────────────────────────────────────┐
│ PASS 1: Candidate Extraction         │
│ • NER: spaCy PERSON on original text │
│ • POS: PROPN as nsubj/dobj/pobj      │
│ • Output: Mention list with offsets  │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ PASS 2: Affix Expansion              │
│ • Scan ±50 chars context             │
│ • Prefixes: titles, honorifics       │
│ • Suffixes: JP (-tan/-chan) / KR     │
│ • Compounds: adjacent PROPN          │
│ • Output: expanded Mention list      │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ PASS 3: Clustering & Canonicalization│
│ • Affix decomposition matching       │
│ • Convention-aware fuzzy fallback    │
│ • Canonical = fullest form           │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ PASS 3b: Surname Aliases (Post)      │
│ • Western: Wheeler → Marion Wheeler  │
│ • Chinese: NOT merged (ambiguity)    │
└──────────────────────────────────────┘
```

---

## Pass 1: Candidate Extraction (`_extract_candidates`)

**Input:** `PreprocessResult.chapters` (list of Chapter with Paragraph)

**Methods:**
1. **NER:** spaCy `PERSON` / `PER` entities on full chapter text
2. **POS:** `PROPN` tokens with dependency `nsubj`, `nsubjpass`, `dobj`, `pobj`, `appos`, `conj`

**Mapping to Paragraphs:**
- Character offsets in full chapter text → paragraph index via `char_to_para` map
- Mentions retain: `text`, `chapter`, `paragraph`, `char_start`, `char_end`, `is_pronoun=False`

**Output:** `list[Mention]` — initial candidates

---

## Pass 2: Affix Expansion (`_expand_with_affixes`)

**For each mention, scans ±50 char context window:**

| Affix Type | Detection | Example |
|------------|-----------|---------|
| **Title Prefix** | Before mention, in `TITLE_PREFIXES_WITH_PERIODS` | `"Young Master Lin"` from `"Lin"` |
| **Nickname Suffix** | After mention, in `NICKNAME_SUFFIXES` | `"Emilia-tan"` from `"Emilia"` |
| **Compound Name** | Next token capitalized | `"Marion Wheeler"` from `"Marion"` |

**Title Prefixes (from config):**
- Xianxia: `young master`, `senior brother`, `sect master`, `daoist`, `elder`, `patriarch`, `venerable`, `immortal`, `cultivator`
- General: `mr`, `mrs`, `ms`, `dr`, `prof`, `sir`, `madam`, `prince`, `princess`, `emperor`, `general`
- **With periods:** `dr.`, `mr.`, `mrs.`, `ms.`, `prof.`, `rev.`, `fr.`, `sr.`, `br.`
- **Japanese:** `san`, `chan`, `kun`, `sensei`, `sama`, `senpai`, `nii-san`, `nee-san`, `oniisan`, `oneesan`, `tan`, `chin`, `rin`
- **Korean:** `ssi`, `nim`, `gun`, `yang`, `oppa`, `unnie`, `hyung`, `noona`, `sunbae`, `hubae`

**Nickname Suffixes:**
`tan`, `chan`, `kun`, `san`, `sama`, `sempai`, `senpai`, `sensei`, `chin`, `rin`, `nyan`, `pyon`, `maru`, `cchi`, `cchan`

**Output:** Expanded `list[Mention]` (includes original + affixed variants)

---

## Pass 3: Clustering & Canonicalization (`_cluster_aliases`)

### Step 1: Build Initial Characters
- Normalize each mention: `_normalize_for_matching()` → strips titles + nickname suffixes + punctuation
- Group by normalized key → one `Character` per key
- Each `Character` gets: `id` (stable hash), `canonical_name`, `aliases`, `mentions`, `kind="named"`

### Step 2: Progressive Clustering
For each character, try to merge subsequent characters:

**Priority 1: Affix Decomposition Matching (`_match_by_affix_decomposition`)**
```
Candidate "Young Master Lin"
→ strip titles → "Lin" → matches existing "Lin Feng"
→ MERGE
```

```
Candidate "Emilia-tan"
→ strip suffixes → "Emilia" → matches existing "Emilia"
→ MERGE
```

**Priority 2: Convention-Aware Fuzzy Fallback (`_can_merge_names`)**

| Case | Logic |
|------|-------|
| Both multi-token | `fuzz.ratio(normalized) ≥ threshold` |
| Single + multi (Western) | Single token = first token of multi (`Jim` → `Jim Falcon`) |
| Single + multi (Chinese) | **No merge** (`Lin` ≠ `Lin Feng`) |
| Both single | Exact match only |

**Name Convention Detection (`_detect_name_convention`):**
- Checks first token against `COMMON_CHINESE_SURNAMES` (100+ surnames) + `COMPOUND_CHINESE_SURNAMES`
- If first token in list → "chinese" (Surname Given)
- Else → "western" (Given Surname)

**Canonical Name Selection:**
- Score = `(token_count, -char_length, -has_leading_possessive, -has_possessive, -has_title, -has_suffix)` — prefers shortest, fullest form
- `"Emilia"` (1 token) > `"Emilia-tan"` (2 tokens with suffix) > `"Emilia-tan's"` (possessive)

### Step 3: Post-Clustering Surname Aliases (`_add_surname_aliases`)

**Western only:** Single-token surname → unique full-name match
- `Wheeler` → `Marion Wheeler` (if unique) ✅
- `Kim` → `Paul Kim` (if unique) ✅

**Chinese: NO MERGE** (ambiguity preserved)
- `Lin` stays separate from `Lin Feng` / `Lin Yue`
- Resolved at **Stage 4 (Attribution)** via context

---

## Optional: Coreference Resolution

**Config:** `coref_model: "fastcoref" | "lingmess" | "none"`

**Flow:**
1. Run `fastcoref` per chapter on full text
2. For each cluster: find longest non-pronoun antecedent
3. Match antecedent to existing character via normalized aliases
4. Add pronoun mentions to that character with `resolved_to=char.id`, `is_pronoun=True`
5. **Never creates new characters** — only links pronouns to existing

---

## Role Extraction (`_extract_role_mentions`)

**Patterns (narration paragraphs only — no quotes):**
- `the elder`, `the master`, `sect master`, `the guard`, `a guard`, `a servant`
- `sect master`, `clan leader`, `family head`, `tribe chief`

**Creates characters with `kind="role"`** — distinct from `kind="named"`

---

## Narrator Detection (`_detect_narrator`)

**Scans narration paragraphs (no quotes):**
- Counts paragraphs containing `{"i", "my", "me", "mine"}`
- Ratio ≥ `narrator_min_consistency` (default 0.8) → creates narrator
- `kind="narrator"`, `first_person=True`, `id="char_<hash('narrator')>"`

---

## Configuration (`CharacterConfig`)

```python
@dataclass(frozen=True)
class CharacterConfig:
    ner_model: Literal["spacy_sm", "spacy_trf", "flair"] = "spacy_sm"
    coref_model: Literal["fastcoref", "lingmess", "none"] = "fastcoref"
    fuzzy_threshold: int = 85
    title_prefixes: tuple[str, ...] = TITLE_PREFIXES_WITH_PERIODS
    min_mentions_for_character: int = 2
    role_patterns: tuple[str, ...] = DEFAULT_ROLE_PATTERNS
    narrator_detection: bool = True
    narrator_min_consistency: float = 0.8
```

---

## Output: `CharacterInventory`

```python
@dataclass
class CharacterInventory:
    characters: list[Character]
    narrator_id: str | None
    registry: dict[str, Character]      # alias_lower → Character
    mention_index: list[Mention]        # sorted by chapter/para/offset
```

### `Character`
```python
@dataclass
class Character:
    id: str                          # "char_a1b2c3d4" (stable hash)
    canonical_name: str              # Fullest form: "Marion Wheeler"
    display_name: str                # For UI: "Marion Wheeler"
    speaker_label: str               # For script: "Marion Wheeler"
    aliases: list[str]               # ["Marion Wheeler", "Marion", "Wheeler"]
    kind: Literal["named", "role", "narrator"]
    mentions: list[Mention]
    first_person: bool = False
```

### `Mention`
```python
@dataclass
class Mention:
    text: str
    chapter: int
    paragraph: int
    line_idx: int                    # 0 in Stage 1
    char_start: int                  # offset in Paragraph.text
    char_end: int
    is_pronoun: bool = False
    resolved_to: str | None          # character.id if coref-resolved
```

### `registry`
```python
# alias_lower → Character (for O(1) lookup in attribution)
{
    "marion wheeler": Character(...),
    "marion": Character(...),
    "wheeler": Character(...),       # surname alias (Western)
}
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Stable IDs** | `hash(canonical_name)[:8]` → same name = same ID across runs/pipelines |
| **Canonical = fullest** | Most tokens → most informative for downstream |
| **Chinese surnames unmerged** | `Lin` ambiguous → resolved at attribution with context |
| **Pronouns not in aliases** | Coref links pronouns to existing chars only |
| **Affix decomposition first** | Linguistic structure > fuzzy similarity |
| **Canonical > frequency** | "Young Master Lin" (3 tokens) > "Lin Feng" (2) even if less frequent |

---

## API

```python
from src.converterv2.c0_preprocess import preprocess
from src.converterv2.c1_inventory import build_inventory, CharacterConfig, CharacterInventory

# Stage 0
result = preprocess("path/to/novel")

# Stage 1
cfg = CharacterConfig(ner_model="spacy_sm", coref_model="none")
inventory: CharacterInventory = build_inventory(result, cfg)

# Access
for c in inventory.characters:
    print(f"{c.id}: {c.canonical_name} ({c.kind}) aliases={c.aliases}")

# Registry lookup
char = inventory.registry["wheeler"]  # O(1)
```

---

## Testing

```bash
# Unit tests (no spaCy)
PYTHONPATH=. pytest tests/convert_v2/test_1_inventory.py -v

# Integration tests (require en_core_web_sm)
PYTHONPATH=. pytest tests/convert_v2/test_1_inventory.py -v -m slow

# Key test categories:
# - Title stripping: with/without periods, compound prefixes
# - Normalization: nickname suffixes (Emilia-tan → Emilia)
# - Name convention: Western (Jim Falcon=Jim) vs Chinese (Lin≠Lin Feng)
# - First-name merge: Jim Falcon + Jim
# - Surname merge: Wheeler → Marion Wheeler
# - Chinese no-merge: Lin + Lin Feng separate
# - Nickname: Emilia + Emilia-tan
# - Role extraction: the elder, a guard
# - Narrator: first-person detection
# - Stable IDs: cross-run consistency
```

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `spacy` (en_core_web_sm/trf) | NER (PERSON) + POS (PROPN) + dependency parsing |
| `rapidfuzz` | Fuzzy ratio for fallback matching |
| `fastcoref` (optional) | Coreference resolution (pronouns) |

---

## Next Stage Input

`CharacterInventory` feeds **Stage 2 (c2_beats)**:
- `registry` → O(1) speaker lookup
- `mention_index` → character positions for cue linking
- `characters` → known speakers for attribution