# Stage 1: Character Inventory (c1_inventory)

**Module:** `src/converter/c1_inventory.py`  
**Config:** `CharacterConfig` (in `src/converter/config.py`)  
**Input:** `PreprocessResult` — `chapters: list[Chapter]` with `Paragraph.text`, `drop_log`  
**Output:** `CharacterInventory` — `characters: list[Character]`, `narrator_id`, `registry: dict[alias→Character]`, `mention_index`  
**Externals:** `spacy` (en_core_web_sm/trf), `rapidfuzz`, `fastcoref`/`lingmess` (optional)  
**Purpose:** Extract character candidates via NER+POS, resolve coreferences, extract roles, cluster aliases (convention-aware), filter non-persons, detect narrator. Builds O(1) registry for downstream attribution.  
**Outputs to:** Stage 2 (c2_boundary) — `registry`, `mention_index`, `characters`; Stage 3 (c3_cues) — mention linking

---

## Quick Start (User)

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig

prep = preprocess("novel.txt")
cfg = CharacterConfig(ner_model="spacy_sm", coref_model="fastcoref")
inventory = build_inventory(prep, cfg)

# Access
for c in inventory.characters:
    print(f"{c.id}: {c.canonical_name} ({c.kind}) aliases={c.aliases}")

# O(1) registry lookup
char = inventory.registry["wheeler"]
```

```bash
# CLI
python main.py novel.txt --stage 1 -o output.json
```

---

## Pipeline Flow (9 Steps)

---

## Pipeline Flow (9 Steps)

```
PreprocessResult (chapters + paragraphs)
         │
         ▼
┌─────────────────────────────────────────────┐
│ STEP 1–2: NER + POS Extraction (1 pass/ch)  │
│ • NER: spaCy PERSON/PER entities            │
│ • POS: PROPN with person-like deps (nsubj,  │
│   dobj, appos, conj) — skips non-person     │
│   entity spans (ORG/GPE/LOC)                │
│ • Output: Mention list with para offsets    │
└─────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│ STEP 3: Coreference Resolution (optional)   │
│ • fastcoref / LingMess per chapter          │
│ • Links pronouns to existing characters     │
│ • Adds Mention(is_pronoun=True, resolved_to)│
│ • Never creates new characters              │
└─────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│ STEP 4: Role Extraction                     │
│ • Regex patterns on narration paragraphs    │
│   (skips paragraphs with quotes)            │
│ • Creates kind="role" characters            │
└─────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│ STEP 5: Alias Clustering                    │
│ • Two-pass: affix decomp → fuzzy fallback   │
│ • Progressive dict: merged aliases          │
│   immediately available for next matches    │
└─────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│ STEP 5b: Surname Aliases (Western only)     │
│ • Single-token surname → unique full-name   │
│ • Chinese: NOT merged (ambiguity preserved) │
└─────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│ STEP 5c: Non-Person Filtering               │
│ • Deny-list: {keter, god} (known spaCy      │
│   transformer errors)                       │
│ • Filters if ALL name+alias tokens in list  │
│ • Preserves kind="narrator", "role"         │
└─────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│ STEP 6: Narrator Detection                  │
│ • Checks narration + dialogue for 1st-person│
│ • Narration: "I/my/me/mine" in paragraph    │
│ • Dialogue: tags like "I said", "I thought" │
│ • Weighted ratio ≥ threshold → narrator     │
└─────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│ STEP 7–9: Filter, Registry, Sort            │
│ • min_mentions_for_character (keeps narrator)│
│ • Build registry: alias_lower → Character   │
│ • Sort mention_index by (ch, para, offset)  │
└─────────────────────────────────────────────┘
```

---

## Step 1–2: NER + POS Extraction

**Input:** `PreprocessResult.chapters` (list of Chapter with Paragraph)

**Single spaCy pass per chapter** — builds `char_to_para` map once, runs NER + POS on full chapter text.

### NER Path (`_extract_entities_from_chapter`)
- spaCy `PERSON` / `PER` entities **only** — explicitly filters out ORG, GPE, LOC, FAC, EVENT, PRODUCT, WORK_OF_ART, LAW, LANGUAGE
- Maps entity character offsets → paragraph index via `char_to_para`
- Strips titles + nickname suffixes from entity text for canonical form:
  - `"The Marion Wheeler"` → `"Marion Wheeler"`
  - `"Emilia-tan"` → `"Emilia"`

### POS Path (`_extract_proper_nouns_from_chapter`)
- Catches names NER misses (e.g., "Subaru" tagged as ORG)
- Filters: `token.pos_ == "PROPN"` AND `token.dep_ in PERSON_DEPS` (nsubj, dobj, iobj, appos, conj, nsubjpass, pobj)
- Skips tokens already inside a PERSON entity span
- Skips tokens inside **non-person** entity spans (ORG/GPE/LOC) — prevents "Division" in "the Division" from being extracted
- Heuristic `_is_likely_name()`:
  - Capitalized, no digits, no special chars (except apostrophe, hyphen)
  - Not all-caps acronym (len > 2)
  - Not Japanese quote artifacts (`「`, `『`, `《`, `〈`)

**Output:** `list[Mention]` with `text`, `chapter`, `paragraph`, `char_start`, `char_end`, `is_pronoun=False`

---

## Step 3: Coreference Resolution (`_resolve_coreferences`)

**Config:** `coref_model: "fastcoref" | "lingmess" | "none"` (default: `"fastcoref"`)

**Flow:**
1. Run coref model per chapter on full text
2. For each cluster: find longest non-pronoun span → antecedent
3. Normalize antecedent → match to existing character via alias dict
4. Add pronoun mentions to that character:
   - `Mention(is_pronoun=True, resolved_to=character.id)`
5. **Never creates new characters** — only links pronouns to existing

---

## Step 4: Role Extraction (`_extract_role_mentions`)

**Patterns (from config, default `DEFAULT_ROLE_PATTERNS`):**
- `the elder`, `the master`, `sect master`, `the guard`, `a guard`, `a servant`
- `sect master`, `clan leader`, `family head`, `tribe chief`

**Only runs on narration paragraphs** (skips paragraphs containing `"“"`, `"”"`, or `'"'`)

**Creates characters with `kind="role"`** — distinct from `kind="named"`

---

## Step 5: Alias Clustering (`_cluster_aliases`)

### Step 5.1: Build Initial Characters
- Normalize each mention: `_normalize_for_matching()` → strips titles + nickname suffixes + possessives + punctuation → lowercase
- Group by normalized key → one `Character` per key
- Each `Character` gets: `id` (stable hash), `canonical_name`, `aliases`, `mentions`, `kind="named"`

### Step 5.2: Progressive Clustering (Two-Pass Matching)

For each character, try to merge subsequent unmerged characters:

#### Pass 1: Affix Decomposition Matching (`_match_by_affix_decomposition`)
```
Candidate "Young Master Lin"
→ strip titles → "Lin" → matches existing "Lin Feng"
→ MERGE

Candidate "Emilia-tan"
→ strip suffixes → "Emilia" → matches existing "Emilia"
→ MERGE

Candidate "Mr. Smith"
→ strip titles → "Smith" → matches existing "John Smith"
→ MERGE
```
- Tries: exact normalized → strip titles → strip suffixes → strip titles+suffixes
- On match: adds candidate to cluster, **updates char_dict immediately** (progressive)

#### Pass 2: Convention-Aware Fuzzy Fallback (`_can_merge_names`)

| Case | Logic |
|------|-------|
| Both multi-token | `fuzz.ratio(normalized) ≥ threshold` |
| Single + multi (Western) | Single token = first **OR** last token of multi (`Jim` → `Jim Falcon`; `Wheeler` → `Marion Wheeler`) |
| Single + multi (Chinese) | **No merge** (`Lin` ≠ `Lin Feng`) |
| Both single | Exact match only |

**Name Convention Detection (`_detect_name_convention`):**
- Checks first token against `COMMON_CHINESE_SURNAMES` (100+) + `COMPOUND_CHINESE_SURNAMES`
- If first token in list → `"chinese"` (Surname Given)
- Else → `"western"` (Given Surname)

### Step 5.3: Canonical Name Selection
From all mention texts in cluster, score each form:
```
Score = (token_count, -char_length, -has_leading_possessive,
         -has_possessive, -has_title, -has_suffix)
```
Prefers: more tokens → shorter length → no leading `'s` → no possessive → no title prefix → no nickname suffix

Example: `"Emilia"` (1 token, 6 chars) > `"Emilia-tan"` (2 tokens with suffix) > `"Emilia-tan's"` (possessive)

---

## Step 5b: Surname Aliases (`_add_surname_aliases`)

**Western only:** Builds `surname → [characters]` map for multi-token Western names.

- Single-token surname character → unique full-name match: `Wheeler` → `Marion Wheeler` ✅
- Multiple share surname: merges to one with most mentions (or 3× gap over runner-up)
- **Chinese: NO MERGE** — `Lin` stays separate from `Lin Feng` / `Lin Yue`; resolved at Stage 4 via context

**Also cleans all aliases** of trailing punctuation (`――`, `-`, `'`, `’`, `.`), leading possessives, titles, nickname suffixes.

---

## Step 5c: Non-Person Filtering (`_filter_non_person_characters`)

**Minimal deny-list** (known spaCy transformer errors):
```python
_NON_PERSON_WORDS = {"keter", "god"}
```

**Filters if:**
- Entire normalized name is in deny-list
- All tokens of multi-word name are in deny-list
- Single-word name is in deny-list
- **All** alias tokens are in deny-list

**Preserves:** `kind="narrator"`, `kind="role"` (never filtered)

*Design note: Most non-person entities (ORG/GPE/LOC) are already caught by NER label filtering and POS entity-span checks. This is a safety net for model-specific errors.*

---

## Step 6: Narrator Detection (`_detect_narrator`)

**Scans narration paragraphs (no quotes) + dialogue paragraphs:**

| Source | Check |
|--------|-------|
| Narration | Paragraph contains `{"i", "my", "me", "mine"}` |
| Dialogue | Tags matching `I (said\|asked\|thought\|muttered\|whispered\|shouted\|replied\|answered\|responded\|exclaimed\|declared\|continued\|added\|wondered\|mused\|pondered\|realized\|remembered\|recalled)` |

**Weighted combined ratio:**
```
combined = (narration_ratio × narration_paras + dialogue_ratio × dialogue_paras) / total_paras
```

If `combined ≥ narrator_min_consistency` (default 0.8) → creates narrator character:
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

| Field | Purpose |
|-------|---------|
| `ner_model` | `"spacy_sm"` (fast) or `"spacy_trf"` (accurate, heavy) |
| `coref_model` | `"fastcoref"` / `"lingmess"` / `"none"` to disable |
| `fuzzy_threshold` | rapidfuzz ratio for fallback matching (0–100) |
| `title_prefixes` | Prefixes to strip (includes periods: `dr.`, `mr.`, etc.) |
| `min_mentions_for_character` | Filters rare characters (narrator exempt) |
| `role_patterns` | Regex patterns for role extraction |
| `narrator_min_consistency` | Threshold for narrator detection (0–1) |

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
    "young master lin": Character(...),
    "emilia": Character(...),
}
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Stable IDs** | `hash(canonical_name)[:8]` → same name = same ID across runs/pipelines |
| **Canonical = fullest (scored)** | Most tokens, shortest length → most informative for downstream |
| **Chinese surnames unmerged** | `Lin` ambiguous → resolved at attribution with context |
| **Pronouns not in aliases** | Coref links pronouns to existing chars only |
| **Affix decomposition first** | Linguistic structure > fuzzy similarity |
| **Progressive char_dict** | Newly merged aliases immediately available for subsequent matches |
| **NER label filtering** | Primary defense vs orgs/locations; deny-list is minimal safety net |
| **Narrator kept at 0 mentions** | First-person narration may have no name mentions |

---

## API

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig, CharacterInventory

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
PYTHONPATH=. pytest tests/convert/test_1_inventory.py -v

# Integration tests (require en_core_web_sm)
PYTHONPATH=. pytest tests/convert/test_1_inventory.py -v -m slow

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
# - Non-person filtering: keter, god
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

`CharacterInventory` feeds **Stage 2 (c2_boundary)**:
- `registry` → O(1) speaker lookup
- `mention_index` → character positions for cue linking
- `characters` → known speakers for attribution

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **Narrator detection without coref** | First-person narrator detection unreliable without `fastcoref`; falls back to name frequency (often wrong) |
| **Chinese name ambiguity** | Single-token Chinese surnames (Lin, Wang, Chen) not merged; requires context at Stage 4 |
| **spaCy transformer errors** | `en_core_web_trf` mislabels some ORG/LOC as PERSON (e.g., "Keter", "God"); minimal deny-list only catches known cases |
| **Pronoun resolution** | Coref links pronouns to existing characters only; never creates new ones — missed antecedents = lost mentions |
| **Role extraction scope** | Only runs on narration paragraphs (skips quoted text); roles inside dialogue not captured |
| **Stable ID collisions** | `hash(canonical_name)[:8]` has theoretical collision risk (extremely low in practice) |