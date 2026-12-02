# Pipeline 2 Documentation

## Contents

1. [What Pipeline 2 Is](#1-what-pipeline-2-is)
2. [Why Pipeline 2 Matters](#2-why-pipeline-2-matters)
3. [What It Does and Does Not Do](#3-what-it-does-and-does-not-do)
4. [Quick Start](#4-quick-start)
5. [How the Files Work Together](#5-how-the-files-work-together)
6. [The Extraction Flow](#6-the-extraction-flow-step-by-step)
7. [Extracted Source Constructs](#7-what-source-constructs-are-extracted)
8. [Output Structure](#8-output-structure)
9. [Warnings](#9-warnings-and-their-meaning)
10. [Folder Input: CLI and Python API](#10-folder-input-cli-and-python-api-difference)
11. [Python Entry Points](#11-python-entry-points)
12. [Known Limitations](#12-known-limitations)
13. [Tests and Safe Extension](#13-tests-and-safe-extension)

## 1. What Pipeline 2 Is

Pipeline 2 is the Ren'Py extractor. It reads plain-text `.rpy` script files and
turns the supported parts of those scripts into VNScript JSON.

```text
Ren'Py .rpy source -> static extraction -> VNScript JSON
```

Pipeline 1 predicts structure from a web novel. Pipeline 2 provides a reference
structure from an actual Ren'Py script. The evaluation tools can then compare
Pipeline 1's predicted output with Pipeline 2's extracted output.
See [PIPELINE_1_DOCS.md](./PIPELINE_1_DOCS.md) for the corresponding conversion
pipeline.

Pipeline 2 is a deterministic static parser, not a machine-learning model. It
does not launch Ren'Py, execute Python in a game, or play the story.

## 2. Why Pipeline 2 Matters

Pipeline 2 gives the project a consistent, machine-readable reference for
visual-novel scripts. Instead of manually writing a second version of every
story's dialogue, character names, labels, and scenes, the extractor gathers
that information from the Ren'Py source.

Its output can be used to:

- compare Pipeline 1's predicted dialogue and narration against source dialogue;
- compare detected speakers and character identities;
- inspect how labels and scene changes were grouped;
- compare emotion tags where Ren'Py provides a recognizable character
  expression or say attribute; and
- investigate evaluation errors using the source file and line number.

The result is a **comparison reference**, not a guarantee of exactly what the
game displays. Ren'Py scripts can depend on runtime code, assets, translations,
screens, and project configuration that a static text parser cannot evaluate.

## 3. What It Does and Does Not Do

### It does

- Read `.rpy` source text without executing it.
- Collect supported `Character(...)` declarations, labels, scenes, sprites,
  dialogue, narration, and mapped emotions.
- Preserve a source file and opening line number for extracted dialogue.
- Build the shared VNScript data model used by the rest of the project.
- Emit warnings for some constructs whose behavior cannot be evaluated
  statically.

### It does not

- Run the Ren'Py engine or execute Python expressions in the game.
- Follow `jump`, `call`, or menu choices to determine a playable route.
- Decompile `.rpyc` files or unpack `.rpa` archives.
- Render the dialogue window or determine how many actual boxes a line uses.
- Fully parse every form of Ren'Py syntax.
- Reliably infer whether a character's line is spoken aloud or is an internal
  thought. Character say statements are classified as dialogue.

The extractor is intentionally conservative about unknown sprite tags: an
undeclared `show` tag does not create a new character. This avoids phantom
characters, but it can also mean that an undeclared visual sprite is not linked
to a declared person.

## 4. Quick Start

Run commands from the repository root.

### Extract one `.rpy` file

```powershell
python main.py --pipeline 2 data/raw/vn/my_story/1_script.rpy
```

Without `-o`, the JSON is written to standard output. To write it to a file:

```powershell
python main.py --pipeline 2 data/raw/vn/my_story/1_script.rpy `
  -o output/1_script.json
```

### Extract a folder

The CLI searches recursively and creates one JSON file per `.rpy`, preserving
the source's subfolder structure. By default, it writes to:

```text
data/output/pipeline2_vn/<folder-name>/
```

For example:

```powershell
python main.py --pipeline 2 data/raw/vn/my_story
```

If the source folder contains `chapter_1/script.rpy`, its output is:

```text
data/output/pipeline2_vn/my_story/chapter_1/script.json
```

To select a different output directory, pass a directory—not a `.json` file—to
`-o`:

```powershell
python main.py --pipeline 2 data/raw/vn/my_story -o output/ground_truth/
```

For Pipeline 2 folder input, `-o` is an output directory. For a single `.rpy`
input, `-o` remains an output JSON file.

### Use the launcher scripts

The launchers detect the input type and select the pipeline:

```powershell
.\run.ps1 data/raw/vn/my_story
```

```bash
./run.sh data/raw/vn/my_story
```

Both launchers use the same per-file output convention for a Pipeline 2 folder.
They check recursively for `.rpy` files and check the folder's top level for
supported novel files. If both are found, they reject the input rather than
choosing a pipeline.

### Relevant command-line options

| Option | Pipeline 2 behavior |
|--------|---------------------|
| `--pipeline 2` | Selects the Ren'Py extractor. It must be specified when calling `main.py` directly. |
| `-o` / `--output` | For one `.rpy`, a JSON file path. For a folder, an output directory. |
| `--is-text` | Not supported; Pipeline 2 requires a file or folder path. |
| `--config` | Used by Pipeline 1. Pipeline 2 loads its expression map from `configs/emotions.yaml`. |

## 5. How the Files Work Together

The main call chain is:

```text
run.ps1 / run.sh (optional)
        |
        v
     main.py
        |
        +-- selects Pipeline 2 and handles CLI output paths
        |
        v
extract_vnscript(...) in renpy_parser.py
        |
        +-- reads .rpy source text
        +-- _Parser registers characters before scanning statements
        |       |
        |       +-- renpy_character_definitions.py parses Character(...)
        |       +-- renpy_characters.py builds identity and lookup indexes
        |
        +-- _Parser scans source in order
        |       |
        |       +-- renpy_statements.py recognizes structural statements
        |       +-- renpy_dialogue.py parses say statements and cleans text
        |       +-- renpy_emotion_state.py tracks visible emotions by branch
        |
        +-- creates VNScript objects from src/schema.py
        |
        v
write_vnscript(...) in main.py -> JSON
```

| File | Responsibility | How it communicates |
|------|----------------|---------------------|
| `main.py` | Command-line entry point, selects Pipeline 2, invokes extraction, and writes JSON. Folder input is handled one `.rpy` at a time. | Calls `extract_vnscript()` and serializes its `VNScript` result with `write_vnscript()`. |
| `src/extractor/renpy_parser.py` | Coordinates source loading, character registration, statement processing, warnings, and VNScript construction. | Calls the other extractor modules and creates objects defined in `src/schema.py`. |
| `src/extractor/renpy_statements.py` | Recognizes supported labels, control-flow blocks, menu choices, scenes, and show/hide statements. | Returns small parsed results to the parser; it does not build the output script. |
| `src/extractor/renpy_character_definitions.py` | Parses static `define`/`default` assignments to `Character(...)`. | Returns a `CharacterDefinition` to the registry and parser. It reads syntax but does not create output character IDs. |
| `src/extractor/renpy_characters.py` | Registers characters and resolves them by Ren'Py variable, displayed name, and image tag. | Uses the definition parser, then supplies `CharacterInfo` to the main parser. |
| `src/extractor/renpy_dialogue.py` | Parses supported say statements, extracts their strings and attributes, and normalizes dialogue text. | Returns a `SayStatement` to the main parser. |
| `src/extractor/renpy_emotion_state.py` | Tracks which sprite emotion is active and isolates state between branches. | The parser updates it for `show`, `hide`, scenes, and branches, then reads it when adding a dialogue line. |
| `src/schema.py` | Defines shared types such as `VNScript`, `PlotEvent`, `Scenario`, `ScriptLine`, and source references. | The parser constructs these objects; `main.py` serializes them. |
| `configs/emotions.yaml` | Defines canonical emotion labels and maps Ren'Py expression names to them. | The parser loads `renpy_expression_map` and uses it for sprite and say attributes. |
| `run.ps1`, `run.sh` | Optional launchers that detect file/folder type and choose a Python executable. | Invoke `main.py`; they do not parse Ren'Py themselves. |
| `tests/test_extractor.py` | Regression tests for extraction behavior and the command-line output contract. | Tests call the parser API or CLI and check the resulting objects/files. |

`renpy_dialogue.py` is already focused on say statements. The other modules
separate character syntax, character identity, structural statement matching,
and branch emotion state from the orchestration in `renpy_parser.py`.

## 6. The Extraction Flow, Step by Step

### Step 1: Choose an input path

`main.py` requires `--pipeline 2` for direct Pipeline 2 use. The `--is-text`
option is only for Pipeline 1 and is rejected for Pipeline 2.

For a single `.rpy` file, the CLI extracts that file. For a folder, the CLI
recursively finds `.rpy` files and processes each file independently so each
source has its own output JSON.

### Step 2: Read source text

The public parser entry point is:

```python
from src.extractor.renpy_parser import extract_vnscript

script = extract_vnscript("data/raw/vn/my_story/1_script.rpy")
```

Files are read as UTF-8 with a leading byte-order mark supported. A single-file
input must have a `.rpy` extension. A folder with no `.rpy` files is rejected.

### Step 3: Register character declarations first

Before reading dialogue, the parser scans the source for supported
`define`/`default` `Character(...)` definitions. This pre-pass lets dialogue
refer to a character declared later in the file.

`renpy_character_definitions.py` uses Python's AST parser to inspect a static
`Character(...)` expression; it does **not** evaluate the expression. It can
resolve literal names such as `Character("Eileen")` and translated literals
such as `Character(_("Eileen"))`. It also reads a literal `image=` tag.

`renpy_characters.py` then builds lookup indexes for:

- the Ren'Py variable, such as `e`;
- a statically resolved displayed name, such as `Eileen`; and
- the image tag used by `show`, such as `eileen`.

Definitions with the same statically resolved displayed name are treated as
alternate Ren'Py objects for the same person. They share one output character
ID, while their variables and tags are retained as aliases. Name matching trims
surrounding whitespace but is otherwise case-sensitive.

An explicit `Character(None)` is treated as a narrator, not a person entry. A
dynamic name that cannot be resolved statically uses the Ren'Py variable as a
provisional name and emits a warning.

### Step 4: Scan source statements in order

The parser then visits source lines in order. It skips blank lines and
comments, skips recognized `screen`, `python:`, and `init python:` blocks, and
uses `renpy_statements.py` to recognize structural forms.

- A `label` starts a new `PlotEvent`.
- A `scene` sets the current scenario background. A scene change after lines
  starts a new scenario.
- A known `show` adds the character to the event and updates the visible
  expression state.
- A known `hide` clears that character's visible expression state.
- Control-flow and menu statements produce warnings because the parser does
  not execute them.

If dialogue appears before any label, the parser creates an event with no
label.

### Step 5: Parse dialogue and narration

`renpy_dialogue.py` recognizes supported say forms, including:

```renpy
e "Hello."
e happy "I am glad."
"The room was quiet."
"Eileen" "We should go."
extend ", Barney."
```

An identifier speaker is resolved through the character registry. A quoted
speaker name is resolved through the displayed-name index. A known
`Character(None)` speaker and an unattributed single string become narration.
An unresolved speaker remains dialogue with no character ID and produces a
warning; it is not silently turned into a new character.

`extend` appends its text to the preceding extracted line. If there is no
preceding line in the current scenario, the parser warns and skips the
continuation.

Before adding text to the output, the say parser removes supported Ren'Py text
tags and alternate-text blocks, strips HTML tags, decodes HTML entities, and
collapses whitespace. For example:

```renpy
e happy "And now...{w=1} it is yours to claim."
```

becomes the visible text `And now... it is yours to claim.` The parser records
the opening source line for a multi-line string and warns that it does not
track the full source span.

### Step 6: Attach emotions

Emotion information can come from two places:

1. A mapped say attribute, such as `e happy "..."`.
2. The last recognized visible sprite expression, such as `show e happy`.

An explicit say attribute takes precedence over the current sprite expression.
The map is loaded from `renpy_expression_map` in `configs/emotions.yaml`; for
example, `happy` and `smile` map to `joy`, `sad` maps to `sadness`, and
`neutral` maps to `neutral`.

The parser does not infer emotion from the sentence's wording. Unknown
expression tags do not add an emotion. An unknown `show` tag is ignored rather
than added as a new character.

`BranchEmotionTracker` stores visible emotions by character ID. It snapshots
that state at conditional and menu branches so that an expression shown in one
alternative is not automatically attributed to dialogue in another. Control
flow is still flattened for dialogue collection; only the emotion state is
isolated.

### Step 7: Build and serialize VNScript

The parser creates the shared objects from `src/schema.py`:

```text
VNScript
└── PlotEvent (usually one per label)
    └── Scenario (grouped around scene/background changes)
        └── ScriptLine (dialogue or narration)
```

`main.py` serializes the result to JSON. Pipeline 2 output omits null fields,
empty emotion lists, the internal `image_tag` property, and generic
dialogue-box estimates. The estimates use a shared 280-character heuristic;
they are not actual measurements of a game's configured Ren'Py window.
Pipeline 1 retains those estimates.

## 7. What Source Constructs Are Extracted

| Ren'Py construct | Pipeline 2 behavior |
|------------------|---------------------|
| `label start:` | Starts an event with `label: "start"`. |
| `scene bg classroom` | Sets scenario `background` and `name` to `bg classroom`. |
| `define e = Character("Eileen")` | Registers a character entry associated with variable `e`. |
| `define narrator = Character(None)` | Registers an internal narrator speaker; narrator lines are output as narration, without a speaker ID. |
| `show e happy` | Adds a known character to the event and makes the mapped expression available to following dialogue. |
| `hide e` | Clears the known character's current visible expression. |
| `e "Hello."` | Adds a dialogue line and resolves the speaker if `e` is declared. |
| `"Eileen" "Hello."` | Adds dialogue and resolves `Eileen` by declared displayed name. |
| `"The room was quiet."` | Adds narration. |
| `e @ sigh "Indeed."` | Adds dialogue and uses the configured `sigh` emotion mapping when available. |
| `extend " more text"` | Merges the continuation into the preceding extracted line. |
| `play`, `queue`, `voice` statements | Recognized as non-say keywords and not emitted as story dialogue. |
| `menu` options | Option-label strings are excluded; say statements inside options are collected in source order. |
| `if` / `elif` / `else` / `while` | Branches are not executed; contained say lines are collected in source order and warnings are emitted. |

This table describes the supported subset, not the complete Ren'Py language.

## 8. Output Structure

The output follows the shared VNScript schema. A simplified example is:

```json
{
  "meta": {
    "title": "script",
    "source_type": "visual_novel",
    "pipeline": "extractor",
    "schema_version": "1.0.0",
    "models": {
      "extractor": "renpy-static-v1"
    }
  },
  "characters": [
    {
      "id": "char_001",
      "name": "Eileen",
      "aliases": ["e", "eileen", "Eileen"],
      "renpy_var": "e"
    }
  ],
  "events": [
    {
      "id": "evt_001",
      "label": "start",
      "characters": ["char_001"],
      "scenarios": [
        {
          "id": "scn_001",
          "name": "bg classroom",
          "background": "bg classroom",
          "lines": [
            {
              "id": "ln_000001",
              "text": "Ready?",
              "type": "dialogue",
              "speaker": "char_001",
              "emotions": [{"label": "joy"}],
              "source_ref": {
                "file": "script.rpy",
                "line": 4
              }
            }
          ]
        }
      ]
    }
  ],
  "stats": {
    "total_characters": 1,
    "total_scenarios": 1,
    "total_events": 1,
    "total_lines": 1
  }
}
```

The example omits generated timestamps and other optional fields for
readability. In actual Pipeline 2 JSON:

- `speaker` is a character ID when known; otherwise it is omitted.
- `emotions` is omitted when empty.
- `image_tag` is omitted from `CharacterEntry`; tags may still appear in the
  `aliases` list.
- `source_ref` contains the source file and line, not Pipeline 1's chapter,
  paragraph, or character offsets.
- `dialogue_box_count` and `exceeds_dialogue_box` are omitted.
- `stats` contains aggregate counts for characters, scenarios, events, and
  lines.

For a single-file parse, `source_ref.file` is the `.rpy` filename. The Python
folder API stores paths relative to the input folder; the CLI's separate
per-file output stores the filename because each file is parsed individually.

## 9. Warnings and Their Meaning

Pipeline 2 uses `RenPySyntaxWarning` for constructs that affect interpretation
or source tracking. Warnings do not necessarily stop extraction.

| Warning situation | Meaning |
|-------------------|---------|
| Dynamic character name | The displayed name could not be resolved without running Ren'Py; the variable name is used provisionally. |
| Unknown speaker variable or quoted speaker name | The line is kept as dialogue but has no character ID. |
| `if`, `else`, `jump`, `call`, or similar control flow | The parser does not execute routes and collects supported dialogue in source order. |
| Menu branches | Option labels are excluded, but dialogue inside the options is collected in source order. |
| `extend` without an earlier extracted line | The continuation is skipped because it cannot be attached safely. |
| Multi-line say string | The text is extracted, but `source_ref.line` points to the opening line only. |

Unknown `show` tags are currently ignored without creating a character. This
prevents false character entries, but the omission may mean that a sprite's
emotion is not associated with a person.

## 10. Folder Input: CLI and Python API Difference

There are two different folder behaviors:

### Command-line behavior

```powershell
python main.py --pipeline 2 path/to/vn_scripts/
```

The CLI creates one JSON per `.rpy` file. It preserves subfolders in the output
directory. This matches `run.ps1` and `run.sh`.

### Python API behavior

```python
from src.extractor.renpy_parser import extract_vnscript

combined_script = extract_vnscript("path/to/vn_scripts/")
```

The Python API reads all `.rpy` files in the folder, naturally sorts them, and
combines their parsed content into one `VNScript`. Use the CLI when separate
per-file output is required; use the API folder mode when one combined object is
desired.

When the CLI processes files separately, each output only knows about
characters declared in that source file. A speaker declared in a different
`.rpy` file may therefore be unresolved in the per-file output.

## 11. Python Entry Points

### Parse a source path

```python
from src.extractor.renpy_parser import extract_vnscript

script = extract_vnscript("path/to/script.rpy")
```

The source can be one `.rpy` file or a folder. A folder returns a combined
`VNScript`, as described above.

### Parse in-memory source

```python
from src.extractor.renpy_parser import parse_renpy_text

script = parse_renpy_text(
    'label start:\n    "Hello."\n',
    title="Example",
    source_name="example.rpy",
)
```

`parse_renpy_text()` is convenient for small integrations and tests. It uses
the same parser as file extraction and accepts an optional title and source
filename for metadata and source references.

## 12. Known Limitations

1. **Static analysis only.** Dynamic names, variables, Python blocks, and
   runtime conditions are not evaluated.
2. **Partial grammar support.** The parser recognizes common Ren'Py forms with
   focused regular expressions and string parsing. It is not a complete parser
   for every Ren'Py statement or expression.
3. **Flattened control flow.** Mutually exclusive dialogue may all appear in
   one output event in source order. Warnings call out this behavior.
4. **No route execution.** `jump`, `call`, returns, conditions, and menus do
   not determine which dialogue a player actually sees.
5. **Identity merging is name-based.** Two different people with the same
   resolved displayed name will share one output character; unresolved names
   are not merged.
6. **Unknown sprites are omitted.** Only tags associated with declared
   characters can update presence and emotion state.
7. **Emotion mapping is limited.** Emotions come from configured expression
   names or say attributes; the parser does not analyze dialogue wording.
8. **Text is normalized.** Supported Ren'Py tags and HTML markup are removed,
   whitespace is collapsed, and entities are decoded. The output is cleaned
   text, not a lossless copy of the source string.
9. **Dialogue-box estimates are not emitted.** The generic character-count
   heuristic cannot model the project's actual Ren'Py window, font, or layout.

Treat Pipeline 2 as a useful extraction and comparison layer, then review
warnings and source references for any corpus used as evaluation ground truth.

## 13. Tests and Safe Extension

Run the extractor tests:

```powershell
python -m pytest tests/test_extractor.py
```

Run the full suite:

```powershell
python -m pytest
```

When adding support for a syntax form:

1. Add or adjust a focused regression test in `tests/test_extractor.py`.
2. Put pure structural matching in `renpy_statements.py`.
3. Put say-string and say-attribute parsing in `renpy_dialogue.py`.
4. Put `Character(...)` syntax parsing in `renpy_character_definitions.py`.
5. Put identity lookup or alias behavior in `renpy_characters.py`.
6. Put visible emotion state behavior in `renpy_emotion_state.py`.
7. Keep orchestration and VNScript construction in `renpy_parser.py`.
8. Run the focused test, then the full suite.
