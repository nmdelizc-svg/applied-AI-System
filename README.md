# 🎵 Phantom Melody v2.0

> An AI-powered music recommendation system built with Claude, RAG, and a deterministic scoring engine.

---

## Original Project (Modules 1–3)

Phantom Melody began as a rule-based music recommender: a user provides four preferences - genre, mood, energy level, and acoustic preference - and the system scores a catalog of songs against those inputs using a deterministic formula, returning the top five matches with numeric scores and short explanations. The original goals were to explore feature-based filtering, build a clean scoring pipeline, and wrap it in a usable Streamlit UI. It had no AI component, no semantic search, and no natural language output.

---

## Title and Summary

**Phantom Melody v2.0** is a dual-mode music recommendation engine. In **Classic mode**, it runs a fast, offline scoring algorithm across a 600-song catalog and returns ranked recommendations instantly, no API key required. In **AI Agent mode**, it sends your preferences to Claude (claude-sonnet-4-6), which calls four tools in a loop - semantic retrieval via ChromaDB, deterministic scoring, artist diversity guardrails, and natural language explanation generation - before returning both structured recommendation cards and a prose response.

It matters because it demonstrates how deterministic algorithms and large language models can be combined sensibly: the scoring engine handles what it is good at (math, ranking, reproducibility), and Claude handles what it is good at (natural language, nuanced explanation). Neither replaces the other.

---

## Architecture Overview

The system has two parallel paths that share the same underlying scoring function.

**Classic mode** is a straight pipeline: load songs from CSV → run `score_song()` on all 600 entries → sort descending → return top-k. No network calls, no model loading, completes in milliseconds.

**AI Agent mode** routes through an orchestrator that validates inputs, injects the song catalog into a module-level cache, builds a natural language prompt, and starts a Claude agentic loop. Claude calls four tools in sequence:

1. `retrieve_songs()` - embeds the user query with `all-MiniLM-L6-v2` and queries a ChromaDB cosine index to retrieve up to 20 candidates
2. `score_songs()` - runs the same deterministic scorer as Classic mode on those candidates
3. `apply_guardrails()` - enforces artist diversity (max 2 per artist in top-5) and warns if the best score is below the genre-desert threshold
4. `explain_recommendations()` - builds structured data dicts; Claude writes a paragraph per song

The orchestrator then scans the agent's message history for the `apply_guardrails` tool result, extracts the structured recommendations, and returns them alongside Claude's prose - so the UI can render both proper cards and the natural language response.

```mermaid
flowchart TD
    A([Browser]) -->|HTTP| B[app.py - Streamlit UI]

    B --> C{Mode?}

    C -->|Classic mode\nno API key| D[recommender.py]
    C -->|AI Agent mode\nrequires API key| E[orchestrator.run]

    D --> D1[score_song - all 600 songs]
    D1 --> D2[Sort and return top-k]
    D2 --> OUT([Recommendation cards])

    E --> E1[input_validator]
    E1 --> E2[set_songs - inject catalog]
    E2 --> E3[agent.py loop\nclaude-sonnet-4-6]

    E3 -->|tool call 1| T1[retrieve_songs\nChromaDB cosine search]
    E3 -->|tool call 2| T2[score_songs\nsame scorer as Classic]
    E3 -->|tool call 3| T3[apply_guardrails\nartist diversity + floor]
    E3 -->|tool call 4| T4[explain_recommendations\nClaude prose per song]

    T1 --> VDB[(data/chroma_db\nMiniLM embeddings)]
    T2 --> CSV[(data/songs.csv\n600 songs)]
    T3 --> E3
    T4 --> E3

    E3 -->|end_turn| E4[orchestrator extracts\nstructured recs + prose]
    E4 --> OUT2([Cards + Claude response])

    CSV -->|loaded every run| D
    CSV -->|indexed once| VDB
```

---

## Setup Instructions

### Prerequisites

- Python 3.10 or higher (3.11 recommended)
- pip
- An Anthropic API key - only needed for AI Agent mode ([get one here](https://console.anthropic.com))

### Step 1 - Clone the repository

```bash
git clone <your-repo-url>
cd applied-AI-System
```

### Step 2 - Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (Command Prompt)
venv\Scripts\activate.bat

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

### Step 3 - Install dependencies

```bash
pip install -r requirements.txt
```

This installs: `anthropic`, `streamlit`, `chromadb`, `sentence-transformers`, `python-dotenv`, `tabulate`, `pytest`, `pytest-mock`.

> **Note:** `sentence-transformers` downloads the `all-MiniLM-L6-v2` model (~90 MB) on first use. Make sure you have internet access and ~500 MB free disk space.

### Step 4 - Configure your API key (AI Agent mode only)

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=sk-ant-your-real-key-here
```

You can also paste it directly into the sidebar when the app is running. Never commit your real key to git.

### Step 5 - Build the RAG vector index (AI Agent mode only)

Run this once to populate ChromaDB from the song catalog:

```bash
python -m src.rag.embedder
```

Expected output:
```
INFO  Loading songs from data/songs.csv
INFO  Building ChromaDB index for 600 songs...
INFO  Index built successfully at data/chroma_db/
```

> If you add songs to `songs.csv` later, re-run this command to rebuild the index.

### Step 6 - Launch the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. Classic mode is available immediately. AI Agent mode requires the `.env` key from Step 4.

### Optional - Run the CLI batch demo

```bash
# Classic mode (no API key)
python -m src.main --classic

# Agent mode (requires API key)
python -m src.main
```

### Optional - Run the test suite

```bash
pytest -v --tb=short
```

### Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root, not from inside `src/` |
| `ChromaDB collection is empty` | Run `python -m src.rag.embedder` |
| `ANTHROPIC_API_KEY not set` | Check your `.env` file or paste the key in the sidebar |
| `sentence-transformers` download hangs | Ensure internet access; first run downloads ~90 MB |
| PowerShell execution policy error | Run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |

---

## Sample Interactions

### Example 1 - Classic mode: High-Energy Pop

**Inputs:**
- Genre: `pop`
- Mood: `energetic`
- Energy: `0.90`
- Acoustic preference: `0.10`

**Output (top 3 of 5):**
```
1. Neon Rush      - Neon Echo        | pop / energetic | Score: 6.80 / 7.0
   ✓ Genre match  ✓ Exact mood  ✓ High energy (0.91)  ✓ Electric (0.12)

2. City Pulse     - The Voltage      | pop / dance     | Score: 5.90 / 7.0
   ✓ Genre match  ~ Mood: dance≈energetic (+0.3)  ✓ High energy (0.88)

3. Skyline Drive  - Solar Frequency  | pop / happy     | Score: 5.40 / 7.0
   ✓ Genre match  ~ Mood: happy≈energetic (+0.3)  ✓ High energy (0.85)
```

---

### Example 2 - AI Agent mode: Chill Rock

**Inputs:**
- Genre: `rock`
- Mood: `chill`
- Energy: `0.40`
- Acoustic preference: `0.60`

**Claude's response (excerpt):**
> *"For your chill rock session, I pulled candidates semantically close to 'low-energy acoustic rock' and re-ranked them on all seven scoring dimensions. Your top pick, **Iron Bloom** by Shatter Kings, scores 5.2 / 7.0 - it's a mid-tempo rock track with notably higher acousticness (0.65) than the genre average, and its 'melancholic' mood earns partial credit against your 'chill' preference. I flagged that two of the original top-7 were Guns N' Roses tracks; per the diversity rule, I capped GN'R at two appearances and substituted the next-best unique-artist match..."*

**Structured cards returned:**

```
1. Iron Bloom        - Shatter Kings   | rock / melancholic | Score: 5.20 / 7.0
2. Quiet Thunder     - Stone Harbor    | rock / chill       | Score: 5.10 / 7.0
3. Ember Roads       - The Hollow      | rock / relaxed     | Score: 4.80 / 7.0
4. Dust & Echoes     - Gravel June     | rock / sad         | Score: 4.50 / 7.0
5. Slow Burn Revival - Canyon Drift    | rock / chill       | Score: 4.40 / 7.0
```

---

### Example 3 - Guardrail triggered: Genre desert warning

**Inputs:**
- Genre: `jazz`
- Mood: `focused`
- Energy: `0.50`
- Acoustic preference: `0.70`

**Output:**
```
  Genre desert warning: best match score is only 1.80 / 7.0.
    The catalog has no jazz songs. Showing best cross-genre matches instead.

1. Late Night Keys  - August Still  | r&b / mellow   | Score: 1.80 / 7.0
2. Slow Frequency   - Neon Echo     | pop / focused  | Score: 1.60 / 7.0
3. Glass & Fog      - The Hollow    | rock / calm    | Score: 1.40 / 7.0
```

> The score floor threshold is calibrated to the 7.0 scale - warnings fire when the best result scores below 2.1, indicating no strong genre match exists in the catalog.

---

## Design Decisions

### Why two modes instead of one?

Classic mode is always demonstrable - no API key, no network, no cost. AI Agent mode is the "full experience." Keeping them parallel means the app degrades gracefully: a dead API key or network outage doesn't kill the demo. It also makes it easy to compare algorithmic output vs. Claude's interpretation side by side.

**Trade-off:** both modes call the same `score_song()` function, which means AI Agent mode is 10–30x slower and costs API money without producing fundamentally different ranked results. The value Claude adds is the natural language explanation and the semantic retrieval step - not a different ranking algorithm.

### Why RAG at 600 songs?

Technically, scoring all 600 songs in Classic mode takes milliseconds and RAG doesn't meaningfully improve result quality at this scale. RAG was included to demonstrate the architecture - ChromaDB, sentence-transformers, cosine similarity - as a learning exercise. At thousands of songs, pre-filtering via semantic search before scoring becomes genuinely necessary.

**Trade-off:** RAG adds a ~5-second first-run model load, a one-time index build step, and a new failure mode (stale index after CSV edits). The payoff is architectural correctness and demonstrated understanding of the technique.

### Why is genre double-weighted (2.0 points)?

Genre is the strongest discrete signal in user music preference. If someone asks for jazz, returning rock songs - however well-matched on energy and acousticness - is a bad recommendation. Giving genre 2 out of 7 possible points (28%) reflects that priority explicitly.

**Trade-off:** a genre mismatch caps the theoretical max at 5.0 / 7.0, which may feel artificially low when the continuous features are a near-perfect match.

### Why valence and danceability are inferred, not user-controlled?

Exposing six sliders in the UI risks overwhelming the user. Valence and danceability are inferred from mood via `MOOD_AUDIO_HINTS` (e.g., "happy" → high valence, high danceability). The user controls mood, which implicitly controls these two dimensions.

**Trade-off:** the user cannot see or override these inferred values. They contribute 2 of 7 points (28%) invisibly. An advanced controls toggle would address this without cluttering the default UI.

### Why a global `_songs_cache` in tools.py?

The Claude tool dispatch mechanism doesn't support passing context arguments - tools are called by name with only the parameters Claude provides. Injecting the song catalog via a module-level global was the simplest way to make the catalog available inside tool functions without refactoring the entire dispatch layer.

**Trade-off:** in a multi-user deployment, concurrent sessions could overwrite each other's cache. This is acceptable for a single-user prototype but would require a session-scoped context pattern in production.

---

## Testing Summary

The test suite has 41 tests across four layers:

| Module | Tests | Coverage |
|---|---|---|
| `test_recommender.py` | 17 | Scoring formula, edge cases, adversarial profiles |
| `test_guardrails.py` | 13 | Input validation, diversity enforcement, score floor |
| `test_rag.py` | 6 | Index build, query retrieval, fallback behavior |
| `test_agent.py` | 5 | Agent loop, tool dispatch, mock API responses |

### What worked

The scoring engine tests caught the score-scale inconsistency (5.0 vs 7.0 documented vs actual) before it became a harder bug to trace. The adversarial profiles - genre desert, conflicting preferences (high-energy + sad), extreme values (energy 0.0 / 1.0), neutral preferences - all behaved correctly in Classic mode. Artist diversity enforcement worked as intended even when the catalog is heavily skewed toward one artist.

Agent tests use `unittest.mock` to avoid real API calls, which is the correct approach - they test the loop logic and tool dispatch without burning tokens or depending on network availability.

### What didn't work

Three of the five UI presets (CHILL LOFI, MOODY SOUL, FOCUS FLOW) always trigger the genre-desert warning because the catalog has no lofi or soul songs. These were caught only during manual testing - the automated suite doesn't test the preset buttons end-to-end.

The `_nearest_mood()` suggestion algorithm uses character-overlap rather than semantic similarity or edit distance, producing unreliable suggestions for short inputs like "zen" or "calm." It was identified as a known issue but not replaced before submission.

CSV rows with commas in song titles caused column shifting in 8 rows - artist names appeared in the genre column. These songs permanently score 0.0 on genre matching and appear in the catalog with corrupted metadata. The issue was discovered via data inspection, not an automated test. A CSV schema validation test would have caught this.

### What we learned

Testing data quality separately from logic is as important as testing the algorithm itself. The scoring tests all passed - but the underlying data had silent corruption that no logic test would surface. A data integrity check (validate expected column types, flag values outside known enums) should be part of the test suite, not an afterthought.

Mocking at the right level matters: mocking the entire Anthropic client is too coarse (doesn't test message formatting), mocking at the HTTP layer is too fine (brittle). Mocking the `run_agent_turn()` return value was the right boundary for orchestrator tests.

---

## Reflection

### What this project taught about AI

The most useful lesson was understanding where AI adds value and where it doesn't. Claude does not produce better song rankings than the deterministic scorer - it produces better *explanations* of those rankings. The recommendations come from math. The value Claude adds is translating that math into language a user can understand and trust. Separating those two responsibilities - algorithmic ranking vs. natural language output - made both components easier to test, debug, and improve independently.

RAG illustrated a second lesson: retrieval and ranking are different problems. Semantic search finds songs that are *described similarly* to what the user asked for. Scoring ranks them by *how well they fit numerically*. Neither alone is sufficient. Semantic search without scoring produces fluffy results; scoring without semantic pre-filtering doesn't scale. Combining them is architecturally correct, even if at 600 songs the benefit isn't yet visible in practice.

### What this project taught about problem-solving

Fictional data is a real constraint. No matter how good the algorithm is, a music recommender that recommends songs no one can listen to is not a music recommender. Connecting to a real data source (Spotify API, a public dataset with preview URLs) should be the first priority in any next iteration - it's the difference between a scoring demo and an application someone would actually use.

---

## Limitations and Biases

The catalog is the system's biggest constraint. With 600 songs across only 6 genres and one artist making up 43% of the rock catalog, recommendations are only as diverse as the underlying data. Users asking for jazz, lofi, or soul will always see a genre-desert warning because those genres are not represented.

The scoring formula weights genre at 2.0 out of 7.0 points by design, which means a genre mismatch is hard to overcome even when every other dimension fits well. Users who are flexible about genre but particular about energy or mood may find the results don't fully reflect their preferences.

Valence and danceability are also inferred invisibly from mood and contribute 28% of the total score without any user-facing control or display, which can make some results feel unexplained.

---

## Potential Misuse and Prevention

The main concern is cost. Each AI Agent request triggers a multi-turn Claude API loop with no rate limiting, session caps, or result caching. A publicly deployed version could accumulate significant API costs without any safeguards in place.

There is also a minor prompt injection risk, since user input from the mood and genre fields is passed directly into the prompt sent to Claude. The input validator warns on unknown values but does not fully sanitize free-text input. Adding rate limiting, caching repeated requests, and stricter input validation would be the right next steps before any public deployment.

---

## Surprises During Testing

The most surprising finding was how quietly things could go wrong. Eight malformed CSV rows with artist names in the genre column never threw an error; those songs simply scored zero on genre matching every time with no warning. Similarly, the score scale mismatch (5.0 documented, 7.0 actual) had quietly propagated into the tool schema, the guardrail warning message, and the project memory file without any single place making it obvious.

It was also unexpected that three of the five built-in presets produce genre-desert results immediately, suggesting the presets and the catalog drifted apart at some point without being re-validated together.

---

## Collaboration with AI

Claude was used throughout the project for code generation, architecture decisions, and debugging the scoring pipeline and agent loop.

One genuinely helpful suggestion was the artist diversity guardrail. Claude identified early that without a per-artist cap, a rock search would return the same artist repeatedly given how concentrated the catalog was, and proposed the max-2-per-artist rule with a fallback to the next-best unique result. This shaped a core feature of the output validator.

One suggestion that fell short was the `_nearest_mood()` implementation. Claude generated a character-overlap heuristic to suggest close moods for unknown inputs, but in practice it produces unreliable results for short words since it measures shared letters rather than meaning. A simple edit distance or direct lookup would have worked better and been easier to reason about.

---

## File Reference

| File | Purpose |
|---|---|
| `app.py` | Streamlit web UI - 4 tabs, 5 presets, Classic + Agent buttons |
| `src/main.py` | CLI batch demo - 7 test profiles, `--classic` flag |
| `src/recommender.py` | Scoring engine - `score_song()`, `recommend_songs()`, `MOOD_SIMILARITY` |
| `src/agent/agent.py` | Claude agentic loop - max 10 iterations, tool dispatch |
| `src/agent/orchestrator.py` | Pipeline entry - validate → set_songs → run → extract results |
| `src/agent/tools.py` | 4 tool functions registered with Claude |
| `src/guardrails/input_validator.py` | Pre-run validation - mood/genre vocab, energy range |
| `src/guardrails/output_validator.py` | Post-run guardrails - artist diversity, score floor |
| `src/rag/embedder.py` | Builds ChromaDB vector index from songs.csv |
| `src/rag/retriever.py` | Semantic search - ChromaDB cosine similarity, MiniLM embeddings |
| `src/logging_config.py` | JSON rotating file logger - 5 MB, 3 backups |
| `data/songs.csv` | Song catalog - 600 songs, 10 columns |
| `data/chroma_db/` | ChromaDB vector store - rebuild with `python -m src.rag.embedder` |
| `tests/` | 41 tests: recommender, guardrails, RAG, agent |

---