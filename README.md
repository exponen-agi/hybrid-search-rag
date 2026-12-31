# Hybrid Search RAG: Recipe Recommender

[![Test notebook (offline TEST_MODE)](https://github.com/exponen-agi/hybrid-search-rag/actions/workflows/test-notebook.yml/badge.svg)](https://github.com/exponen-agi/hybrid-search-rag/actions/workflows/test-notebook.yml)

A small, easy-to-read example that shows how to combine **two kinds of search** into one
better search, then use an AI agent to turn the results into a friendly answer.

This is written for developers who are new to AI / RAG concepts. No prior experience with
embeddings, vector databases, or AI agents is assumed.

📖 **Want pictures instead of text?** See the visual walkthrough at
[**docs/index.html**](docs/index.html) (open it in any browser, or view it on
[GitHub Pages](https://exponen-agi.github.io/hybrid-search-rag/) once Pages is enabled for this repo).

## What is "hybrid search"?

Imagine you search for `"warm soup for a cold day"` in a recipe app.

- **Keyword search** only finds recipes that literally contain words like "warm", "soup",
  "cold", "day". It would miss a great recipe called *"Pumpkin Bisque"* even though that's
  exactly what you want, because the words don't match.
- **Semantic search** (AI embeddings) understands *meaning*, so it would find "Pumpkin
  Bisque" too. But it can sometimes miss an exact, important keyword a user typed on purpose
  (like an ingredient name).

**Hybrid search does both at once** and combines the two result lists using a technique
called **Reciprocal Rank Fusion (RRF)**, so you get the best of each approach.

```mermaid
flowchart TD
    Q["User query:<br/>'warm soup for a cold day'"]
    Q --> D["Dense search (meaning)<br/>Gemini embedding + Qdrant"]
    Q --> S["Sparse search (keywords)<br/>TF-IDF + Qdrant"]
    D --> F["Qdrant fuses both lists<br/>(Reciprocal Rank Fusion)"]
    S --> F
    F --> A["CrewAI 'Recipe Expert' agent<br/>(Gemini LLM)"]
    A --> R["Friendly recommendation"]
```

If diagrams don't render for you, here is the same flow in plain text:

```
                    ┌───────────────────────┐
                    │      Your query        │
                    │ "warm soup for winter" │
                    └───────────┬─────────────┘
                                │
                 ┌──────────────┴───────────────┐
                 ▼                               ▼
      ┌─────────────────────┐        ┌─────────────────────┐
      │ Dense (semantic)     │        │ Sparse (keyword)     │
      │ Gemini embedding     │        │ TF-IDF vector        │
      └──────────┬───────────┘        └──────────┬───────────┘
                 │                                │
                 ▼                                ▼
         ┌───────────────────────────────────────────────┐
         │              Qdrant hybrid query                │
         │         (Reciprocal Rank Fusion / RRF)           │
         └───────────────────────┬───────────────────────┘
                                 ▼
                     ┌───────────────────────┐
                     │  CrewAI "Recipe Expert" │
                     │  agent (Gemini LLM)      │
                     └───────────┬─────────────┘
                                 ▼
                    Friendly recipe recommendation
```

## What's in this repo

| File | What it is |
|---|---|
| [`RAG_+_Hybrid_Search_with_Crew_AI,_NeonDb,_Qdrant_and_Gemini_a_real_world_scenario.ipynb`](<RAG_+_Hybrid_Search_with_Crew_AI,_NeonDb,_Qdrant_and_Gemini_a_real_world_scenario.ipynb>) | The full, runnable example notebook |
| [`requirements.txt`](requirements.txt) | Exact, pinned package versions the notebook was tested with |
| [`requirements-qdrant.txt`](requirements-qdrant.txt) | The newest Qdrant client, installed as a second step |
| [`docs/index.html`](docs/index.html) | A visual, diagram-heavy explanation of the architecture |
| [`.github/workflows/test-notebook.yml`](.github/workflows/test-notebook.yml) | CI that runs the notebook end-to-end in `TEST_MODE` on every push/PR, so a broken change is caught automatically |
| [`LICENSE`](LICENSE) | MIT License |

## The tools this project uses

- **[CrewAI](https://docs.crewai.com/):** Runs an AI "agent" that decides when to search and how to phrase the final answer.
- **[Qdrant](https://qdrant.tech/):** A vector database. Stores both the semantic (dense) and keyword (sparse) vectors for each recipe, and does the hybrid RRF search.
- **[Neon](https://neon.tech/):** A free, serverless PostgreSQL database, used to store the recipe text/metadata itself (name, description, cuisine, season).
- **[langchain-google-genai](https://pypi.org/project/langchain-google-genai/):** Talks to Google's Gemini API to turn recipe text into semantic embeddings (using the `gemini-embedding-2` model).
- **[scikit-learn](https://scikit-learn.org/):** Provides `TfidfVectorizer`, the classic algorithm used for keyword-based search.
- **[Faker](https://faker.readthedocs.io/):** Makes mock recipes, so you can test with up to 1,000,000 recipes, offline and for free.

## Quick start — no accounts, no API keys needed

You can run the whole pipeline end-to-end in a few seconds, entirely offline, to see exactly
how the code works before you sign up for anything:

1. Open the notebook (in [Google Colab](https://colab.research.google.com/github/exponen-agi/hybrid-search-rag/blob/main/RAG_%2B_Hybrid_Search_with_Crew_AI%2C_NeonDb%2C_Qdrant_and_Gemini_a_real_world_scenario.ipynb), Jupyter, or VS Code).
2. Leave `TEST_MODE = True` (this is the default in the config cell).
3. Run all cells top to bottom.

In this mode the notebook:
- Uses an in-memory Qdrant database (no cloud account needed).
- Stores recipes in a plain Python list (no Postgres needed).
- Uses small, deterministic "fake" embeddings instead of calling the Gemini API (no API key, no cost).
- Runs a self-test with real `assert` checks, so you immediately see whether hybrid search is working.

This is the fastest way to confirm the code runs correctly on your machine, and it's exactly
what an automated test/CI run would use too.

## Full experience — with real AI and real cloud databases

Once you're ready to see real, meaningful recommendations (not just fake-vector plumbing
checks), switch to the live pipeline:

### 1. Get your credentials
- A [Google AI Studio](https://aistudio.google.com/app/apikey) API key for Gemini (`GEMINI_API_KEY`).
- A free [Neon](https://neon.tech) PostgreSQL database — you'll need the host, database name, username, and password.
- A free [Qdrant Cloud](https://cloud.qdrant.io) cluster — you'll need the cluster URL and API key.

### 2. Set your environment variables
```bash
export GEMINI_API_KEY="your-gemini-api-key"
export DB_HOST="your-neon-host"
export DB_NAME="your-database-name"
export DB_USER="your-database-user"
export DB_PASSWORD="your-database-password"
export QDRANT_URL="your-qdrant-cluster-url"
export QDRANT_API_KEY="your-qdrant-api-key"
```
(In Colab, you can instead paste these into the notebook's config cell directly, or use
Colab's "Secrets" panel.)

### 3. Install dependencies
```bash
pip install -r requirements.txt
pip install -r requirements-qdrant.txt
```

You need Python 3.12 or 3.13. Run the two commands in this order. The second one prints a
"dependency conflicts" message about CrewAI and `qdrant-client`. This is expected
([why?](#why-are-there-two-install-steps)).

### 4. Run the notebook
Open the config cell and change:
```python
TEST_MODE = False
```
Then run all cells. The notebook will:
1. Create the `recipes` table in your Neon database and insert sample data.
2. Create a Qdrant collection with a dense ("semantic-vector") and sparse ("keyword-vector") index.
3. Embed every recipe with Gemini and index it into Qdrant.
4. Ask you what kind of recipe you're looking for.
5. Use hybrid search + a CrewAI agent to recommend a recipe in plain, friendly language.

## Testing at scale (up to 1,000,000 recipes)

The notebook has an optional cell that uses [Faker](https://faker.readthedocs.io/) to make a mock
dataset of any size, up to 1,000,000 recipes and more. It is free and works offline. It is off by
default. To use it, keep `TEST_MODE = True`, set `RUN_SCALE_TEST = True`, and choose a
`SCALE_TEST_SIZE`.

We measured these times with mock recipes on a 4-core machine with 16 GB of memory:

| Recipes | Time to index | One search | Peak memory |
|---|---|---|---|
| 5,000 | 1 second | 0.01 seconds | 0.4 GB |
| 20,000 | 3 seconds | 0.05 seconds | 0.5 GB |
| 100,000 | 24 seconds | 0.2 seconds | 1 GB |
| 1,000,000 | about 22 minutes | 2.7 seconds | 7 GB |

Qdrant's in-memory mode gets slower as the collection grows. For real projects of this size, use a
Qdrant server.

### Try it with real recipes

You can also test with **173,278 real recipes** from the public
[Open Recipes](https://github.com/fictivekin/openrecipes) dataset. No account is needed. The
notebook downloads the data for you (31 MB for all of it, less if you ask for fewer recipes).

```python
RUN_SCALE_TEST = True
SCALE_TEST_SIZE = 5_000                # up to 173_278
SCALE_DATA_SOURCE = "open-recipes"     # "mock" is the default
SCALE_QUERY = "slow cooked chicken with lentils"
```

```mermaid
flowchart LR
    S{"SCALE_DATA_SOURCE"}
    S -->|mock| M["Faker<br/>any size, offline<br/>good for: speed tests"]
    S -->|open-recipes| O["Open Recipes<br/>up to 173,278, needs internet<br/>good for: real search results"]
    M --> I["Same indexing<br/>and search code"]
    O --> I
```

Results with real recipes on the same kind of machine (download time depends on your internet):

| Recipes | Time to download | Time to index | One search | Peak memory |
|---|---|---|---|---|
| 5,000 | 1 second | 1 second | 0.02 seconds | 0.4 GB |
| 173,278 (all) | 4 seconds | 66 seconds | 0.5 seconds | 2 GB |

With this query and 5,000 recipes, the best keyword match is *Crispy chicken thighs and savoury
lentils*. In `TEST_MODE`, look at the **keyword-only** list that the cell prints. The "meaning"
vectors are fake there, so half of the hybrid list is random.

**License of the data:** the database is © 2013 Fictive Kin LLC, shared under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). We download it from a
[copy on Hugging Face](https://huggingface.co/datasets/napsternxg/openrecipes-20170107-061401-recipeitems)
and do not store it in this repo. The recipe text was collected from public recipe websites, so
check the rights yourself before you use it in a product.

🖼️ See this as a picture in the [visual guide](docs/index.html#real-recipes).

**Why not a bigger dataset?** We found no public dataset with 1,000,000 real recipes and a clear,
open license. [RecipeNLG](https://huggingface.co/datasets/mbien/recipe_nlg) has more than 2 million, but
only for non-commercial use. So the 1,000,000 test uses mock data.

## How the code is organized

1. **Configuration** — one `TEST_MODE` flag switches between the offline demo and the real pipeline.
2. **Embeddings** — `get_embedding_model()` returns either a real Gemini embedding client or a fast, deterministic fake one.
3. **Storage** — `setup_database_and_qdrant()` stores recipe text (Postgres or an in-memory list) and indexes dense + sparse vectors into Qdrant.
4. **Hybrid search** — `hybrid_search()` is the core function: it embeds the query two ways, then asks Qdrant to fuse the results with RRF.
5. **CrewAI agent** — `build_recipe_crew()` wires up a single agent whose only tool is `hybrid_search()`, so it always answers based on real search results.

## Recent dependency & methodology updates (checked 2026-12-31)

We check this project often, so that it keeps working and keeps teaching current practice.

- **New: test with real recipes.** See [Try it with real recipes](#try-it-with-real-recipes).
- **New: `keyword_search()`**, a small function that runs only the keyword half of the search. Use it
  to compare keyword results with hybrid results.
- **`numpy` 2.5.5 → 2.6.0.** All other packages are already the newest version.
- **No change needed for the Gemini models.** Google lists
  [no shutdown date](https://aistudio.google.com/docs/deprecations) for `gemini-embedding-2` or
  `gemini-3.8-flash`.
- **Good to know:** Qdrant now recommends
  [BM25 on a text index](https://qdrant.tech/documentation/search/text-search/sparse-vector-search/)
  for keyword search. We keep TF-IDF here because it is easy to read. Switching would not help much in test
  mode today: like our TF-IDF, BM25 in Qdrant's in-memory mode does not know that "noodle" and
  "noodles" are the same word.

#### Why are there two install steps?

CrewAI 1.15.56 asks for `qdrant-client` 1.14.x, which is an old version. If you ask pip for both
newest versions in one command, it stops with an error. So we install CrewAI first, and then
replace the Qdrant client with the newest one.

```mermaid
flowchart LR
    A["Step 1<br/>requirements.txt"] --> B["CrewAI 1.15.56<br/>+ old qdrant-client 1.14"]
    B --> C["Step 2<br/>requirements-qdrant.txt"]
    C --> D["CrewAI 1.15.56<br/>+ new qdrant-client 1.21"]
```

This is safe for this notebook, because only CrewAI's own built-in RAG feature uses that package,
and we do not use that feature. If you add CrewAI's built-in RAG or its Qdrant search tool to your
own project, test it first: CrewAI does not officially support this pair.

<details>
<summary>Previous pass (2026-12-28)</summary>

**What changed in the code**

- **Recipe names are now searchable by keyword.** Before, only the description was used. A search
  for "Pad" could not find *Pad Thai* by keyword. The self-test now checks this.
- **Gemini now gets the text in the format it expects.** `gemini-embedding-2` does not support the old
  "task type" setting. [Google's docs](https://aistudio.google.com/docs/embeddings) say to put a
  short label in front of the text instead. The notebook now does this for queries and recipes.
- **Recipes are embedded in batches**, not one by one. This means far fewer API calls.
- **Each search now passes on 20 matches (was 5)** before the two lists are merged. A good match
  that is number 6 in one list is no longer lost.
- **The agent now uses `gemini-3.8-flash`.** Google
  [no longer serves `gemini-3.5-flash`](https://aistudio.google.com/docs/deprecations) and sends
  those requests to 3.6. We also removed the `temperature` setting, which Google has deprecated.
- **Test mode uses shorter fake vectors** (256 numbers, not 3072). They have no meaning anyway, and
  the 1,000,000-recipe test needs much less memory.

**What changed in the packages**

Every package was moved to its newest version:

| Package | Old | New |
|---|---|---|
| `crewai`, `crewai-tools` | 1.15.22 | 1.15.56 |
| `qdrant-client` | 1.19.1 | 1.21.0 |
| `langchain-google-genai` | 4.4.0 | 4.6.1 |
| `scikit-learn` | 1.9.1 | 1.10.0 |
| `numpy` | 1.26 or newer | 2.5.5 |
| `faker` | 40.39.0 | 40.83.0 |
| `psycopg2-binary` | 2.9.13 | 2.9.13 (already the newest) |

**Python 3.11 no longer works.** `scikit-learn` 1.10 needs Python 3.12 or newer.

**Correction:** older notes below say `gemini-embedding-001` shuts down in 2026. Google now lists
**May 14, 2028**. Vectors from `001` and `2` cannot be mixed, so re-index if you switch.

</details>

<details>
<summary>Previous pass (2026-09-17)</summary>

- **Bumped `crewai` and `crewai-tools` (1.15.21 → 1.15.22), `qdrant-client`
  (1.19.0 → 1.19.1), `scikit-learn` (1.9.0 → 1.9.1), and `faker` (40.38.0 → 40.39.0)** to
  their latest published releases, verified directly against the PyPI JSON release feeds
  and each project's changelog. All are maintenance releases with no breaking changes to
  the APIs this notebook uses: crewai/crewai-tools added features and fixed streaming/TUI
  bugs without touching the `Agent`/`Task`/`Crew`/`Process`/`LLM`/`BaseTool` interfaces;
  qdrant-client 1.19.1 only tightened local-mode (`:memory:`) behavior to match server
  semantics (stricter `score_threshold`, rejecting empty vectors) — this notebook already
  sends well-formed, non-empty vectors, so nothing changes for it; scikit-learn 1.9.1 is a
  pure bug-fix release; faker 40.39.0 only fixes an unrelated `no_NO` IBAN checksum.
  `langchain-google-genai`, `psycopg2-binary`, and `numpy` had no new releases since the
  previous pass, so they stay as-is.
- **Fixed a stale prerequisite:** the notebook listed "Python 3.9+", but `scikit-learn`
  1.9.x (already pinned since the previous pass) actually requires Python **3.11+** — the
  real floor across all pinned packages. Updated the prerequisite so newcomers don't hit a
  confusing install failure on Python 3.9/3.10.
- **Added CI** ([`.github/workflows/test-notebook.yml`](.github/workflows/test-notebook.yml))
  that installs `requirements.txt` and executes the whole notebook with `nbconvert` on
  Python 3.11/3.12/3.13, on every push and pull request. Because `TEST_MODE = True` by
  default, this needs no API keys or cloud accounts, and the notebook's own `assert`
  checks make the workflow fail if hybrid search ever breaks — verified locally before
  this change was pushed.
- **Re-confirmed `gemini-embedding-2`** is still Google's current, generally-available
  embedding model at its default 3072-dimension output (matching `EMBEDDING_DIM` in the
  notebook) — no code changes needed.
- **Re-confirmed `gemini/gemini-3.5-flash`** (the CrewAI agent's LLM) has no deprecation or
  shutdown date. Google has since shipped newer Flash-tier releases (3.6, 3.7, and 3.8
  Flash, the latest as of September 2, 2026), but none of them replace or retire
  `gemini-3.5-flash` — it stays a fully supported, stable choice for this teaching example.
  If you fork this notebook and want the latest quality/speed trade-offs, trying
  `gemini/gemini-3.8-flash` is a one-line change in the config cell.

</details>

<details>
<summary>Previous pass (2026-09-10)</summary>

- **Bumped `crewai` and `crewai-tools` (1.15.18 → 1.15.21) and `psycopg2-binary`
  (2.9.12 → 2.9.13)** to their latest published releases, verified directly against the
  PyPI release feeds and each project's changelog. All are patch-level bug-fix releases
  (crewai/crewai-tools: checkpoint-encoding, streaming tool-call, and Ollama URL fixes;
  psycopg2: malformed `bytea`/array-parsing fixes) with no breaking changes to the
  `Agent`/`Task`/`Crew`/`Process`/`LLM`/`BaseTool` APIs or `psycopg2.connect()` used in
  this notebook. `qdrant-client`, `langchain-google-genai`, `scikit-learn`, `faker`, and
  `numpy` had no new releases since the previous pass, so they stay as-is.
- **Re-confirmed `gemini-embedding-2`** is still Google's current, generally-available
  embedding model (now natively multimodal, topping the MTEB English leaderboard) at its
  default 3072-dimension output (matching `EMBEDDING_DIM` in the notebook) — no code
  changes needed.
- **Re-confirmed `gemini/gemini-3.5-flash`** (the CrewAI agent's LLM) is still current and
  supported, with no newer Gemini Flash release announced yet — no change needed.
- **Noted for the curious:** Qdrant's docs now highlight **miniCOIL**
  (`Qdrant/minicoil-v1`, via [FastEmbed](https://qdrant.tech/documentation/fastembed/))
  as a newer alternative to plain TF-IDF/BM25 for the sparse/keyword side of hybrid
  search — it adds light contextual awareness per term while staying keyword-exact. This
  notebook keeps `TfidfVectorizer` because it needs zero extra downloads and is easiest to
  read for a first hybrid-search example, but miniCOIL is worth trying if you fork this
  notebook and want stronger keyword-side relevance.

</details>

<details>
<summary>Previous pass (2026-09-03)</summary>

- **Bumped `crewai` and `crewai-tools` (1.15.17 → 1.15.18), `langchain-google-genai`
  (4.3.6 → 4.4.0), and `faker` (40.37.0 → 40.38.0)** to their latest published releases.
  All three are additive/bug-fix updates (no breaking changes for the `Agent`/`Task`/`Crew`/
  `LLM`/`BaseTool` APIs or `GoogleGenerativeAIEmbeddings` used in this notebook), verified
  directly against the PyPI release feeds. `qdrant-client`, `scikit-learn`, `psycopg2-binary`,
  and `numpy` had no new releases since the previous pass, so they stay as-is.
- **Re-confirmed `gemini-embedding-2`** is still Google's current, generally-available
  embedding model at its default 3072-dimension output (matching `EMBEDDING_DIM` in the
  notebook), and that the `gemini-embedding-001` shutdown is unchanged — no code changes
  needed.
- **Re-confirmed `gemini/gemini-3.5-flash`** (the CrewAI agent's LLM) is still current and
  supported, with no newer Gemini Flash release available yet — no change needed.
- **Noted for the curious:** Qdrant also supports a **DBSF** fusion method
  (`models.Fusion.DBSF`, normalization-based) as an alternative to the **RRF**
  (rank-based) fusion this notebook uses. RRF stays the better teaching default because it
  needs no score-normalization assumptions, but DBSF is worth trying if you fork this
  notebook and want to compare fusion strategies on your own data.

</details>

<details>
<summary>Previous pass (2026-08-27)</summary>

- **Switched the embedding model from `gemini-embedding-001` to `gemini-embedding-2`.**
  Google has `gemini-embedding-001` scheduled for shutdown between July and October 2026, and
  the LangChain Google team's own contributor guide already lists it as a model to avoid.
  `gemini-embedding-2` is the generally-available successor — same default 3072-dimension
  output, so nothing else in the pipeline (Qdrant collection config, `EMBEDDING_DIM`) needed
  to change. If you're on an account that still has `gemini-embedding-001` access and prefer
  it, change it in the notebook's config cell and index all recipes again.
- **Bumped `langchain-google-genai` (4.3.4 → 4.3.6) and `faker` (40.36.0 → 40.37.0)** to their
  latest published patch releases. `crewai`, `crewai-tools`, `qdrant-client`, `scikit-learn`,
  and `psycopg2-binary` were already pinned to their current latest versions.
- **Verified `qdrant-client==1.19.0` still matches this notebook's usage.** That release
  removed several long-deprecated methods (`search`, `recommend`, `upload_records`,
  `recreate_collection`, and others) — this notebook already used the modern
  `collection_exists()` / `create_collection()` / `query_points()` calls, so no code changes
  were required there.
- **Confirmed `gemini/gemini-3.5-flash`** (the CrewAI agent's LLM) is still a current,
  supported Gemini Flash model — no change needed.

</details>

## License

This project is licensed under the [MIT License](LICENSE).
