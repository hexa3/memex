# memex

ur AI finally remembers u. a local-first memory for any LLM: one SQLite file on ur machine, no server, no API key, no cloud

**[writeup](https://sheheryar.xyz/memex/)** · [API reference](API_REFERENCE.md) · [architecture](ARCHITECTURE.md) · [examples](examples/) · [all my projects](https://sheheryar.xyz/projects)

<img src="docs/chat-preview.png" width="900" alt="The memex chat app: the conversation on the left, and on the right a sidebar of memories it saved, labelled episodic, short term and semantic, such as User prefers short code examples">

*the built-in chat app running on the offline demo model. u tell it stuff, and the sidebar fills up with what it decided to remember*

## What is it?

u ask ur AI the same thing u asked it last tuesday, and it has no idea who u are. every session starts from zero.

memex is a memory layer that lives on ur machine. one SQLite file, no daemon, no Docker. any LLM (OpenAI, Anthropic, Ollama, whatever) gets a memory that survives across sessions and projects.

```python
from memex import Memory

mem = Memory()

mem.save("The user prefers concise Python examples.", memory_type="semantic")
mem.save("The project uses FastAPI and PostgreSQL.", memory_type="episodic")

print(mem.recall("what stack are we using?"))
# → "The project uses FastAPI and PostgreSQL."

prompt = mem.inject("How should I design the next endpoint?")
# → "[Memory]\n- The project uses FastAPI...\n\nHow should I design..."
```

## Why memex?

| what u want | what u get today | what memex does |
|---|---|---|
| AI that remembers u | starts blank every session | memory that lasts across sessions |
| AI that knows ur stack | u re-explain it every time | semantic search over past context |
| ur data on ur machine | cloud lock-in | a local SQLite file, zero telemetry |
| works with any LLM | vendor-specific memory | provider-agnostic |
| easy to add | complex integrations | one import, one file |

## Features

- **five memory types**: `short_term` (whats going on right now), `long_term` (preferences and rules), `episodic` (events and decisions), `semantic` (facts), and `summary` (compressed memories that keep the IDs of what they came from)
- **hybrid search**: vectors and keywords together, with [sqlite-vec](https://github.com/asg017/sqlite-vec) for nearest neighbours
- **auto-learn**: `mem.learn(user=..., assistant=...)` pulls durable facts out of a conversation
- **inject into any prompt**: `mem.inject(...)` and `mem.inject_system(...)`
- **dedupe**: anything over 0.92 cosine similarity to an existing memory counts as a duplicate
- **pruning**: past `max_memories`, the least important ones go, without stalling `save()`
- **namespaces** for multiple users or projects in one file
- a **CLI**, a **REST server**, a **chat app**, a **TypeScript client**, optional **encrypted sync**, and an optional **Rust core**

## How it works

```mermaid
flowchart TD
  P["ur prompt"] --> E["embed<br/>(MiniLM, or hash with no model)"]
  E --> K["sqlite-vec nearest neighbours"]
  P --> W["keyword scan"]
  K --> R["top-k memories"]
  W --> R
  R --> I["injected into the LLM call"]
  DB[("~/.memex/*.db<br/>memories + vectors")] --- K
  DB --- W
```

- **storage**: plain SQLite, plus [sqlite-vec](https://github.com/asg017/sqlite-vec) when its there. its one file u can copy, open or delete
- **embeddings**: [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by default (384 dims, runs on CPU) with the `local` extra. without it theres a hash embedder that needs no model download. OpenAI embeddings work too
- **summaries**: old memories get compressed into a `summary` record that keeps the IDs of every source, so nothing is really lost

more in [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/architecture.md](docs/architecture.md).

## Install

from this repo (needs Python 3.10+):

```bash
git clone https://github.com/hexa3/memex.git
cd memex

pip install -e .                      # core, works straight away
pip install -e ".[local]"             # + semantic embeddings (recommended)
pip install -e ".[server]"            # + REST server and chat app
pip install -e ".[local,server,llamaindex,sync]"
```

the TypeScript client is in [`js/`](js/):

```bash
cd js && npm install && npm run build
```

## Chat app

```bash
pip install -e ".[server]"
python -m memex chat --port 8766       # then open http://127.0.0.1:8766
```

every turn it runs `hybrid_search()` to find relevant memories, puts them in the LLM context, streams the answer token by token, then saves new facts from the exchange. the sidebar gets `memory_context` and `memory_created` events as they happen, so u can watch memories being used and made. it uses OpenAI when `OPENAI_API_KEY` is set and a local demo model otherwise, so it works with zero setup (thats what the screenshot is).

the code is in [`memex/chat_app/`](memex/chat_app/): [`app.py`](memex/chat_app/app.py) is the FastAPI backend and [`llm.py`](memex/chat_app/llm.py) is the LLM layer.

## Use it with ur LLM

```python
from memex import Memory
from openai import OpenAI

mem = Memory()
client = OpenAI()

def chat(user_message: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": mem.inject_system(user_message)},
            {"role": "user", "content": user_message},
        ],
    )
    reply = response.choices[0].message.content
    mem.learn(user=user_message, assistant=reply)
    return reply
```

same idea for the others, each with a runnable example:

| with | example |
|---|---|
| [OpenAI](https://platform.openai.com/) | [`examples/openai_chatbot.py`](examples/openai_chatbot.py) |
| [Anthropic](https://docs.anthropic.com/) | [`examples/anthropic_chatbot.py`](examples/anthropic_chatbot.py) |
| [Ollama](https://ollama.com/) (fully local, no keys) | [`examples/ollama_local.py`](examples/ollama_local.py) |
| [LangChain](https://www.langchain.com/) | `from memex.integrations.langchain import MemexMemory` |
| [LlamaIndex](https://www.llamaindex.ai/) | `from memex.integrations.llamaindex import MemexContext` |
| Node.js / Express | [`examples/nodejs_express.js`](examples/nodejs_express.js) |

the full API is in [API_REFERENCE.md](API_REFERENCE.md).

## CLI

```bash
memex save "I use zsh with oh-my-zsh" --memory-type semantic
memex recall "what shell do I use?"
memex search "shell preferences" -k 5
memex hybrid-search "deployment setup"
memex list
memex forget "old job"
memex export ~/memories.json
memex import ~/memories.json
memex stats
memex serve --port 8765
```

## REST server

```bash
memex serve --host 127.0.0.1 --port 8765
```

| method | endpoint | what it does |
|---|---|---|
| `POST` | `/save` | save a memory |
| `GET` | `/recall` | best match |
| `GET` | `/search` | top-k semantic search |
| `GET` | `/hybrid-search` | vectors + keywords |
| `POST` | `/learn` | pull facts out of an exchange |
| `POST` | `/summarize` | compress old memories |
| `DELETE` | `/forget` | delete matching memories |
| `DELETE` | `/clear` | wipe a namespace |
| `GET` | `/stats` | storage stats |
| `GET` / `POST` | `/export` / `/import` | JSON out and in |

```bash
curl -X POST http://127.0.0.1:8765/save \
  -H "content-type: application/json" \
  -d '{"text": "User prefers local tools", "memory_type": "semantic"}'
```

## Encrypted sync (optional)

sync is off by default. when its on, everything is encrypted on ur device before it leaves, with ChaCha20-Poly1305, and the remote only ever sees ciphertext. conflicts resolve CRDT style. the transport is up to u.

```python
from memex.sync import EncryptedSyncCodec

codec = EncryptedSyncCodec.from_passphrase("your-long-private-passphrase")
envelope = codec.encrypt(b'{"records":[]}')
payload = codec.decrypt(envelope)
```

## Rust core (optional)

[`rust-core/`](rust-core/) has faster cosine ranking, extractive summarization and sync diffs. if its not installed, Python does it, with the same API.

```bash
cd rust-core && cargo test && cargo bench
```

## Benchmarks

```bash
python benchmarks/bench_memex.py --count 10000 --queries 100
```

on my laptop, with the hash embedder and sqlite-vec:

| corpus | operation | p50 | p95 |
|---:|---|---:|---:|
| 10,000 | `save()` | 38.1 ms | 40.1 ms |
| 10,000 | `search()` | 2.8 ms | 3.5 ms |

## Security

- zero telemetry, no network calls by default
- the database lives in `~/.memex/` (or `MEMEX_HOME`), with `0700` / `0600` permissions on Linux and macOS
- all SQL uses parameters, no string building
- the REST server and chat app bind to `127.0.0.1`. `--host 0.0.0.0` prints a warning
- sync is encrypted on device

more in [SECURITY.md](SECURITY.md).

## License

[Apache-2.0](LICENSE)

## Contact

if u have any questions [email me](mailto:hello@sheheryar.xyz) or open an issue. [CONTRIBUTING.md](CONTRIBUTING.md) has the how-to for PRs :)

---

[home](https://sheheryar.xyz) · [all projects](https://sheheryar.xyz/projects) · [repository](https://github.com/hexa3/memex)
