# Python AI Cohort

Generative AI class code, written the way Python projects are usually written. It covers the same topics as the Java [spring-ai-cohort](https://github.com/dhruvsinghal09/spring-ai-cohort/tree/main).

| Class | Folder | What it does |
| --- | --- | --- |
| Class 01 - Generative AI & LLM Fundamentals | [llm-fundamentals](llm-fundamentals) | Calls an LLM over plain HTTP, without an AI framework |
| Class 02 - Chat Models | [chat-models](chat-models) | A chat API with LangChain: OpenAI or Groq, prompt templates and streaming |

## Set up

You need [uv](https://docs.astral.sh/uv/). It installs Python and all the packages into one `.venv` for both classes:

```bash
uv sync
```

In an IDE, choose `.venv/bin/python` as the interpreter.

## Run Class 01

```bash
cd llm-fundamentals
cp .env.example .env    # then add your Groq key
uv run fastapi dev
```

```bash
curl localhost:8000/api/v1/chat --json '{"query": "Explain a Python dict with an example"}'
```

| Setting | Value |
| --- | --- |
| `GROQ_API_KEY` | Your [Groq](https://console.groq.com/keys) API key |
| `GROQ_MODEL` | Optional, defaults to `openai/gpt-oss-120b` |

## Run Class 02

```bash
cd chat-models
cp .env.example .env    # then choose a provider and add its key
uv run fastapi dev
```

```bash
curl localhost:8000/api/v1/chat --json '{"query": "Explain a Python dict with an example"}'
curl -N localhost:8000/api/v1/chat/stream --json '{"query": "Explain a Python dict with an example"}'
```

Add `"user": "Dhruv"` to the JSON to send the system prompt with that name filled in.

| Setting | Value |
| --- | --- |
| `LLM_PROVIDER` | `openai` (default) or `groq` |
| `OPENAI_API_KEY` | Your [OpenAI](https://platform.openai.com/api-keys) API key, needed for `openai` |
| `GROQ_API_KEY` | Your [Groq](https://console.groq.com/keys) API key, needed for `groq` |
| `OPENAI_MODEL` | Optional, defaults to `gpt-5-mini` |
| `GROQ_MODEL` | Optional, defaults to `openai/gpt-oss-120b` |

Both apps use port 8000. To run them together, add `--port 8001` to one. API docs are at `http://localhost:8000/docs`.

## Concepts implemented

### Class 01: calling an LLM directly

| Concept | What it means | Where |
| --- | --- | --- |
| Chat completions API | An LLM call is an HTTP POST with a model name and a list of messages | [llm.py](llm-fundamentals/src/llm_fundamentals/llm.py) |
| Message roles | `system` sets how the model behaves, `user` carries the question | [llm.py](llm-fundamentals/src/llm_fundamentals/llm.py) |
| Bearer token authentication | The API key goes in the `Authorization` header | [llm.py](llm-fundamentals/src/llm_fundamentals/llm.py) |
| Raw LLM response | The endpoint returns the provider's full JSON, so you can see what comes back | [main.py](llm-fundamentals/src/llm_fundamentals/main.py) |

### Class 02: using a framework

| Concept | What it means | Where |
| --- | --- | --- |
| Chat model abstraction | Endpoints use LangChain's `BaseChatModel`, not one provider | [routes.py](chat-models/src/chat_models/routes.py) |
| Choosing a provider | `LLM_PROVIDER` picks OpenAI or Groq without a code change | [config.py](chat-models/src/chat_models/config.py) |
| Model options | Temperature, timeout and retries | [llm.py](chat-models/src/chat_models/llm.py) |
| Message types | `SystemMessage` and `HumanMessage` replace hand-written JSON | [llm.py](chat-models/src/chat_models/llm.py) |
| Prompt template | The system prompt is a text file, and `{user}` is filled in for each request | [system_prompt.txt](chat-models/src/chat_models/prompts/system_prompt.txt) |
| Token usage | Each answer includes its input and output token counts | [schemas.py](chat-models/src/chat_models/schemas.py) |
| Streaming | Text is sent as it is generated, using server-sent events | [routes.py](chat-models/src/chat_models/routes.py) |

## Python conventions used

| Convention | How it is used here |
| --- | --- |
| `src` layout | Each class is a package with its own name: `llm_fundamentals` and `chat_models` |
| uv workspace | One lock file and one virtual environment for the whole repository |
| Functions first | Classes are used only for data and settings |
| Type hints and docstrings | On all application code |
| Pydantic models | Check requests and settings, and define the Class 02 response |
| Dependency injection | FastAPI's `Depends`, so tests can replace the model |
| Lifespan | Shared clients are created once at startup |
| Clear errors | A failed LLM call returns 502, and a timeout returns 504 |
| Ruff | Checks style, naming and import order |
| pytest | Tests use fake models, so they need no API key |

## Compared with the Spring-style version

[Python-ai-cohort](https://github.com/amit22666/Python-ai-cohort/tree/python-cohort-classes) has the same two classes, written to stay close to the Java code.

| | Spring-style version | This repository |
| --- | --- | --- |
| Structure | `controller.py`, `service.py` | `main.py`, `routes.py`, `llm.py`, `schemas.py` |
| Logic | `ChatService` classes | Plain functions |
| Packages | Both named `app` | `llm_fundamentals` and `chat_models`, under `src/` |
| Environment | One per class | One `.venv` for the whole repository |
| Requests | `GET ?query=...` | `POST` with JSON |
| Class 02 answer | Everything LangChain returns | The answer, model name and token counts |
| Switching to Groq | Edit the code | Set `LLM_PROVIDER=groq`; only that key is needed |
| LLM failure | Plain 500 error | 502, or 504 for a timeout |

## Check the code

From the top folder:

```bash
uv run pytest
uv run ruff check
uv run ruff format
```

Never commit your API key. `.env` is already in `.gitignore`.
