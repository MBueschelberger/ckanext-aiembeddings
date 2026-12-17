# CLAUDE.md

## Project overview

CKAN extension that automates AI embedding pipelines for documents. Resources are chunked, embedded, and stored in a Milvus vector database for semantic search.

## Architecture

- **plugin.py** — CKAN plugin entry point. Implements IResourceController (resource CRUD hooks), IPackageController (dataset update/delete hooks), IBlueprint (status UI), IConfigDeclaration (config options).
- **backend.py** — HTTP clients for external services: chunking API, embedding API, Milvus REST API (v2), CKAN file uploads. All Milvus operations go through this module.
- **tasks.py** — rq background jobs. `update()` runs the full pipeline (chunk → embed → Milvus insert). `sync_metadata()` updates Milvus metadata without re-embedding.
- **logic/action.py** — CKAN actions: `aiembeddings_update`, `_delete`, `_sync_metadata`, `_cleanup`, `_hook`, `_update_status`, plus a chained `dataset_purge`.
- **logic/auth.py** — Auth functions for each action.
- **db.py** — SQLAlchemy tables for job tracking and logs.
- **views.py** — Flask Blueprint for the dataset status page.

## Pipeline flow

1. Resource created/updated → `IResourceController` hook → enqueue `update` job
2. `update` job: download → chunk (external API) → embed (external API) → upload to Milvus
3. Dataset metadata updated → `IPackageController.after_dataset_update` → enqueue `sync_metadata` job
4. `sync_metadata` job: query vectors from Milvus → delete → re-insert with fresh metadata
5. Dataset deleted/purged → `after_dataset_delete` / chained `dataset_purge` → `backend.delete_vectors_for_dataset`

## Milvus collection

- Uses `enableDynamicField: True` with autoId (Int64)
- Fixed fields: `id`, `vector` (dim 896, L2/COSINE)
- Dynamic fields: `dataset_id`, `resource_id`, `source`, `title`, `author`, `description`, `owner`, `groups`, `organization`, `private`, `chunk_id`, `chunks`, `start`, `end`, `view_url`, plus package extras

## Key constraints

- Embedding model: `HIT-TMG/KaLM-embedding-multilingual-mini-v1` (max_seq_length=512, hence `ckanext.aiembeddings.token_limit` default 450)
- Milvus autoId means no upsert — metadata updates require query → delete → re-insert
- Group changes via CKAN Web-UI ("Groups" tab) use `member_create` and do NOT trigger `IPackageController` hooks
- Background jobs run via rq workers; jobs are enqueued with positional args, so changing a job function's signature affects already-queued jobs
- Supported: CKAN 2.10/2.11, Python ≥ 3.10 (`ckan.types.Context` is imported directly, no fallback)

## Development

```bash
pip install -e ".[dev]"
pre-commit install
pre-commit run --all-files
pytest   # needs CKAN installed (CI: ckan/ckan-dev images), but no CKAN config, DB, Solr or Redis
```

Extension entry point: `aiembeddings=ckanext.aiembeddings.plugin:AiembeddingsPlugin`

Releases: `bumpver update --patch|--minor|--major` on `main`; the pushed tag triggers CI, which publishes to PyPI via Trusted Publishing.

## Conventions

- Config keys: `ckanext.aiembeddings.<key>`, env vars in CKAN Docker images: `CKANINI__CKANEXT__AIEMBEDDINGS__<KEY>`
- New config options must be declared in `plugin.declare_config_options` (the declared default wins over `config.get(..., default)`)
- `ssl_verify` defaults to `true`
- Internal CKAN action calls use `{"ignore_auth": True}` context
- External HTTP calls use `AIEMBEDDINGS_CKAN_TOKEN` for authentication
- Milvus vectors are keyed by `dataset_id` (and optionally `source`) for filtering
- Lint (pre-commit: black, isort, pyupgrade, flake8, bandit, pylint; line length 100):
  - logging with lazy `%s` args, no f-strings
  - legacy findings via targeted inline disables (`broad-exception-caught`, `too-many-arguments`, `redefined-builtin` for `id`/`format`/`filter`, `unused-argument` for CKAN interface signatures)
- Tests: pytest only (no `unittest.TestCase`)
