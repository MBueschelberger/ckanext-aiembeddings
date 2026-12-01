# ckanext-aiembeddings

[![CI](https://github.com/MBueschelberger/ckanext-aiembeddings/actions/workflows/ci.yml/badge.svg)](https://github.com/MBueschelberger/ckanext-aiembeddings/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ckanext-aiembeddings)](https://pypi.org/project/ckanext-aiembeddings/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

A CKAN extension that prepares documents for semantic search and AI applications.

Whenever a resource with a matching format (by default: Markdown) is created or updated, the
extension enqueues a background job that:

1. sends the document to a configurable **chunking service** and stores the chunks as a JSON
   resource in the dataset,
2. sends the chunks to a configurable **embedding service** and stores the embeddings as a JSON
   resource in the dataset,
3. inserts the vectors together with dataset metadata into a **Milvus** collection (optional,
   only if a Milvus URL is configured).

When a resource is deleted, its vectors are removed from Milvus. A new tab in the dataset view
(`/dataset/<id>/aiembeddings`) shows the processing status and lets users trigger embeddings
manually.

## Requirements

| CKAN version    | Compatible?   |
| --------------- | ------------- |
| 2.9 and earlier | no            |
| 2.10            | yes           |
| 2.11            | yes           |

- Python 3.10 or newer
- CKAN background jobs worker (`ckan jobs worker`) running
- A chunking HTTP endpoint and an embedding HTTP endpoint
- Optional: Milvus with REST API v2 (`/v2/vectordb/...`). The collection is created
  automatically (vector dimension 896, dynamic fields enabled).

## Installation

1. Activate your CKAN virtual environment, for example:

   ```bash
   . /usr/lib/ckan/default/bin/activate
   ```

2. Install the extension from PyPI:

   ```bash
   pip install ckanext-aiembeddings
   ```

3. Add `aiembeddings` to the `ckan.plugins` setting in your CKAN config file
   (by default `/etc/ckan/default/ckan.ini`).

4. Restart CKAN and the background jobs worker.

### Development installation

```bash
git clone git@github.com:MBueschelberger/ckanext-aiembeddings.git
cd ckanext-aiembeddings
pip install -e ".[dev]"
pre-commit install
```

## Config settings

| Option | Default | Description |
| ------ | ------- | ----------- |
| `ckanext.aiembeddings.chunking_url` | `""` | URL of the chunking API endpoint |
| `ckanext.aiembeddings.embed_url` | `""` | URL of the embedding API endpoint |
| `ckanext.aiembeddings.milvus_url` | `""` | Base URL of the Milvus REST API. If empty, no vectors are written to Milvus |
| `ckanext.aiembeddings.milvus_token` | – | Bearer token for the Milvus REST API |
| `ckanext.aiembeddings.collection_name` | `localhost` | Name of the Milvus collection. Lower-cased and sanitized before use |
| `ckanext.aiembeddings.ckan_token` | `""` | API token used by background jobs. Without it, only public datasets can be processed |
| `ckanext.aiembeddings.db_url` | value of `sqlalchemy.url` | Database for the extension's job table |
| `ckanext.aiembeddings.default_formats` | `markdown` | Space-separated list of resource formats to process |
| `ckanext.aiembeddings.job_timeout` | `1800` | Seconds after which a pending task is considered stale |
| `ckanext.aiembeddings.ssl_verify` | `true` | Verify TLS certificates for outgoing requests. Set to `false` only for development setups with self-signed certificates |

In the official CKAN Docker images, every option can also be set as an environment variable using
the `CKANINI__` prefix, e.g.:

```bash
CKANINI__CKANEXT__AIEMBEDDINGS__CHUNKING_URL=https://chunking.example.org/api/chunk
CKANINI__CKANEXT__AIEMBEDDINGS__EMBED_URL=https://embedding.example.org/api/embed
CKANINI__CKANEXT__AIEMBEDDINGS__MILVUS_URL=https://milvus.example.org
CKANINI__CKANEXT__AIEMBEDDINGS__MILVUS_TOKEN=<MILVUS_TOKEN>
CKANINI__CKANEXT__AIEMBEDDINGS__COLLECTION_NAME=ckan
CKANINI__CKANEXT__AIEMBEDDINGS__CKAN_TOKEN=<BACKGROUND_JOBS_API_TOKEN>
CKANINI__CKANEXT__AIEMBEDDINGS__JOB_TIMEOUT=1800
CKANINI__CKANEXT__AIEMBEDDINGS__SSL_VERIFY=true
```

## Releasing

Versions follow `MAJOR.MINOR.PATCH` and are managed with [bumpver](https://github.com/mbarkhau/bumpver):

```bash
bumpver update --patch   # or --minor / --major
```

This updates `pyproject.toml`, commits, tags and pushes. The pushed tag triggers the CI workflow,
which builds the package and publishes it to PyPI via Trusted Publishing.

## Authors

- **Thomas Hanke** ([@ThHanke](https://github.com/ThHanke)) — main author

## Contributors

- **Rasmus Antons** ([@RasmusAntons](https://github.com/RasmusAntons))

## Maintainers

- **Matthias Büschelberger** ([@MBueschelberger](https://github.com/MBueschelberger))

## License

This project is licensed under the GNU Affero General Public License v3.0 or later —
see [LICENSE](LICENSE).
