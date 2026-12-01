"""Backend helpers for chunking, embedding, file transfer and Milvus vector operations."""

import hashlib
import json
import logging
import os
import re
from contextlib import contextmanager
from io import BytesIO
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import requests
from ckan.plugins import plugin_loaded, toolkit
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from werkzeug.datastructures import FileStorage

# Configuration constants
CKAN_URL = toolkit.config.get("ckan.site_url", "http://localhost:5000")
SSL_VERIFY = toolkit.asbool(toolkit.config.get("ckanext.aiembeddings.ssl_verify", True))
CHUNK_SIZE = 16 * 1024  # 16kb

# Timeout configuration
DEFAULT_TIMEOUT = 300  # 5 minutes
DOWNLOAD_TIMEOUT = 600  # 10 minutes for downloads
UPLOAD_TIMEOUT = 600  # 10 minutes for uploads
EMBEDDING_TIMEOUT = 1800  # 30 minutes for embeddings

log = logging.getLogger(__name__)

if not SSL_VERIFY:
    requests.packages.urllib3.disable_warnings()


class EmbeddingError(Exception):
    """Base exception for embedding errors"""


class ChunkingError(EmbeddingError):
    """Exception for chunking errors"""


class VectorError(EmbeddingError):
    """Exception for vector operations"""


def create_session_with_timeout() -> requests.Session:
    """Creates a requests Session with retry strategy and timeouts."""
    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "POST", "PUT", "DELETE", "OPTIONS", "TRACE"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


@contextmanager
def managed_session():
    """Context Manager for session management"""
    session = create_session_with_timeout()
    try:
        yield session
    finally:
        session.close()


def prepare_headers(api_key: str) -> dict[str, str]:
    """Prepares HTTP headers with API key."""
    headers = {}
    if api_key:
        if ":" in api_key:
            header, key = api_key.split(":", 1)
        else:
            header, key = "Authorization", api_key
        headers[header] = key
    return headers


def sanitize_string(s: str) -> str:
    """Sanitizes a string to only contain letters, numbers, and underscores."""
    return re.sub(r"\W+", "_", s)


def datasetid_to_int64(dataset_id: str) -> int:
    """Converts dataset ID to int64 hash."""
    hash_object = hashlib.sha256(str(dataset_id).encode())
    hash_bytes = hash_object.digest()
    return int.from_bytes(hash_bytes, byteorder="big", signed=False)


def find_first_matching_dict(
    dicts: list[dict[str, Any]], match_dict: dict[str, str]
) -> dict[str, Any] | None:
    """Finds the first dictionary matching the search criteria."""
    for d in dicts:
        if all(d.get(k, "").strip('"') == v.strip('"') for k, v in match_dict.items()):
            return d
    return None


def find_matching_dicts(
    dicts: list[dict[str, Any]], match_dict: dict[str, str]
) -> list[dict[str, Any]]:
    """Finds all dictionaries matching the search criteria."""
    result = []
    for d in dicts:
        if all(d.get(k, "").strip('"') == v.strip('"') for k, v in match_dict.items()):
            result.append(d)
    return result


def resource_search(
    context: dict[str, Any], dataset_id: str = "", first_only: bool = True, **kwargs
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """
    Searches for resources in a dataset based on criteria.

    Args:
        context: CKAN context
        dataset_id: Dataset ID
        first_only: Return only first match
        **kwargs: Search criteria

    Returns:
        Matching resource(s) or None
    """
    if not dataset_id:
        return None

    try:
        dataset = toolkit.get_action("package_show")(context, {"id": dataset_id})

        # Only use non-empty values for search criteria
        match_criteria = {k: v for k, v in kwargs.items() if v}

        if not match_criteria:
            return None

        resources = dataset.get("resources", [])

        if first_only:
            return find_first_matching_dict(resources, match_criteria)
        return find_matching_dicts(resources, match_criteria)

    except Exception as e:  # pylint: disable=broad-exception-caught
        log.error("Error searching resources in dataset %s: %s", dataset_id, e)
        return None


def chunk_text(
    res_id: str,
    chunking_api: str,
    api_key: str = "",
    token_limit: int = 0,
    timeout: int = DEFAULT_TIMEOUT,
) -> tuple[str, bytes]:
    """
    Extracts and chunks text from documents.

    Args:
        res_id: Resource ID
        chunking_api: Chunking API URL
        api_key: API key
        token_limit: Token limit for chunking
        timeout: Request timeout

    Returns:
        Tuple of (filename, content)

    Raises:
        ChunkingError: On chunking errors
    """
    try:
        resource = toolkit.get_action("resource_show")({"ignore_auth": True}, {"id": res_id})

        with managed_session() as session:
            headers = prepare_headers(api_key)
            headers.update({"Content-Type": "application/json", "accept": "application/json"})

            j_data = {
                "markdown_url": resource["url"],
                "limit": token_limit,
                "authorization": api_key,
            }

            result = session.post(
                chunking_api,
                json=j_data,
                headers=headers,
                verify=SSL_VERIFY,
                timeout=timeout,
            )
            result.raise_for_status()

            json_name = f"{resource['name'].rsplit('.', 1)[0]}.chunks"
            return json_name, result.content

    except requests.exceptions.RequestException as e:
        raise ChunkingError(f"Chunking request failed: {e}") from e
    except Exception as e:
        raise ChunkingError(f"Chunking error: {e}") from e


def chunk_embedding(
    res_id: str, embedding_api: str, api_key: str = "", timeout: int = EMBEDDING_TIMEOUT
) -> tuple[str, bytes, str]:
    """
    Creates embeddings from chunks.

    Args:
        res_id: Resource ID
        embedding_api: Embedding API URL
        api_key: API key
        timeout: Request timeout

    Returns:
        Tuple of (filename, embedding_data, model)

    Raises:
        EmbeddingError: On embedding errors
    """
    try:
        resource = toolkit.get_action("resource_show")({"ignore_auth": True}, {"id": res_id})

        _filename, file_data = download_file(resource["url"], api_key=api_key)
        j_data = json.loads(file_data)

        with managed_session() as session:
            headers = prepare_headers(api_key)
            headers.update({"Content-Type": "application/json", "accept": "application/json"})

            result = session.post(
                embedding_api,
                json=j_data,
                headers=headers,
                verify=SSL_VERIFY,
                timeout=timeout,
            )
            result.raise_for_status()

            json_name = f"{resource['name'].rsplit('.', 1)[0]}.embedding"
            res_j = json.loads(result.content)
            return json_name, json.dumps(res_j["embeddings"]).encode(), res_j["model"]

    except requests.exceptions.RequestException as e:
        raise EmbeddingError(f"Embedding request failed: {e}") from e
    except Exception as e:
        raise EmbeddingError(f"Embedding error: {e}") from e


def embedding_upload(
    resource: dict[str, Any], url: str, api_key: str = "", timeout: int = UPLOAD_TIMEOUT
) -> bool:
    """
    Uploads embeddings for a resource.

    Args:
        resource: CKAN resource dictionary
        url: Upload URL
        api_key: API key
        timeout: Upload timeout

    Returns:
        True on success

    Raises:
        EmbeddingError: On upload errors
    """
    try:
        with managed_session() as session:
            headers = prepare_headers(api_key)

            response = session.get(
                resource["url"], headers=headers, verify=SSL_VERIFY, timeout=timeout
            )
            response.raise_for_status()

            files = {
                "file": (
                    resource["name"],
                    response.text,
                    resource["mimetype"],
                    {"Expires": "0"},
                )
            }

            upload_response = session.post(url, files=files, verify=SSL_VERIFY, timeout=timeout)
            upload_response.raise_for_status()

            log.debug("Embedding uploaded for %s", resource["name"])
            return True

    except requests.exceptions.RequestException as e:
        raise EmbeddingError(f"Embedding upload failed: {e}") from e
    except Exception as e:
        raise EmbeddingError(f"Embedding upload error: {e}") from e


def create_field_storage(filename: str, filedata_io: BytesIO, mime_type: str) -> FileStorage:
    """Creates a Flask FileStorage object."""
    return FileStorage(stream=filedata_io, filename=filename, content_type=mime_type)


def file_upload(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    dataset_id: str,
    filename: str,
    filedata: BytesIO | bytes,
    res_id: str | None = None,
    format: str = "",  # pylint: disable=redefined-builtin
    extras: dict[str, Any] | None = None,
    mime_type: str = "text/csv",
) -> dict[str, Any]:
    """
    Uploads a file as CKAN resource using CKAN actions instead of REST API.

    Args:
        dataset_id: Dataset ID
        filename: Filename
        filedata: File content
        res_id: Optional existing resource ID for update
        format: File format
        extras: Additional metadata
        mime_type: MIME type

    Returns:
        CKAN resource dictionary

    Raises:
        EmbeddingError: On upload errors
    """
    if not dataset_id:
        raise EmbeddingError("Dataset ID is required")

    if not filename:
        raise EmbeddingError("Filename is required")

    try:
        log.debug("Upload call: %s", filename)

        # Create BytesIO if bytes were passed
        if isinstance(filedata, bytes):
            filedata = BytesIO(filedata)
        elif not isinstance(filedata, BytesIO):
            raise EmbeddingError("filedata must be BytesIO or bytes")

        # Create FileStorage
        file_storage = create_field_storage(filename, filedata, mime_type)

        # Prepare upload data
        data_dict = {
            "package_id": dataset_id,
            "name": filename,
            "upload": file_storage,
        }

        if format:
            data_dict["format"] = format

        # Add extras
        if extras:
            data_dict.update(extras)

        # Use CKAN actions instead of REST API
        context = {"ignore_auth": True}

        if res_id:
            data_dict["id"] = res_id
            log.debug("Resource patch: %s", filename)
            result = toolkit.get_action("resource_patch")(context, data_dict)
        else:
            log.debug("Resource create: %s", filename)
            result = toolkit.get_action("resource_create")(context, data_dict)

        log.debug("File %s uploaded: %s", filename, result.get("id", "unknown ID"))
        return result

    except Exception as e:
        raise EmbeddingError(f"Upload error for {filename}: {e}") from e


def expand_url(base: str, url: str) -> str:
    """Expands relative URLs to absolute URLs."""
    try:
        parsed_url = urlparse(url)
        if parsed_url.scheme in ["https", "http"]:
            return url
        return urljoin(base, url)
    except Exception as e:  # pylint: disable=broad-exception-caught
        log.warning("Error expanding URL: %s", e)
        return url


def download_file(
    url: str, api_key: str = "", timeout: int = DOWNLOAD_TIMEOUT
) -> tuple[str, str | bytes]:
    """
    Downloads a file (local or remote).

    Args:
        url: File URL
        api_key: Optional API key
        timeout: Download timeout

    Returns:
        Tuple: (filename, content)

    Raises:
        EmbeddingError: On download errors
    """
    try:
        if url.startswith("file://"):
            # Local file
            path = urlparse(url).path
            filename = os.path.basename(unquote(path))

            if not os.path.exists(path):
                raise EmbeddingError(f"Local file not found: {path}")

            with open(path, "rb") as f:
                content = f.read()
            return filename, content

        # Remote file
        with managed_session() as session:
            headers = prepare_headers(api_key)

            response = session.get(
                url,
                headers=headers,
                stream=True,
                verify=SSL_VERIFY,
                timeout=timeout,
            )
            response.raise_for_status()

            # Extract filename from headers or URL
            filename = "downloaded_file"
            if "Content-Disposition" in response.headers:
                disposition = response.headers["Content-Disposition"]
                if "filename=" in disposition:
                    filename = disposition.split("filename=")[-1].strip("\"'")
            else:
                filename = os.path.basename(urlparse(url).path) or "downloaded_file"

            return filename, response.content

    except requests.exceptions.Timeout as e:
        raise EmbeddingError(f"Download timeout after {timeout}s for {url}") from e
    except requests.exceptions.RequestException as e:
        raise EmbeddingError(f"Request error downloading {url}: {e}") from e
    except OSError as e:
        raise EmbeddingError(f"Filesystem error: {e}") from e


def milvus_create_collection(
    milvus_url: str,
    name: str,
    milvus_token: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> bytes:
    """Creates a Milvus collection."""
    with managed_session() as session:
        headers = prepare_headers(f"Bearer:{milvus_token}" if milvus_token else "")
        headers.update({"Content-Type": "application/json", "accept": "application/json"})

        j_data = {
            "collectionName": name,
            "primaryFieldName": "id",
            "idType": "Int64",
            "vectorFieldName": "vector",
            "dimension": 896,
            "metric_type": "L2",
            "autoId": True,
        }

        result = session.post(
            f"{milvus_url}/v2/vectordb/collections/create",
            json=j_data,
            headers=headers,
            verify=SSL_VERIFY,
            timeout=timeout,
        )
        result.raise_for_status()
        return result.content


def milvus_check_collection(
    milvus_url: str,
    name: str,
    milvus_token: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> bool:
    """Checks if a Milvus collection exists."""
    with managed_session() as session:
        headers = prepare_headers(f"Bearer:{milvus_token}" if milvus_token else "")
        headers.update({"Content-Type": "application/json", "accept": "application/json"})

        j_data = {"collectionName": name}

        result = session.post(
            f"{milvus_url}/v2/vectordb/collections/has",
            json=j_data,
            headers=headers,
            verify=SSL_VERIFY,
            timeout=timeout,
        )
        result.raise_for_status()

        j_data = result.json()
        log.debug("Collection check result: %s", j_data)
        return j_data["data"]["has"]


def milvus_delete_vectors(
    milvus_url: str,
    collection_name: str,
    filter: str,  # pylint: disable=redefined-builtin
    milvus_token: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Deletes vectors from Milvus collection."""
    with managed_session() as session:
        headers = prepare_headers(f"Bearer:{milvus_token}" if milvus_token else "")

        j_data = {"collectionName": collection_name, "filter": filter}

        if not milvus_url:
            milvus_url = toolkit.config.get("ckanext.aiembeddings.milvus_url", "")

        result = session.post(
            f"{milvus_url}/v2/vectordb/entities/delete",
            json=j_data,
            headers=headers,
            verify=SSL_VERIFY,
            timeout=timeout,
        )
        result.raise_for_status()
        return result.json()


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def upload_vector_entity(
    milvus_url: str,
    collection_name: str,
    vectors: list[list[float]],
    chunks_url: str,
    chunks_list: list[str],
    meta_data: dict[str, Any],
    pkg_id: str,
    res_id: str,
    milvus_token: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any] | None:
    """
    Uploads vector entities to Milvus collection.

    Args:
        milvus_url: Milvus URL
        collection_name: Collection name
        vectors: List of vectors
        chunks_url: Chunks URL
        chunks_list: List of chunks
        meta_data: Metadata
        pkg_id: Package ID
        res_id: Resource ID
        milvus_token: Milvus token
        timeout: Request timeout

    Returns:
        Result dictionary or None
    """
    if not vectors:
        return None
    try:
        with managed_session() as session:
            headers = prepare_headers(f"Bearer:{milvus_token}" if milvus_token else "")
            headers.update({"Content-Type": "application/json", "accept": "application/json"})

            # Prepare metadata for each chunk
            meta_list = []
            offset = 0
            for chunk in chunks_list:
                vector_meta = meta_data.copy()

                # Create highlight view URL if plugin available
                if plugin_loaded("markdown_view"):
                    start = offset
                    end = offset + len(chunk)
                    vector_meta["start"] = start
                    vector_meta["end"] = end

                    view_url = CKAN_URL + toolkit.url_for(
                        "markdown_view.highlight",
                        pkg_id=pkg_id,
                        id=res_id,
                        start=start,
                        end=end,
                    )
                    vector_meta["view_url"] = view_url
                    offset = end

                meta_list.append(vector_meta)

            # Prepare data for upload
            data = [
                {
                    **{
                        "vector": vector,
                        "chunk_id": i,
                        "chunks": chunks_url,
                    },
                    **meta_list[i],
                }
                for i, vector in enumerate(vectors)
            ]

            log.debug("Uploading %s vectors", len(data))

            # Upload in batches of 100
            result = None
            for i in range(0, len(data), 100):
                batch = data[i : i + 100]
                j_data = {"collectionName": collection_name, "data": batch}

                log.info("Uploading batch %s", i // 100 + 1)
                result = session.post(
                    f"{milvus_url}/v2/vectordb/entities/insert",
                    json=j_data,
                    headers=headers,
                    verify=SSL_VERIFY,
                    timeout=timeout,
                )
                result.raise_for_status()

            return result.json() if result else None

    except requests.exceptions.RequestException as e:
        raise VectorError(f"Vector upload failed: {e}") from e
    except Exception as e:
        raise VectorError(f"Vector upload error: {e}") from e
