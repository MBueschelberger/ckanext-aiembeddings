"""Background jobs for AI Embeddings: chunking, embedding, Milvus upload and status callbacks."""

import datetime
import io
import json
import logging
import mimetypes
import pathlib
import zipfile
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

import requests
from ckan import model
from ckan.plugins import toolkit
from requests.adapters import HTTPAdapter
from rq import get_current_job
from urllib3.exceptions import MaxRetryError
from urllib3.util.retry import Retry

from ckanext.aiembeddings import backend, db

# Configuration constants
CKAN_URL = toolkit.config.get("ckan.site_url")
AIEMBEDDINGS_CKAN_TOKEN = toolkit.config.get("ckanext.aiembeddings.ckan_token")
MILVUS_URL = toolkit.config.get("ckanext.aiembeddings.milvus_url")
MILVUS_TOKEN = toolkit.config.get("ckanext.aiembeddings.milvus_token")
CHUNKING_URL = toolkit.config.get("ckanext.aiembeddings.chunking_url")
EMBED_URL = toolkit.config.get("ckanext.aiembeddings.embed_url")
SSL_VERIFY = toolkit.asbool(toolkit.config.get("ckanext.aiembeddings.ssl_verify", True))
COLLECTION_NAME = backend.sanitize_string(
    toolkit.config.get("ckanext.aiembeddings.collection_name", "default")
).lower()

# Timeout configuration
REQUEST_TIMEOUT = 300  # 5 minutes for individual requests
PROCESSING_TIMEOUT = 1800  # 30 minutes for processing
UPLOAD_TIMEOUT = 600  # 10 minutes for uploads
TOKEN_LIMIT = int(toolkit.config.get("ckanext.aiembeddings.token_limit", 450))

# Retry configuration
RETRY_TOTAL = 3
RETRY_BACKOFF_FACTOR = 1
RETRY_STATUS_CODES = [429, 500, 502, 503, 504]

if not SSL_VERIFY:
    requests.packages.urllib3.disable_warnings()


class AIEmbeddingsError(Exception):
    """Base exception for AI Embeddings errors"""


class ProcessingTimeoutError(AIEmbeddingsError):
    """Exception for processing timeouts"""


class UploadError(AIEmbeddingsError):
    """Exception for upload errors"""


class ConfigurationError(AIEmbeddingsError):
    """Exception for configuration errors"""


class MilvusError(AIEmbeddingsError):
    """Exception for Milvus operations"""


def create_session_with_timeout() -> requests.Session:
    """
    Creates a requests Session with retry strategy and timeouts.

    Returns:
        requests.Session: Configured session
    """
    session = requests.Session()
    retry_strategy = Retry(
        total=RETRY_TOTAL,
        backoff_factor=RETRY_BACKOFF_FACTOR,
        status_forcelist=RETRY_STATUS_CODES,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


@contextmanager
def managed_session_and_logger(job_id: str, job_dict: dict[str, Any]):
    """
    Context Manager for session and logger management.

    Args:
        job_id: Job ID
        job_dict: Job data dictionary

    Yields:
        Tuple[session, logger]: CKAN Session and Logger
    """
    session = model.meta.create_local_session()
    handler = StoringHandler(job_id, job_dict)
    logger = logging.getLogger(job_id)

    try:
        # Logger setup
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.DEBUG)

        yield session, logger

    finally:
        # Cleanup
        logger.removeHandler(handler)
        session.close()


@contextmanager
def database_connection():
    """Context manager for a database connection that commits on success.

    SQLAlchemy 2 no longer autocommits, so a plain ``connect()`` would roll the writes back
    on close.
    """
    with db.ENGINE.begin() as conn:
        yield conn


def update_job_status(
    callback_url: str,
    job_dict: dict[str, Any],
    status: str,
    error_msg: str | None = None,
) -> None:
    """
    Updates job status via callback.

    Args:
        callback_url: Callback URL
        job_dict: Job data
        status: New status ('running', 'complete', 'error')
        error_msg: Optional error message
    """
    job_dict["status"] = status
    if error_msg:
        job_dict["error"] = error_msg

    try:
        callback_aiembeddings_hook(callback_url, api_key=AIEMBEDDINGS_CKAN_TOKEN, job_dict=job_dict)
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Log callback error, but don't stop the entire job
        logging.getLogger().error("Callback error: %s", e)


def validate_configuration() -> None:
    """
    Validates required configuration.

    Raises:
        ConfigurationError: If configuration is invalid
    """
    if not CHUNKING_URL:
        raise ConfigurationError(
            "No service for text chunking configured! "
            "Please set CKANINI__CKANEXT__AIEMBEDDINGS_CHUNKING_URL"
        )
    if not EMBED_URL:
        raise ConfigurationError(
            "No service for text embedding configured! "
            "Please set CKANINI__CKANEXT__AIEMBEDDINGS_EMBED_URL"
        )


def load_resource_and_package(res_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Load resource and its package.

    Args:
        res_id: Resource ID

    Returns:
        Tuple: (resource_dict, package_dict)

    Raises:
        AIEmbeddingsError: If resource cannot be loaded
    """
    try:
        source_res = toolkit.get_action("resource_show")({"ignore_auth": True}, {"id": res_id})
        package_res = toolkit.get_action("package_show")(
            {"ignore_auth": True}, {"id": source_res["package_id"]}
        )
        return source_res, package_res
    except Exception as e:
        raise AIEmbeddingsError(f"Error loading resource {res_id}: {e}") from e


def process_chunking(
    res_id: str,
    dataset_id: str,
    source_res: dict[str, Any],
    context: dict[str, Any],
    logger: logging.Logger,
) -> tuple[str, str]:
    """
    Process text chunking for the resource.

    Args:
        res_id: Resource ID
        dataset_id: Dataset ID
        source_res: Source resource data
        context: CKAN context
        logger: Logger instance

    Returns:
        Tuple: (chunks_url, filename)

    Raises:
        ProcessingTimeoutError: On timeout
        AIEmbeddingsError: On processing errors
    """
    try:
        logger.info("Starting chunking for resource: %s", res_id)
        filename, filedata = backend.chunk_text(
            res_id,
            CHUNKING_URL,
            api_key=AIEMBEDDINGS_CKAN_TOKEN,
            token_limit=TOKEN_LIMIT,
        )
        logger.debug("Chunking Response: %s", filename)

        # Upload chunks file
        res = backend.resource_search(context, dataset_id=dataset_id, name=filename)
        res_id_chunks = res["id"] if res else None

        res = backend.file_upload(
            dataset_id=dataset_id,
            filename=filename,
            filedata=filedata,
            res_id=res_id_chunks,
            format="json",
            mime_type="application/json",
            extras={
                "hadPrimarySource": source_res["url"],
                "chunk_size": str(backend.CHUNK_SIZE),
                "wasGeneratedBy": CHUNKING_URL,
            },
        )
        chunks_url = res.get("url")
        logger.info("Upload %s to dataset %s successful", filename, dataset_id)
        chunk_list = json.loads(filedata.decode()).get("chunks")
        return chunks_url, filename, chunk_list

    except Exception as e:
        raise AIEmbeddingsError(f"Chunking processing error: {e}") from e


def process_embedding(
    chunks_res_id: str,
    dataset_id: str,
    source_res: dict[str, Any],
    context: dict[str, Any],
    logger: logging.Logger,
) -> tuple[bytes, str, str]:
    """
    Process embedding for the chunks.

    Args:
        chunks_res_id: Chunks resource ID
        dataset_id: Dataset ID
        source_res: Source resource data
        context: CKAN context
        logger: Logger instance

    Returns:
        Tuple: (filedata, filename, embed_model)

    Raises:
        AIEmbeddingsError: On processing errors
    """
    try:
        logger.info("Starting embedding for chunks: %s", chunks_res_id)
        filename, filedata, embed_model = backend.chunk_embedding(
            chunks_res_id,
            EMBED_URL,
            api_key=AIEMBEDDINGS_CKAN_TOKEN,
        )
        logger.debug("Embedding Response: %s", filename)

        # Look up existing embedding resource for update (not deletion)
        res = backend.resource_search(context, dataset_id=dataset_id, name=filename)
        res_id_embed = res["id"] if res else None

        # Upload embeddings file
        res = backend.file_upload(
            dataset_id=dataset_id,
            filename=filename,
            filedata=filedata,
            res_id=res_id_embed,
            format="json",
            mime_type="application/json",
            extras={
                "hadPrimarySource": source_res["url"],
                "title": source_res.get("title", ""),
                "embedingModel": embed_model,
                "wasGeneratedBy": EMBED_URL,
                "milvusUrl": MILVUS_URL,
                "milvusCollection": COLLECTION_NAME,
            },
        )

        logger.info("Upload %s to dataset %s successful", filename, dataset_id)
        return filedata, filename, embed_model

    except Exception as e:
        raise AIEmbeddingsError(f"Embedding processing error: {e}") from e


def ensure_milvus_collection(logger: logging.Logger) -> None:
    """
    Ensure Milvus collection exists.

    Args:
        logger: Logger instance

    Raises:
        MilvusError: If collection operations fail
    """
    if not MILVUS_URL:
        return

    try:
        milvus_check = backend.milvus_check_collection(
            milvus_url=MILVUS_URL,
            name=COLLECTION_NAME,
            milvus_token=MILVUS_TOKEN,
        )
    except MaxRetryError as e:
        raise MilvusError(f"Milvus connection error: {e}") from e

    if milvus_check:
        logger.info("Collection %s exists", COLLECTION_NAME)
    else:
        collection_create = backend.milvus_create_collection(
            milvus_url=MILVUS_URL,
            milvus_token=MILVUS_TOKEN,
            name=COLLECTION_NAME,
        )
        logger.info("Created collection %s: %s", COLLECTION_NAME, collection_create)


def create_vector_metadata(
    source_res: dict[str, Any],
    package_res: dict[str, Any],
    dataset_id: str,
    dataset_url: str,
) -> dict[str, Any]:
    """
    Create metadata for vector upload.

    Args:
        source_res: Source resource data
        package_res: Package data
        dataset_id: Dataset ID
        dataset_url: Dataset URL

    Returns:
        Dict: Vector metadata
    """
    vector_meta = {
        "dataset_id": dataset_id,
        "dataset_url": dataset_url,
        "resource_id": source_res["id"],
        "source": source_res["url"],
        "title": source_res.get("title", ""),
        "author": source_res.get("author", package_res.get("author", "")) or "",
        "description": source_res.get("description") or package_res.get("notes", "no description"),
        "owner": package_res["creator_user_id"],
        "groups": [group["name"] for group in package_res["groups"]],
        "organization": (
            package_res["organization"].get("id") if package_res.get("organization") else None
        ),
        "private": "true" if package_res["private"] else "false",
    }

    # Add extras if available
    if package_res and "extras" in package_res:
        vector_meta.update({item["key"]: item["value"] for item in package_res["extras"]})

    return vector_meta


def upload_vectors_to_milvus(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    filedata: bytes,
    chunks_url: str,
    chunks_list: list[str],
    vector_meta: dict[str, Any],
    package_res: dict[str, Any],
    source_res: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """
    Upload vectors to Milvus.

    Args:
        filedata: Embedding data
        chunks_url: URL to chunks
        chunks_list: List of the chunk strings,
        vector_meta: Metadata for vectors
        package_res: Package data
        source_res: Source resource data
        logger: Logger instance

    Raises:
        MilvusError: If upload fails
    """
    try:
        vector_list = json.loads(filedata.decode())
        result = backend.upload_vector_entity(
            milvus_url=MILVUS_URL,
            collection_name=COLLECTION_NAME,
            vectors=vector_list,
            chunks_url=chunks_url,
            chunks_list=chunks_list,
            meta_data=vector_meta,
            pkg_id=package_res["name"],
            res_id=source_res["id"],
            milvus_token=MILVUS_TOKEN,
        )
        logger.info("Milvus upload result: %s", result)

    except Exception as e:
        raise MilvusError(f"Vector upload error: {e}") from e


def perform_main_processing(  # pylint: disable=R0913,R0917,R0914
    context: dict[str, Any],
    dataset_id: str,
    dataset_url: str,
    res_id: str,
    callback_url: str,
    job_dict: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """
    Perform the main processing workflow.

    Args:
        context: CKAN context
        dataset_id: Dataset ID
        dataset_url: Dataset URL
        res_id: Resource ID
        callback_url: Callback URL
        job_dict: Job data
        logger: Logger instance
    """
    # Load resource and package
    source_res, package_res = load_resource_and_package(res_id)
    job_dict["job_info"]["files"] = [source_res.get("url")]

    # Process chunking
    chunks_url, chunks_filename, chunks_list = process_chunking(
        res_id, dataset_id, source_res, context, logger
    )
    update_job_status(callback_url, job_dict, "running")

    # Process embedding
    chunks_res_id = backend.resource_search(context, dataset_id=dataset_id, name=chunks_filename)[
        "id"
    ]
    # resource = toolkit.get_action("resource_show")(
    #         {"ignore_auth": True}, {"id": res_id}
    #     )

    #     filename, file_data = download_file(resource["url"], api_key=api_key)
    #     j_data = json.loads(file_data)
    filedata, _embed_filename, _embed_model = process_embedding(
        chunks_res_id, dataset_id, source_res, context, logger
    )
    update_job_status(callback_url, job_dict, "running")

    # Upload to Milvus if configured
    if MILVUS_URL:
        logger.info("Uploading vectors to %s collection %s", MILVUS_URL, COLLECTION_NAME)
        ensure_milvus_collection(logger)
        update_job_status(callback_url, job_dict, "running")

        # Delete existing vectors before insert to prevent duplicates
        delete_filter = f'dataset_id == "{dataset_id}" ' f'and source == "{source_res["url"]}"'
        deletion_result = backend.milvus_delete_vectors(
            milvus_url=MILVUS_URL,
            collection_name=COLLECTION_NAME,
            filter=delete_filter,
            milvus_token=MILVUS_TOKEN,
        )
        logger.info(f"Deleted existing vectors before insert: {deletion_result}")

        vector_meta = create_vector_metadata(source_res, package_res, dataset_id, dataset_url)
        upload_vectors_to_milvus(
            filedata,
            chunks_url,
            chunks_list,
            vector_meta,
            package_res,
            source_res,
            logger,
        )


def initialize_job_data(
    dataset_url: str, dataset_id: str, res_id: str, last_updated: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Initialize job metadata and dictionary.

    Args:
        dataset_url: Dataset URL
        dataset_id: Dataset ID
        res_id: Resource ID
        last_updated: Timestamp of last update

    Returns:
        Tuple: metadata dict and job_dict
    """
    metadata = {
        "ckan_url": CKAN_URL,
        "pkg_id": dataset_id,
        "resource_id": res_id,
        "task_created": last_updated,
        "original_url": dataset_url,
        "files": [],
    }
    job_info = {"files": []}
    job_dict = {"metadata": metadata, "status": "running", "job_info": job_info}
    return metadata, job_dict


def update(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    dataset_url: str,
    dataset_id: str,
    res_id: str,
    callback_url: str,
    last_updated: str,
) -> str | None:
    """
    Main function for AI embeddings processing with improved error handling.

    Args:
        dataset_url: Dataset URL
        dataset_id: Dataset ID
        res_id: Resource ID
        callback_url: Callback URL for status updates
        last_updated: Timestamp of last update

    Returns:
        Optional[str]: "error" on errors, None on success
    """
    # Initialize job data
    _metadata, job_dict = initialize_job_data(dataset_url, dataset_id, res_id, last_updated)

    try:
        job_id = get_current_job().id
        db.init()

        with managed_session_and_logger(job_id, job_dict) as (session, logger):
            context = {"session": session, "ignore_auth": True}

            # Initial callback and validation
            update_job_status(callback_url, job_dict, "running")
            validate_configuration()

            # Perform main processing
            perform_main_processing(
                context, dataset_id, dataset_url, res_id, callback_url, job_dict, logger
            )

            logger.info("Job completed, results at %s", dataset_id)
            update_job_status(callback_url, job_dict, "complete")
            return None

    except (
        ProcessingTimeoutError,
        UploadError,
        AIEmbeddingsError,
        ConfigurationError,
        MilvusError,
    ) as e:
        logger.error("Processing error: %s", e)
        update_job_status(callback_url, job_dict, "error", str(e))
        return "error"
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("Unexpected error: %s", e)
        update_job_status(callback_url, job_dict, "error", f"Unexpected error: {e}")
        return "error"

    finally:
        # Cleanup
        try:
            db.ENGINE.dispose()
        except Exception:  # nosec B110 # pylint: disable=broad-exception-caught
            pass  # best-effort engine cleanup must not mask the job result


def update_sync_task_status(  # pylint: disable=unused-argument
    dataset_id: str, job_id: str, state: str, error: str | None = None
) -> None:
    """Update the task_status entry for a metadata sync job."""
    try:
        task = toolkit.get_action("task_status_show")(
            {"ignore_auth": True},
            {"entity_id": dataset_id, "task_type": "aiembeddings", "key": "aiembeddings_sync"},
        )
        task["state"] = state
        task["last_updated"] = str(datetime.datetime.utcnow())
        if error:
            task["error"] = error
        toolkit.get_action("task_status_update")({"ignore_auth": True}, task)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.getLogger().error("Failed to update sync task status: %s", e)


def sync_metadata(  # pylint: disable=too-many-locals
    dataset_url: str,
    dataset_id: str,
    callback_url: str,  # pylint: disable=unused-argument
    last_updated: str,
) -> str | None:
    """
    Sync dataset metadata to Milvus without re-embedding.

    Queries all existing vectors for the dataset from Milvus and re-inserts
    them with fresh metadata from CKAN.
    """
    _metadata, job_dict = initialize_job_data(
        dataset_url, dataset_id, res_id="metadata_sync", last_updated=last_updated
    )

    try:
        job_id = get_current_job().id
        db.init()

        with managed_session_and_logger(job_id, job_dict) as (_session, logger):
            update_sync_task_status(dataset_id, job_id, "running")

            if not MILVUS_URL:
                logger.info("No Milvus URL configured, skipping metadata sync")
                update_sync_task_status(dataset_id, job_id, "complete")
                return None

            package_res = toolkit.get_action("package_show")(
                {"ignore_auth": True}, {"id": dataset_id}
            )

            source_resources = [
                res
                for res in package_res.get("resources", [])
                if "hadPrimarySource" not in res and "wasGeneratedBy" not in res
            ]

            if not source_resources:
                logger.info("No source resources found, skipping metadata sync")
                update_sync_task_status(dataset_id, job_id, "complete")
                return None

            ensure_milvus_collection(logger)

            source_res = source_resources[0]
            vector_meta = create_vector_metadata(source_res, package_res, dataset_id, dataset_url)

            logger.info("Syncing metadata for dataset %s", dataset_id)
            result = backend.milvus_update_dataset_metadata(
                milvus_url=MILVUS_URL,
                collection_name=COLLECTION_NAME,
                dataset_id=dataset_id,
                new_metadata=vector_meta,
                milvus_token=MILVUS_TOKEN,
            )
            if result:
                logger.info("Metadata sync result: %s", result)
            else:
                logger.info("No vectors found in Milvus for dataset %s", dataset_id)

            logger.info("Metadata sync completed")
            update_sync_task_status(dataset_id, job_id, "complete")
            db.mark_job_as_completed(job_id, data={"type": "metadata_sync"})
            return None

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.getLogger().error("Metadata sync error: %s", e)
        update_sync_task_status(dataset_id, job_id, "error", str(e))
        return "error"

    finally:
        try:
            db.ENGINE.dispose()
        except Exception:  # nosec B110 # pylint: disable=broad-exception-caught
            pass  # best-effort engine cleanup must not mask the job result


def get_url(action: str) -> str:
    """Get url for ckan action"""
    if not urlsplit(CKAN_URL).scheme:
        ckan_url = "http://" + CKAN_URL.lstrip("/")
    else:
        ckan_url = CKAN_URL.rstrip("/")
    return f"{ckan_url}/api/3/action/{action}"


def callback_aiembeddings_hook(result_url: str, api_key: str, job_dict: dict[str, Any]) -> bool:
    """
    Sends job status to CKAN callback with timeout.

    Args:
        result_url: Callback URL
        api_key: API key
        job_dict: Job data

    Returns:
        bool: True on success
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        header, key = ("Authorization", api_key) if ":" not in api_key else api_key.split(":", 1)
        headers[header] = key

    try:
        session = create_session_with_timeout()
        result = session.post(
            result_url,
            data=json.dumps(job_dict, cls=DatetimeJsonEncoder),
            verify=SSL_VERIFY,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        return result.status_code == requests.codes.ok

    except requests.exceptions.RequestException as e:
        logging.getLogger().error("Callback error: %s", e)
        return False


def upload_zip_contents(
    context: dict[str, Any], zip_file: zipfile.ZipFile, dataset_id: str
) -> dict[str, Any]:
    """
    Upload ZIP file contents as individual resources.

    Args:
        context: CKAN context
        zip_file: ZIP file object
        dataset_id: Dataset ID

    Returns:
        Dict: Mapping of filenames to resource info
    """
    result = {}
    file_list = zip_file.filelist

    for file in file_list:
        try:
            file_stream = io.BytesIO(zip_file.read(file.filename))
            p = pathlib.Path(file.filename)
            mimetype, _ = mimetypes.guess_type(p.name)

            # Check if resource exists
            res = backend.resource_search(context, dataset_id=dataset_id, name=p.name)
            res_id = res["id"] if res else None

            # Upload file
            res_up = backend.file_upload(
                dataset_id=dataset_id,
                filename=p.name,
                filedata=file_stream,
                res_id=res_id,
                format=mimetype.rsplit("/", 1)[0] if mimetype else None,
                mime_type=mimetype,
            )

            result[file.filename] = {
                "zip_path": p,
                "res": res_up["result"],
                "mimetype": mimetype,
            }

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.getLogger().error("Error uploading %s: %s", file.filename, e)

    return result


class StoringHandler(logging.Handler):
    """Handler for storing log records in database."""

    def __init__(self, task_id: str, input_data: dict[str, Any]):
        super().__init__()
        self.task_id = task_id
        self.input = input_data

    def emit(self, record: logging.LogRecord) -> None:
        """Store log record in database with error handling."""
        try:
            with database_connection() as conn:
                conn.execute(
                    db.LOGS_TABLE.insert().values(
                        job_id=self.task_id,
                        timestamp=datetime.datetime.utcnow(),
                        message=str(record.getMessage()),
                        level=str(record.levelname),
                        module=str(record.module),
                        funcName=str(record.funcName),
                        lineno=record.lineno,
                    )
                )
        except Exception as e:  # pylint: disable=broad-exception-caught
            # Logging errors should not stop the main process
            print(f"Error saving log: {e}")


class DatetimeJsonEncoder(json.JSONEncoder):
    """Custom JSON encoder for datetime objects."""

    def default(self, o: Any) -> Any:
        """Serialize datetime objects as ISO 8601 strings."""
        if isinstance(o, datetime.datetime):
            return o.isoformat()
        return super().default(o)
