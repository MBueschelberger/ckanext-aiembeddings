"""CKAN action functions of ckanext-aiembeddings.

Provides actions to enqueue, delete and track AI embeddings background jobs.
"""

import datetime
import json
import logging
from typing import Any

import sqlalchemy as sa
from ckan import model
from ckan.lib.jobs import DEFAULT_QUEUE_NAME
from ckan.plugins import toolkit
from dateutil.parser import isoparse as parse_iso_date
from dateutil.parser import parse as parse_date

from ckanext.aiembeddings import backend, db
from ckanext.aiembeddings.tasks import sync_metadata, update

if toolkit.check_ckan_version("2.10"):
    from ckan.types import Context  # pylint: disable=ungrouped-imports
else:

    class Context(dict):
        """Fallback Context type for CKAN versions older than 2.10."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)


JOB_TIMEOUT = int(toolkit.config.get("ckanext.aiembeddings.job_timeout", 1800))

DEFAULT_FORMATS = toolkit.config.get("ckanext.aiembeddings.formats", "").lower().split()
if not DEFAULT_FORMATS:
    DEFAULT_FORMATS = [
        "pdf",
    ]

log = logging.getLogger(__name__)


def ready_for_task(context: Context, res_id: str, status: dict) -> bool:
    """Manage AI embeddings tasks based on their state and timeout.

    Args:
        context (Context): CKAN Context for authorization and actions.
        res_id (str): The resource ID for which the task is managed.
        status (dict): Status dictionary containing job info.
    Returns:
        bool: Indicates if the task was successfully managed (started, canceled, or no action).
    """
    try:
        existing_task = toolkit.get_action("task_status_show")(
            {},
            {
                "entity_id": res_id,
                "task_type": "aiembeddings",
                "key": "aiembeddings",
            },
        )
    except Exception:  # pylint: disable=broad-exception-caught
        existing_task = None
    log.debug(existing_task)
    assume_task_stale_after = datetime.timedelta(seconds=JOB_TIMEOUT)
    if existing_task:
        if existing_task.get("state") != "complete":
            updated = parse_iso_date(existing_task["last_updated"]).astimezone(
                datetime.timezone.utc
            )
            time_since_last_updated = datetime.datetime.now(datetime.timezone.utc) - updated

            log.info("%s ?<> %s", time_since_last_updated, assume_task_stale_after)

            if time_since_last_updated < assume_task_stale_after:
                log.info(
                    "A pending task was found %s, and it is %s old. Limit is %s.",
                    existing_task["id"],
                    time_since_last_updated,
                    assume_task_stale_after,
                )
                return False  # pending task not timeouted, not ready
            log.info(
                "An old pending task was found %s for this resource, trying to stop it",
                existing_task["id"],
            )
            try:
                toolkit.get_action("task_status_delete")(context, {"id": existing_task["id"]})
                existing_task = None
            except Exception as e:  # pylint: disable=broad-exception-caught
                log.debug("Exception job deletion: %s", e)
        else:
            # delete completed jobs
            toolkit.get_action("task_status_delete")(context, {"id": existing_task["id"]})
            existing_task = None
    if status.get("job_id", None) and not existing_task:
        if db.get_job(status["job_id"]):
            log.debug(
                "Trying to delete job with id %s from AIembeddings database", status["job_id"]
            )
            db.delete_job(status["job_id"])
    log.debug("No Active task")
    return True  # no active task


def aiembeddings_delete(context: Context, data_dict: dict[str, Any]) -> dict[str, Any]:
    """Delete the accompanying Aiembeddings resources

    Args:
        context (Context): CKAN Context that is passed to authorization and action functions
            containing some computed variables.
        data_dict (dict): Dict contains any data posted by the user to CKAN, eg. any fields
            they've completed in a web form they're submitting or any JSON fields they've
            posted to the API.

    Returns:
        _type_: Resource Id the aiembeddings graph is deleted for if successful,
            or empty dict if not.
    """
    toolkit.check_access("aiembeddings_delete", context, data_dict)

    dataset_id = toolkit.get_or_bust(data_dict, "pkg_id")
    try:
        pkg_dict = toolkit.get_action("package_show")(context, {"id": dataset_id})
    except (toolkit.ObjectNotFound, toolkit.NotAuthorized):
        log.error("cant get package with id: %s, maybe not authorized?", dataset_id)
        return False
    res_ids = toolkit.get_or_bust(data_dict, "resource_ids")
    md_files = [res for res in pkg_dict["resources"] if res["id"] in res_ids]
    status = toolkit.get_action("aiembeddings_update_status")(context, {"md_files": md_files})
    md_file_urls = [md_file["url"] for md_file in md_files]
    if ready_for_task(context, dataset_id, status):
        if md_file_urls:
            # Deleting derived resources must not trigger a metadata sync via
            # after_dataset_update; copy so the caller's context stays untouched.
            delete_context = dict(context, **{backend.SKIP_METADATA_SYNC_CONTEXT_KEY: True})
            for url in md_file_urls:
                resources = backend.resource_search(
                    context, dataset_id, first_only=False, hadPrimarySource=url
                )
                for resource in resources:
                    toolkit.get_action("resource_delete")(delete_context, resource)
        return True
    return False


def aiembeddings_update(context: Context, data_dict: dict[str, Any]) -> dict[str, Any]:
    """Starts an Update Task accompanying Aiembeddings Dataset

    Args:
        context (Context): CKAN Context that is passed to authorization and action functions
            containing some computed variables.
        data_dict (dict): Dict contains any data posted by the user to CKAN, eg. any fields
            they've completed in a web form they're submitting or any JSON fields they've
            posted to the API.

    Returns:
        dict[str, Any]: The resource the update task is started for
    """

    toolkit.check_access("aiembeddings_update", context, data_dict)

    dataset_id = toolkit.get_or_bust(data_dict, "pkg_id")
    try:
        pkg_dict = toolkit.get_action("package_show")(context, {"id": dataset_id})
    except (toolkit.ObjectNotFound, toolkit.NotAuthorized):
        log.error("cant get package with id: %s, maybe not authorized?", dataset_id)
        return False

    res_ids = toolkit.get_or_bust(data_dict, "resource_ids")
    md_files = [res for res in pkg_dict["resources"] if res["id"] in res_ids]
    status = toolkit.get_action("aiembeddings_update_status")(context, {"md_files": md_files})
    res = []
    if ready_for_task(context, dataset_id, status):
        log.debug(
            "aiembeddings_update started for dataset: %s and resources: %s", dataset_id, res_ids
        )
        for res_id in res_ids:
            res.append(
                enqueue_update(
                    context,
                    pkg_dict["name"],
                    pkg_dict["id"],
                    res_id,
                    operation="changed",
                )
            )
        log.debug("enqueue job: %s", res)
        return True
    return False


def enqueue_update(  # pylint: disable=unused-argument,too-many-locals
    context: Context, dataset_url: str, dataset_id: str, res_id: str, operation: str
) -> bool:
    """Enqueue a Update Task as Background Job

    Args:
        context (Context): CKAN Context for authorization and actions.
        dataset_url (str): Url of the dataset
        dataset_id (str): Dataset Id the resource is associated with
        res_id (str): Id of the resource to use
        operation (str): a string describing what has triggered the tasks, like update, create

    Raises:
        Exception: Object not found

    Returns:
        bool: True if the update job was successfully enqueued.
    """

    # skip task if the dataset is already queued
    queue = DEFAULT_QUEUE_NAME
    # Check if this resource is already in the process of being processed
    task = {
        "entity_id": res_id,
        "entity_type": "resource",
        "task_type": "aiembeddings",
        "last_updated": str(datetime.datetime.utcnow()),
        "state": "submitting",
        "key": "aiembeddings",
        "value": "{}",
        "error": "{}",
        "detail": "",
    }
    try:
        existing_task = toolkit.get_action("task_status_show")(
            {"ignore_auth": True},
            {"entity_id": res_id, "task_type": "aiembeddings", "key": "aiembeddings"},
        )
        assume_task_stale_after = datetime.timedelta(seconds=JOB_TIMEOUT)
        if existing_task.get("state") == "pending":
            updated = parse_iso_date(existing_task["last_updated"])
            time_since_last_updated = datetime.datetime.utcnow() - updated
            log.info("%s ?<> %s", time_since_last_updated, assume_task_stale_after)
            if time_since_last_updated > assume_task_stale_after:
                log.info(
                    "A pending task was found %r, but it is only %s hours old",
                    existing_task["id"],
                    time_since_last_updated,
                )
            else:
                log.info(
                    "A pending task was found %s for this resource, so "
                    "skipping this duplicate task",
                    existing_task["id"],
                )
                return False

        task["id"] = existing_task["id"]
    except toolkit.ObjectNotFound:
        pass

    callback_url = toolkit.url_for(
        "api.action", ver=3, logic_function="aiembeddings_hook", qualified=True
    )

    # add this dataset to the queue
    job = toolkit.enqueue_job(
        update,
        [dataset_url, dataset_id, res_id, callback_url, task["last_updated"]],
        title=f'aiembeddings {operation} "{dataset_id}" {dataset_url}',
        queue=queue,  # , timeout=JOB_TIMEOUT
    )
    # Store details of the job in the db
    try:
        db.add_pending_job(
            job.id,
            job_type=task["task_type"],
            metadata={"res_id": res_id},
            result_url=callback_url,
        )
    except sa.exc.IntegrityError as exc:
        raise Exception(  # pylint: disable=broad-exception-raised
            f"job_id {task['id']} already exists"
        ) from exc

    log.debug("Enqueued job %s to %s resource %s", job.id, operation, dataset_id)

    value = json.dumps({"job_id": job.id})
    task["value"] = value
    task["state"] = "pending"
    task["last_updated"] = str(datetime.datetime.utcnow())
    session = model.meta.create_local_session()
    try:
        toolkit.get_action("task_status_update")({"session": session, "ignore_auth": True}, task)
    finally:
        session.close()

    return True


def aiembeddings_hook(context: Context, data_dict: dict[str, Any]):
    """Update Aiembeddings Task Status called by backgroundjob running to update job information.

    Args:
        context (Context): CKAN Context that is passed to authorization and action functions
            containing some computed variables.
        data_dict (dict): Dict contains any data posted by the user to CKAN, eg. any fields
            they've completed in a web form they're submitting or any JSON fields they've
            posted to the API.
            Must include 'metadata', 'status', 'job_info' key values

    """

    metadata, status, job_info = toolkit.get_or_bust(data_dict, ["metadata", "status", "job_info"])

    res_id = toolkit.get_or_bust(metadata, "resource_id")
    pkg_id = toolkit.get_or_bust(metadata, "pkg_id")

    # Pass metadata, not data_dict, as it contains the resource id needed
    # on the auth checks
    # toolkit.check_access('aiembeddings_submit', context, metadata)

    task = toolkit.get_action("task_status_show")(
        context,
        {"entity_id": res_id, "task_type": "aiembeddings", "key": "aiembeddings"},
    )

    task["state"] = status
    task["last_updated"] = str(datetime.datetime.utcnow())
    task["error"] = data_dict.get("error")
    task["task_info"] = job_info
    resubmit = False
    log.debug("task update for entity_id %s with: %s", res_id, task)
    if status in ("complete", "running_but_viewable"):
        # Create default views for resource if necessary (only the ones that
        # require data to be in the DataStore)
        # resource_dict = toolkit.get_action('resource_show')(
        #     context, {'id': pkg_id})

        res_dict = toolkit.get_action("resource_show")(context, {"id": res_id})

        # Check if the uploaded file has been modified in the meantime
        if res_dict.get("last_modified") and metadata.get("task_created"):
            try:
                last_modified_datetime = parse_date(res_dict["last_modified"])
                task_created_datetime = parse_date(metadata["task_created"])
                if last_modified_datetime > task_created_datetime:
                    log.debug(
                        "Uploaded file more recent: %s > %s",
                        last_modified_datetime,
                        task_created_datetime,
                    )
                    resubmit = True
            except ValueError:
                pass
        # Check if the URL of the file has been modified in the meantime
        elif (
            res_dict.get("url")
            and metadata.get("original_url")
            and res_dict["url"] != metadata["original_url"]
        ):
            log.debug(
                "URLs are different: %s != %s",
                res_dict["url"],
                metadata["original_url"],
            )
            resubmit = True
        # mark job completed in db
        log.debug(task)

        if status == "complete":
            log.debug("job complete now update job db at: %s", task)
            job_id = json.loads(task["value"])["job_id"]
            db.mark_job_as_completed(job_id, data=job_info)

    context["ignore_auth"] = True
    toolkit.get_action("task_status_update")(context, task)

    if resubmit:
        log.debug("Resource %s has been modified, resubmitting to aiembeddings", res_id)
        toolkit.get_action("aiembeddings_update")(
            context,
            {
                "pkg_id": pkg_id,
                "resource_ids": [
                    res_id,
                ],
            },
        )


@toolkit.side_effect_free
def aiembeddings_update_status(context: Context, data_dict: dict[str, Any]) -> dict[str, Any]:
    """Get the status of a the transformation job for a certain resource.

    Args:
    context (Context): CKAN Context that is passed to authorization and action functions
        containing some computed variables.
    data_dict (dict): Dict contains any data posted by the user to CKAN, eg. any fields
        they've completed in a web form they're submitting or any JSON fields they've
        posted to the API.
        Must include 'pdfs' as list

    """
    toolkit.check_access("aiembeddings_update_status", context, data_dict)
    # pdfs = toolkit.get_or_bust(data_dict, "pdfs")
    md_files = data_dict.get("md_files", [])
    job_id = None
    status = {"tasks": {}}
    try:
        for md_file in md_files:
            task = toolkit.get_action("task_status_show")(
                context,
                {
                    "entity_id": md_file["id"],
                    "task_type": "aiembeddings",
                    "key": "aiembeddings",
                },
            )
            value = json.loads(task["value"])
            job_id = value.get("job_id")
            url = None
            try:
                error = json.loads(task["error"])
            except ValueError:
                # this happens occasionally, such as when the job times out
                error = task["error"]
            status["tasks"][job_id] = {
                "status": task["state"],
                "job_id": job_id,
                "job_url": url,
                "last_updated": task["last_updated"],
                "error": error,
                "info": str(task.keys()),
            }
            if job_id:
                # get logs from db
                db_job = db.get_job(job_id)

                if db_job and db_job.get("logs"):
                    # for log in db_job["logs"]:
                    #     if "timestamp" in log and isinstance(
                    #         log["timestamp"], datetime.datetime
                    #     ):
                    #         log["timestamp"] = log["timestamp"].isoformat()
                    status = dict(status, **db_job)
    except Exception as e:  # pylint: disable=broad-exception-caught
        status["error"] = f"{e}"

    return status


def aiembeddings_sync_metadata(context: Context, data_dict: dict[str, Any]) -> bool:
    """Sync dataset metadata to Milvus vectors without re-embedding.

    Triggered by after_dataset_update to keep Milvus metadata in sync
    with CKAN dataset metadata changes.

    Args:
        context: CKAN context
        data_dict: Must include 'pkg_id' (dataset ID)

    Returns:
        bool: True if sync job was enqueued
    """
    toolkit.check_access("aiembeddings_sync_metadata", context, data_dict)

    dataset_id = toolkit.get_or_bust(data_dict, "pkg_id")
    try:
        pkg_dict = toolkit.get_action("package_show")(context, {"id": dataset_id})
    except (toolkit.ObjectNotFound, toolkit.NotAuthorized):
        log.error("Cannot get package with id: %s", dataset_id)
        return False

    callback_url = toolkit.url_for(
        "api.action", ver=3, logic_function="aiembeddings_hook", qualified=True
    )

    queue = DEFAULT_QUEUE_NAME
    last_updated = str(datetime.datetime.utcnow())

    task = {
        "entity_id": dataset_id,
        "entity_type": "package",
        "task_type": "aiembeddings",
        "last_updated": last_updated,
        "state": "submitting",
        "key": "aiembeddings_sync",
        "value": "{}",
        "error": "{}",
        "detail": "",
    }

    try:
        existing_task = toolkit.get_action("task_status_show")(
            {"ignore_auth": True},
            {"entity_id": dataset_id, "task_type": "aiembeddings", "key": "aiembeddings_sync"},
        )
        task["id"] = existing_task["id"]
    except toolkit.ObjectNotFound:
        pass

    job = toolkit.enqueue_job(
        sync_metadata,
        [pkg_dict["name"], dataset_id, callback_url, last_updated],
        title=f'aiembeddings metadata_sync "{dataset_id}"',
        queue=queue,
    )

    log.debug("Enqueued metadata sync job %s for dataset %s", job.id, dataset_id)

    try:
        db.add_pending_job(
            job.id,
            job_type="aiembeddings",
            metadata={"pkg_id": dataset_id},
            result_url=callback_url,
        )
    except sa.exc.IntegrityError:
        log.warning("Job %s already exists in db", job.id)

    task["value"] = json.dumps({"job_id": job.id})
    task["state"] = "pending"
    task["last_updated"] = str(datetime.datetime.utcnow())
    session = model.meta.create_local_session()
    try:
        toolkit.get_action("task_status_update")({"session": session, "ignore_auth": True}, task)
    finally:
        session.close()

    return True


def aiembeddings_cleanup(  # pylint: disable=too-many-locals
    context: Context, data_dict: dict[str, Any]
) -> dict[str, Any]:
    """Find and remove orphaned vectors from Milvus.

    Compares dataset_ids in Milvus against CKAN and deletes vectors
    for datasets that no longer exist in CKAN.

    Args:
        context: CKAN context
        data_dict: Optional 'dry_run' (bool, default True)

    Returns:
        dict with 'orphaned' (list of removed dataset_ids) and 'deleted_count'
    """
    toolkit.check_access("aiembeddings_cleanup", context, data_dict)

    dry_run = data_dict.get("dry_run", True)

    milvus_url = toolkit.config.get("ckanext.aiembeddings.milvus_url", "")
    collection_name = backend.sanitize_string(
        toolkit.config.get("ckanext.aiembeddings.collection_name", "default")
    ).lower()
    milvus_token = toolkit.config.get("ckanext.aiembeddings.milvus_token")

    if not milvus_url:
        return {"orphaned": [], "deleted_count": 0, "error": "No Milvus URL configured"}

    if not backend.milvus_check_collection(
        milvus_url=milvus_url, name=collection_name, milvus_token=milvus_token
    ):
        return {"orphaned": [], "deleted_count": 0, "error": "Collection does not exist"}

    milvus_dataset_ids = backend.milvus_get_distinct_dataset_ids(
        milvus_url=milvus_url,
        collection_name=collection_name,
        milvus_token=milvus_token,
    )

    log.info("Found %s datasets in Milvus", len(milvus_dataset_ids))

    orphaned = []
    for dataset_id in milvus_dataset_ids:
        reason = None
        try:
            pkg = toolkit.get_action("package_show")({"ignore_auth": True}, {"id": dataset_id})
            if pkg.get("state") == "deleted":
                reason = "trashed"
        except toolkit.ObjectNotFound:
            reason = "purged"

        if reason:
            vectors = backend.milvus_query_vectors(
                milvus_url=milvus_url,
                collection_name=collection_name,
                filter=f'dataset_id == "{dataset_id}"',
                output_fields=["dataset_url", "title", "description"],
                milvus_token=milvus_token,
                limit=1,
            )
            info = {
                "dataset_id": dataset_id,
                "reason": reason,
                "dataset_url": vectors[0].get("dataset_url", "") if vectors else "",
                "title": vectors[0].get("title", "") if vectors else "",
                "description": vectors[0].get("description", "")[:200] if vectors else "",
            }
            orphaned.append(info)

    log.info("Found %s orphaned datasets in Milvus", len(orphaned))

    deleted_count = 0
    if not dry_run:
        for entry in orphaned:
            result = backend.milvus_delete_vectors(
                milvus_url=milvus_url,
                collection_name=collection_name,
                filter=f'dataset_id == "{entry["dataset_id"]}"',
                milvus_token=milvus_token,
            )
            count = result.get("data", {}).get("deleteCount", 0)
            deleted_count += count
            log.info("Deleted %s orphaned vectors for dataset %s", count, entry["dataset_id"])

    return {
        "orphaned": orphaned,
        "deleted_count": deleted_count,
        "dry_run": dry_run,
    }


@toolkit.chained_action
def dataset_purge(original_action, context: Context, data_dict: dict[str, Any]):
    """Chained side-effect: delete Milvus vectors before purging a dataset.

    IPackageController has no purge hook, so this uses chained_action
    to mirror the after_dataset_delete side-effect for purge operations.
    """
    dataset_id = data_dict.get("id")
    if dataset_id:
        try:
            count = backend.delete_vectors_for_dataset(dataset_id)
            if count:
                log.info("Pre-purge: deleted %s vectors for dataset %s", count, dataset_id)
        except Exception as e:  # pylint: disable=broad-exception-caught
            log.error("Pre-purge vector deletion failed for %s: %s", dataset_id, e)
    return original_action(context, data_dict)


def get_actions():
    """Return the action functions provided by this extension."""
    actions = {
        "aiembeddings_delete": aiembeddings_delete,
        "aiembeddings_update": aiembeddings_update,
        "aiembeddings_update_status": aiembeddings_update_status,
        "aiembeddings_hook": aiembeddings_hook,
        "aiembeddings_sync_metadata": aiembeddings_sync_metadata,
        "aiembeddings_cleanup": aiembeddings_cleanup,
        "dataset_purge": dataset_purge,
    }
    return actions
