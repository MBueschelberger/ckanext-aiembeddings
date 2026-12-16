"""Authorization functions for the aiembeddings CKAN extension."""

import ckan.plugins as p
from ckan.logic.auth.get import task_status_show

log = __import__("logging").getLogger(__name__)


def aiembeddings_auth(context, data_dict, privilege="package_update"):
    """Check the given CKAN privilege for the dataset referenced by ``data_dict["pkg_id"]``.

    Always succeeds if ``context["ignore_auth"]`` is set.
    """
    # if data_dict and "pkg_id" not in data_dict.keys():
    #     if data_dict.get("resource_ids") and isinstance(data_dict.get("resource_ids"),list):
    #         data_dict["id"] = data_dict.get("resource_ids")[0]
    if context.get("ignore_auth", False):
        return {"success": True}
    user = context.get("user")
    log.debug(data_dict)
    # authorized = p.toolkit.check_access(privilege, context, {'id': data_dict['pkg_id']})
    authorized = p.toolkit.check_access(privilege, context, {"id": data_dict["pkg_id"]})
    if not authorized:
        return {
            "success": False,
            "msg": p.toolkit._(
                f"User {str(user)} not authorized to update package {data_dict['pkg_id']}"
            ),
        }
    return {"success": True}


def aiembeddings_delete(context, data_dict):
    """Authorize deleting aiembeddings data (requires ``package_update``)."""
    return aiembeddings_auth(context, data_dict)


@p.toolkit.auth_allow_anonymous_access
def aiembeddings_search(context, data_dict):
    """Authorize searching aiembeddings data (requires ``resource_show``)."""
    return aiembeddings_auth(context, data_dict, "resource_show")


def aiembeddings_update(context, data_dict):
    """Authorize an aiembeddings update (``package_update`` or ``resource_update``)."""
    if "pkg_id" in data_dict.keys():
        privilege = "package_update"
    elif "resource" in data_dict.keys() and data_dict["resource"].get("package_id"):
        data_dict["id"] = data_dict["resource"].get("package_id")
        privilege = "package_update"
    else:
        privilege = "resource_update"
    return aiembeddings_auth(context, data_dict, privilege=privilege)


def aiembeddings_update_status(context, data_dict):
    """Authorize reading aiembeddings status (delegates to ``task_status_show``)."""
    return task_status_show(context, data_dict)


def aiembeddings_sync_metadata(context, data_dict):
    """Authorize syncing dataset metadata to Milvus (requires ``package_update``)."""
    return aiembeddings_auth(context, data_dict)


def aiembeddings_cleanup(context, data_dict):  # pylint: disable=unused-argument
    """Authorize the orphaned-vector cleanup; only sysadmins (or ignore_auth) may run it."""
    if context.get("ignore_auth", False):
        return {"success": True}
    user = context.get("auth_user_obj")
    if user and user.sysadmin:
        return {"success": True}
    return {"success": False, "msg": "Only sysadmins can run cleanup"}


def get_auth_functions():
    """Return the auth functions provided by this extension."""
    return {
        "aiembeddings_delete": aiembeddings_delete,
        "aiembeddings_update": aiembeddings_update,
        "aiembeddings_update_status": aiembeddings_update_status,
        "aiembeddings_search": aiembeddings_search,
        "aiembeddings_sync_metadata": aiembeddings_sync_metadata,
        "aiembeddings_cleanup": aiembeddings_cleanup,
    }
