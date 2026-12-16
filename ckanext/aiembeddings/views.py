"""Flask blueprint and views for the aiembeddings CKAN extension."""

import json

from ckan.common import _, current_user
from ckan.lib import base
from ckan.plugins import toolkit
from ckan.types import Context
from flask import Blueprint, request
from flask.views import MethodView

from ckanext.aiembeddings import db
from ckanext.aiembeddings.helpers import aiembeddings_service_available, aiembeddings_show_tools

log = __import__("logging").getLogger(__name__)


def _get_sync_status(context, dataset_id):
    """Get metadata sync task status for a dataset."""
    try:
        task = toolkit.get_action("task_status_show")(
            context,
            {
                "entity_id": dataset_id,
                "task_type": "aiembeddings",
                "key": "aiembeddings_sync",
            },
        )
        sync_info = {
            "state": task.get("state", ""),
            "last_updated": task.get("last_updated", ""),
            "error": task.get("error", ""),
        }
        value = task.get("value", "{}")
        try:
            job_id = json.loads(value).get("job_id")
        except (ValueError, TypeError):
            job_id = None
        if job_id:
            db_job = db.get_job(job_id)
            if db_job and db_job.get("logs"):
                sync_info["logs"] = db_job["logs"]
        return sync_info
    except toolkit.ObjectNotFound:
        return None
    except Exception:  # pylint: disable=broad-exception-caught
        return None


blueprint = Blueprint("aiembeddings", __name__)


class AiembeddingsView(MethodView):
    """Dataset page for triggering and showing embedding of resources."""

    def post(self, id: str):  # pylint: disable=redefined-builtin
        """Queue embedding or deletion of the selected resources, then redirect to the GET view."""
        try:
            context: Context = {
                "user": current_user.name,
                "auth_user_obj": current_user,
            }
            pkg_dict = toolkit.get_action("package_show")(context, {"id": id})
            log.debug(pkg_dict["id"])
            if "chunk/embed" in request.form:
                to_upload = request.form.getlist("resid")
                log.debug("resource ids to upload: %s", to_upload)
                if to_upload:
                    toolkit.get_action("aiembeddings_update")(
                        context, {"pkg_id": pkg_dict["id"], "resource_ids": to_upload}
                    )
            elif "delete" in request.form:
                to_upload = request.form.getlist("resid")
                toolkit.get_action("aiembeddings_delete")(
                    context,
                    {"pkg_id": pkg_dict["id"], "resource_ids": to_upload},
                )
        except toolkit.ObjectNotFound:
            base.abort(404, "Dataset not found")
        except toolkit.NotAuthorized:
            base.abort(403, _("Not authorized to see this page"))

        return toolkit.redirect_to("aiembeddings.aiembeddings", id=id)

    def get(self, id: str):  # pylint: disable=redefined-builtin
        """Render the embedding status page for the dataset's matching resources."""
        pkg_dict = {}
        context: Context = {"user": current_user.name, "auth_user_obj": current_user}
        try:
            pkg_dict = toolkit.get_action("package_show")(context, {"id": id})
            md_files = [res for res in pkg_dict["resources"] if aiembeddings_show_tools(res)]
            # log.debug(pdf_ressources)
            if md_files:
                status = toolkit.get_action("aiembeddings_update_status")(
                    context, {"md_files": md_files}
                )
            else:
                status = {}

            sync_status = _get_sync_status(context, pkg_dict["id"])
        except toolkit.ObjectNotFound:
            base.abort(404, "Dataset not found")
        except toolkit.NotAuthorized:
            base.abort(403, _("Not authorized to see this page"))

        pdf_ressources = [res for res in pkg_dict["resources"] if aiembeddings_show_tools(res)]

        return base.render(
            "aiembeddings/status.html",
            extra_vars={
                "pkg_dict": pkg_dict,
                "resources": pdf_ressources,
                "status": status,
                "sync_status": sync_status,
                "service_status": aiembeddings_service_available(),
                "refresh_rate": 10,
            },
        )


class StatusView(MethodView):
    """JSON endpoint returning the embedding status of a dataset's resources."""

    def get(self, id: str):  # pylint: disable=redefined-builtin
        """Return the dataset and its embedding status with log entries annotated for display."""
        pkg_dict = {}
        context: Context = {"user": current_user.name, "auth_user_obj": current_user}
        try:
            pkg_dict = toolkit.get_action("package_show")(context, {"id": id})
            md_files = [res for res in pkg_dict["resources"] if aiembeddings_show_tools(res)]
            # log.debug(pdf_ressources)
            if md_files:
                status = toolkit.get_action("aiembeddings_update_status")(
                    context, {"md_files": md_files}
                )
            else:
                status = {}
            if "logs" in status.keys():
                for index, item in enumerate(status["logs"]):
                    # status["logs"][index]["timestamp"] = (
                    #     core_helpers.time_ago_from_timestamp(item["timestamp"])
                    # )
                    if item["level"] == "DEBUG":
                        status["logs"][index]["alertlevel"] = "info"
                        status["logs"][index]["icon"] = "bug-slash"
                        status["logs"][index]["class"] = "success"
                    elif item["level"] == "INFO":
                        status["logs"][index]["alertlevel"] = "info"
                        status["logs"][index]["icon"] = "check"
                        status["logs"][index]["class"] = "success"
                    else:
                        status["logs"][index]["alertlevel"] = "error"
                        status["logs"][index]["icon"] = "exclamation"
                        status["logs"][index]["class"] = "failure"
        except toolkit.ObjectNotFound:
            base.abort(404, "Dataset not found")
        except toolkit.NotAuthorized:
            base.abort(403, _("Not authorized to see this page"))
        sync_status = _get_sync_status(context, pkg_dict["id"])
        return {"pkg_dict": pkg_dict, "status": status, "sync_status": sync_status}


blueprint.add_url_rule(
    "/dataset/<id>/aiembeddings",
    view_func=AiembeddingsView.as_view("aiembeddings"),
)
blueprint.add_url_rule(
    "/dataset/<id>/aiembeddings/status",
    view_func=StatusView.as_view("status"),
)


def get_blueprint():
    """Return the aiembeddings Flask blueprint."""
    return blueprint
