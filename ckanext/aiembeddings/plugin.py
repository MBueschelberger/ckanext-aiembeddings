"""CKAN plugin entry point for ckanext-aiembeddings.

Registers configuration, actions, auth functions, template helpers and blueprints,
submits matching resources for chunking/embedding on create/update/URL change and
deletes their vectors from Milvus when a resource is deleted.
"""

import logging
import os
from typing import Any

import ckan.plugins as p
from ckan import model
from ckan.common import CKANConfig
from ckan.config.declaration import Declaration, Key
from ckan.types import Context

from ckanext.aiembeddings import backend, db, helpers, views
from ckanext.aiembeddings.logic import action, auth

log = logging.getLogger(__name__)


class AiembeddingsPlugin(p.SingletonPlugin):
    """CKAN plugin that submits resources for embedding and exposes its actions and views."""

    p.implements(p.IConfigurer)
    p.implements(p.IConfigDeclaration)
    p.implements(p.IActions)
    p.implements(p.IAuthFunctions)
    p.implements(p.IResourceUrlChange)
    p.implements(p.IResourceController, inherit=True)
    p.implements(p.IPackageController, inherit=True)
    p.implements(p.ITemplateHelpers)
    p.implements(p.IBlueprint)

    def update_config(self, config: CKANConfig):
        """Check required config, register templates and assets and initialise the db."""
        required_keys = ""  # include ckan.ini entities to test for here space separated
        for key in required_keys.split():
            if config.get(key) is None:
                # check if in envars
                env_str = "CKANINI__" + key.replace(".", "__").upper()
                if not os.environ.get(env_str, None):
                    raise RuntimeError(
                        f"Required configuration option {key} not found in ckan.ini or ENVARS."
                    )
        self.config = config  # pylint: disable=attribute-defined-outside-init
        p.toolkit.add_template_directory(config, "templates")
        p.toolkit.add_resource("assets", "aiembeddings")
        db.init()

    # IConfigDeclaration

    def declare_config_options(self, declaration: Declaration, key: Key):
        """Declare the ckanext.aiembeddings.* config options and their defaults."""
        declaration.annotate("AIembeddings")
        group = key.ckanext.aiembeddings
        declaration.declare_bool(group.ssl_verify, True)
        declaration.declare(group.db_url, p.toolkit.config.get("sqlalchemy.url"))
        declaration.declare(group.ckan_token, "")
        declaration.declare(group.chunking_url, "")
        declaration.declare(group.embed_url, "")
        declaration.declare(group.milvus_url, "")
        declaration.declare(group.collection_name, "localhost")
        declaration.declare(group.default_formats, "markdown")
        declaration.declare(group.job_timeout, 1800)
        declaration.declare(group.token_limit, 450)

    # IResourceUrlChange

    def notify(self, resource: model.Resource):
        """Resubmit a resource for embedding when its URL changes."""
        context: Context = {"ignore_auth": True}
        resource_dict = p.toolkit.get_action("resource_show")(
            context,
            {
                "id": resource.id,
            },
        )
        self._sumbit_to_embedding(context, resource_dict)

    # IResourceController

    def after_resource_create(self, context: Context, resource_dict: dict[str, Any]):
        """Submit a newly created resource for embedding."""
        self._sumbit_to_embedding(context, resource_dict)

    def before_resource_delete(
        self, context: Any, resource: Any, resources: Any  # pylint: disable=unused-argument
    ):
        """Delete the resource's vectors from Milvus before the resource is deleted."""
        resource_dict = p.toolkit.get_action("resource_show")(
            context,
            {
                "id": resource["id"],
            },
        )
        if "milvusUrl" in resource_dict.keys() and "milvusCollection" in resource_dict.keys():
            # log.debug(f"plugin._delete_vectors got {resource_dict}")
            self._delete_vectors(resource_dict)

    def after_resource_update(self, context: Context, resource: Any):
        """Resubmit an updated resource for embedding."""
        self._sumbit_to_embedding(context, resource)

    def _delete_vectors(self, resource_dict: dict[str, Any]):
        dataset_id = resource_dict["package_id"]
        source_url = resource_dict["hadPrimarySource"]
        deletion_result = backend.milvus_delete_vectors(
            milvus_url=resource_dict["milvusUrl"],
            collection_name=resource_dict["milvusCollection"],
            filter=f'dataset_id == "{dataset_id}" and source == "{source_url}"',
            milvus_token=p.toolkit.config.get("ckanext.aiembeddings.milvus_token"),
        )
        status = deletion_result["code"]
        if status == 0:
            data = deletion_result.get("data", {})
            count = data.get("deleteCount", 0)
            log.info(
                "deleted %s existing vectors for dataset %s and source %s",
                count,
                dataset_id,
                source_url,
            )
        else:
            log.warning(
                "deletion of existing vectors for dataset %s and source %s failed with %s: %s",
                dataset_id,
                source_url,
                status,
                deletion_result,
            )

    # IPackageController

    def after_dataset_update(self, context: Context, pkg_dict: dict[str, Any]):
        """Enqueue a Milvus metadata sync after a dataset has been updated.

        Skipped if the update was caused by the extension's own maintenance of its derived
        resources (flagged via ``backend.SKIP_METADATA_SYNC_CONTEXT_KEY`` in the context).
        """
        if context.get(backend.SKIP_METADATA_SYNC_CONTEXT_KEY):
            log.debug(
                "after_dataset_update for dataset %s caused by internal resource change, "
                "skipping metadata sync",
                pkg_dict.get("id", "unknown"),
            )
            return
        log.info("after_dataset_update triggered for dataset %s", pkg_dict.get("id", "unknown"))
        context = {"model": model, "ignore_auth": True}
        try:
            p.toolkit.get_action("aiembeddings_sync_metadata")(
                context,
                {"pkg_id": pkg_dict["id"]},
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            log.error("Failed to enqueue metadata sync for dataset %s: %s", pkg_dict["id"], e)

    def after_dataset_delete(  # pylint: disable=unused-argument
        self, context: Context, pkg_dict: dict[str, Any]
    ):
        """Delete all Milvus vectors of a dataset after it has been deleted."""
        dataset_id = pkg_dict.get("id")
        if not dataset_id:
            return
        log.info("after_dataset_delete triggered for dataset %s", dataset_id)
        try:
            count = backend.delete_vectors_for_dataset(dataset_id)
            log.info("Deleted %s vectors for deleted dataset %s", count, dataset_id)
        except Exception as e:  # pylint: disable=broad-exception-caught
            log.error("Failed to delete vectors for dataset %s: %s", dataset_id, e)

    def _sumbit_to_embedding(self, context, resource_dict: dict[str, Any]):
        # log.debug(context)
        context = {"model": model, "ignore_auth": True, "defer_commit": True}
        submit = helpers.aiembeddings_show_tools(resource_dict)
        if not submit:
            return
        try:
            # log.debug(
            #     "Submitting resource {0}".format(resource_dict["id"])
            #     + " to aiembeddings_update"
            # )
            p.toolkit.get_action("aiembeddings_update")(
                context,
                {
                    "pkg_id": resource_dict["package_id"],
                    "resource_ids": [
                        resource_dict["id"],
                    ],
                },
            )

        except p.toolkit.ValidationError as e:
            # If Extraction API is offline want to catch error instead
            # of raising otherwise resource save will fail with 500
            log.critical(e)
        return

    # IActions

    def get_actions(self):
        """Return the actions provided by this extension."""
        actions = action.get_actions()
        return actions

    # IAuthFunctions

    def get_auth_functions(self):
        """Return the auth functions provided by this extension."""
        return auth.get_auth_functions()

    # ITemplateHelpers

    def get_helpers(self):
        """Return the template helpers provided by this extension."""
        return helpers.get_helpers()

    # IBlueprint

    def get_blueprint(self):
        """Return the Flask blueprint provided by this extension."""
        return views.get_blueprint()
