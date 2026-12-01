"""Template helpers for the aiembeddings CKAN extension."""

import re

import requests
from ckan.plugins import toolkit


def aiembeddings_service_available():
    """Return True if the configured Milvus REST endpoint responds with an acceptable status."""
    milvus_url = toolkit.config.get("ckanext.aiembeddings.milvus_url")
    if not milvus_url:
        return False  # If EXTRACT_URL is not set, return False
    milvus_token = toolkit.config.get("ckanext.aiembeddings.milvus_token")
    headers = {"Content-Type": "application/json", "accept": "application/json"}
    if milvus_token:
        headers["Authorization"] = f"Bearer {milvus_token}"
    try:
        # Perform a HEAD request (lightweight check) to see if the service responds
        response = requests.get(milvus_url + "/v1/vector/collections", headers=headers, timeout=5)
        # True if the URL is reachable and returns a valid status code
        return (200 <= response.status_code < 400) or response.status_code == 405
    except requests.RequestException:
        # If there's any issue (timeout, connection error, etc.)
        return False


def common_member(a, b):
    """Return True if any truthy element of ``a`` is contained in ``b``."""
    return any(i in b for i in a if i)


def aiembeddings_show_tools(resource):
    """Return True if the resource format matches one of the configured default formats."""
    if "format" in resource.keys() and resource["format"]:
        format_parts = re.split("/|;", resource["format"].lower().replace(" ", ""))
        if common_member(
            format_parts,
            toolkit.config.get("ckanext.aiembeddings.default_formats").split(),
        ):
            return True
    return False


def aiembeddings_query_url(pkg_dict):
    """Return the vector store query URL for the given dataset."""
    url = f"http://vectorstore.de/#/dataset/{pkg_dict['id']}/query"
    return url


def get_helpers():
    """Return the template helpers provided by this extension."""
    return {
        "aiembeddings_show_tools": aiembeddings_show_tools,
        "aiembeddings_query_url": aiembeddings_query_url,
    }
