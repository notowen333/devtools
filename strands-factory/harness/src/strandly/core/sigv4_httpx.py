"""SigV4 signing for outbound httpx requests, for MCP servers behind AWS IAM auth.

An AgentCore Gateway with the ``AWS_IAM`` authorizer accepts a request signed by a role it trusts,
not a bearer token. The Streamable HTTP MCP transport takes an ``httpx.Auth``; this one signs each
request with the process's ambient AWS credentials (the runtime's execution role).
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.session import Session


class SigV4HttpxAuth(httpx.Auth):
    """Signs each request with SigV4 using botocore's ambient credential chain.

    SigV4 hashes the body into the signature, so httpx buffers it first (``requires_request_body``).
    """

    requires_request_body = True

    def __init__(self, service: str, region: str) -> None:
        self._service = service
        self._region = region
        self._session = Session()

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, Any, None]:
        credentials = self._session.get_credentials()
        aws_request = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.content,
            headers=dict(request.headers),
        )
        SigV4Auth(credentials, self._service, self._region).add_auth(aws_request)
        request.headers.update(dict(aws_request.headers))
        yield request
