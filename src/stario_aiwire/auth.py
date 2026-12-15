"""Credentials for the cloud hosts: bearer tokens, a token cache, Microsoft
Entra ID, Google service accounts and ADC, and AWS Signature Version 4.

Everything here is Stario client middleware (`Send -> Send`) or a function
that a middleware calls. `import stario_aiwire` does not load this module.

```python
from stario_aiwire import auth

azure = ai.azure("my-resource", token=auth.azure_token())   # what ai.azure() does without a key
signer = auth.aws_sigv4("us-east-1")                           # what ai.bedrock() does without a key
```

- `token(source)` sets `authorization: Bearer ...` on each request.
- `Cached(fetch)` keeps a token until 5 minutes before it expires.
- `azure_token()`, `google_token()`, `aws_credentials()`, `databricks_token()`
  find credentials the way the vendors' own SDKs do, and return a `Cached`.
- `aws_sigv4(region)` signs each attempt of a request.

Token requests go through a short-lived Stario `Client` on the library's
shared TLS context; pass `transport=` (an `AppTransport` in tests) to send
them elsewhere. The stdlib does the rest: `hmac`, `hashlib`, and RS256 in
pure Python.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import os
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote, unquote, urlencode, urlsplit

from stario.json import dumps as json_dumps
from stario.json import loads as json_loads

from stario_aiwire._errors import AIWireError

AZURE_SCOPE = "https://cognitiveservices.azure.com/.default"  # Azure OpenAI and Foundry
CLOUD_PLATFORM = "https://www.googleapis.com/auth/cloud-platform"
GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"
REFRESH_MARGIN = 300.0  # seconds before expiry when a cached token is fetched again

type TokenSource = str | Callable[[], str | Awaitable[str]]


class CredentialError(AIWireError):
    """No credentials were found, or a token endpoint refused them."""


# -- bearer tokens -----------------------------------------------------------------


def token(source: TokenSource) -> Callable[[Any], Any]:
    """Stario client middleware: `authorization: Bearer <token>` on each request.

    `source` is a token, or a function (sync or async) that returns the
    current one: a `Cached` from `azure_token()` or `google_token()`, or your
    own. The header is not set on a request a redirect took to another
    origin (`request.left_origin`), nor over an `authorization` the request
    already has.
    """

    def wrap(send: Any) -> Any:
        async def with_token(request: Any) -> Any:
            if not request.left_origin and "authorization" not in request.headers:
                value = source if isinstance(source, str) else source()
                if inspect.isawaitable(value):
                    value = await value
                request.headers.set("authorization", f"Bearer {value}")
            return await send(request)

        return with_token

    return wrap


class Cached[T]:
    """A value fetched once and kept until `margin` seconds before it expires.

    `fetch` (sync or async) returns `(value, expires_at)`: `expires_at` in
    Unix seconds, or `None` for a value that does not expire. Calling the
    `Cached` (`await cached()`) returns the value. Callers on one event loop
    that arrive while a fetch runs wait for that fetch: one fetch at a time.
    """

    def __init__(
        self,
        fetch: Callable[[], tuple[T, float | None] | Awaitable[tuple[T, float | None]]],
        *,
        margin: float = REFRESH_MARGIN,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.fetch = fetch
        self.margin = margin
        self.clock = clock
        self.expires_at: float | None = None
        self._value: T | None = None
        self._has_value = False
        self._lock: asyncio.Lock | None = None
        self._loop: Any = None

    def fresh(self) -> bool:
        """Whether the kept value is good for at least `margin` more seconds."""
        if not self._has_value:
            return False
        return self.expires_at is None or self.clock() < self.expires_at - self.margin

    def clear(self) -> None:
        """Forget the value: the next call fetches again."""
        self._has_value = False

    async def __call__(self) -> T:
        if not self.fresh():
            loop = asyncio.get_running_loop()
            if self._loop is not loop:  # an asyncio.Lock belongs to one loop
                self._lock, self._loop = asyncio.Lock(), loop
            assert self._lock is not None
            async with self._lock:
                if not self.fresh():
                    result = self.fetch()
                    if inspect.isawaitable(result):
                        result = await result
                    self._value, self.expires_at = result
                    self._has_value = True
        return self._value  # type: ignore[return-value]


async def _call(
    method: str,
    url: str,
    *,
    transport: Any = None,
    headers: Mapping[str, str] | None = None,
    data: Mapping[str, str] | None = None,
    timeout: float = 10.0,
    probe: bool = False,
) -> Any:
    """One request to a token endpoint: its JSON, or its text when it is not
    JSON. A status of 400 or more raises `CredentialError`. With `probe`, a
    failed connection or a timeout returns `None` (a metadata server that
    is not there)."""
    from stario.http.client import Client, ConnectError, Transport

    own = None
    if transport is None:
        from stario_aiwire._provider import _shared_tls

        own = transport = Transport(tls=_shared_tls())
    client = Client(timeout=timeout, transport=transport)
    try:
        try:
            response = await client.request(method, url, headers=headers, data=data)
        except (ConnectError, TimeoutError, OSError):
            if probe:
                return None
            raise
        text = response.text
        try:
            body: Any = json_loads(text) if text else None
        except ValueError:
            body = text
        if response.status_code >= 400:
            where = urlsplit(url).netloc
            raise CredentialError(
                f"{where} refused the token request: {response.status_code} {text[:300]}"
            )
        return body
    finally:
        await client.aclose()
        if own is not None:
            await own.aclose()


# -- Microsoft Entra ID ---------------------------------------------------------------


def azure_token(
    *,
    tenant_id: str | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
    scope: str = AZURE_SCOPE,
    transport: Any = None,
) -> Cached[str]:
    """A Microsoft Entra ID access token for Azure, kept and refreshed.

    With a tenant, client id and secret (arguments, or `AZURE_TENANT_ID`,
    `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`): the client-credentials flow at
    `login.microsoftonline.com` (`AZURE_AUTHORITY_HOST` changes the host).
    Otherwise the managed identity of the machine: App Service and Functions
    (`IDENTITY_ENDPOINT`, `IDENTITY_HEADER`), else the VM metadata service. A
    `client_id` alone picks a user-assigned managed identity.
    """
    tenant = tenant_id or os.environ.get("AZURE_TENANT_ID")
    client = client_id or os.environ.get("AZURE_CLIENT_ID")
    secret = client_secret or os.environ.get("AZURE_CLIENT_SECRET")

    async def client_credentials() -> tuple[str, float]:
        authority = (
            os.environ.get("AZURE_AUTHORITY_HOST") or "https://login.microsoftonline.com"
        ).rstrip("/")
        form = {
            "grant_type": "client_credentials",
            "client_id": client or "",
            "client_secret": secret or "",
            "scope": scope,
        }
        url = f"{authority}/{tenant}/oauth2/v2.0/token"
        return _bearer(await _call("POST", url, data=form, transport=transport))

    async def managed_identity() -> tuple[str, float]:
        query = {"resource": scope.removesuffix("/.default")}
        if client:
            query["client_id"] = client
        endpoint, secret_header = (
            os.environ.get("IDENTITY_ENDPOINT"),
            os.environ.get("IDENTITY_HEADER"),
        )
        if endpoint and secret_header:
            url = f"{endpoint}?{urlencode({'api-version': '2019-08-01', **query})}"
            headers = {"x-identity-header": secret_header}
        else:
            url = f"http://169.254.169.254/metadata/identity/oauth2/token?{urlencode({'api-version': '2018-02-01', **query})}"
            headers = {"metadata": "true"}
        data = await _call(
            "GET", url, headers=headers, transport=transport, timeout=5.0, probe=True
        )
        if data is None:
            raise CredentialError(
                "no Azure credentials: pass api_key= or token=, set AZURE_TENANT_ID, "
                "AZURE_CLIENT_ID and AZURE_CLIENT_SECRET, or run with a managed identity"
            )
        return _bearer(data)

    return Cached(client_credentials if tenant and client and secret else managed_identity)


def _bearer(data: Any) -> tuple[str, float]:
    """`(access_token, expires_at)` from an OAuth token answer (`expires_on`
    or `expires_in`, as a number or a string)."""
    if not isinstance(data, dict) or not data.get("access_token"):
        raise CredentialError(f"the token answer holds no access_token: {str(data)[:200]}")
    if data.get("expires_on"):
        expires = float(data["expires_on"])
    else:
        expires = time.time() + float(data.get("expires_in") or 3600)
    return data["access_token"], expires


# -- Databricks ---------------------------------------------------------------------

AZURE_DATABRICKS_SCOPE = (
    "2ff814a6-3304-4ab8-85cb-cd0e6f879c1d/.default"  # Azure Databricks in Entra ID
)
SERVING_TOKEN_FILE = "model-dependencies-oauth-token"


def databricks_host(host: str | None = None, *, profile: str | None = None) -> str:
    """The workspace URL, `https://...` with no trailing slash.

    In order: `host`, `DATABRICKS_HOST`, the profile's `host` in
    `~/.databrickscfg`, the notebook or job's own workspace, and
    `DATABRICKS_MODEL_SERVING_HOST_URL` inside a model serving endpoint.
    """
    found = (
        host
        or os.environ.get("DATABRICKS_HOST")
        or _databricks_profile(profile).get("host")
        or _runtime_host()
        or os.environ.get("DATABRICKS_MODEL_SERVING_HOST_URL")
    )
    if not found:
        raise CredentialError(
            "no Databricks workspace: pass host=, set DATABRICKS_HOST, or write a "
            "profile in ~/.databrickscfg"
        )
    if "://" not in found:
        found = f"https://{found}"
    return found.rstrip("/")


def databricks_token(
    host: str | None = None,
    *,
    client_id: str | None = None,
    client_secret: str | None = None,
    profile: str | None = None,
    transport: Any = None,
) -> Cached[str]:
    """A Databricks access token, found as the Databricks SDK finds one, kept
    and refreshed.

    In order:

    1. `DATABRICKS_TOKEN` (a personal access token), unless a profile or a
       client is named.
    2. A service principal with OAuth: `client_id` and `client_secret`, or
       `DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET`. A Databricks
       App gets these from the platform, so an App needs no setup. The token
       comes from the workspace's `/oidc/v1/token` and lasts an hour.
    3. An Azure service principal in Entra ID: `ARM_TENANT_ID`,
       `ARM_CLIENT_ID`, `ARM_CLIENT_SECRET`.
    4. The profile (`profile`, `DATABRICKS_CONFIG_PROFILE`, or `DEFAULT`) in
       `~/.databrickscfg` (`DATABRICKS_CONFIG_FILE`): its `token`, its
       `client_id` and `client_secret`, or its `azure_tenant_id`,
       `azure_client_id` and `azure_client_secret`.
    5. Inside a notebook or a job: the run's own token, read from the
       Databricks runtime at each refresh.
    6. Inside a model serving endpoint: the token file the platform keeps
       fresh.
    """
    env = os.environ
    named = profile is not None or client_id is not None

    def static(value: str) -> Cached[str]:
        return Cached(lambda: (value, None))

    if not named and env.get("DATABRICKS_TOKEN"):
        return static(env["DATABRICKS_TOKEN"])
    cid = client_id or (None if profile else env.get("DATABRICKS_CLIENT_ID"))
    secret = client_secret or (None if profile else env.get("DATABRICKS_CLIENT_SECRET"))
    if cid and secret:
        return _databricks_oauth(host, profile, cid, secret, transport)
    if (
        not named
        and env.get("ARM_TENANT_ID")
        and env.get("ARM_CLIENT_ID")
        and env.get("ARM_CLIENT_SECRET")
    ):
        return azure_token(
            scope=AZURE_DATABRICKS_SCOPE,
            transport=transport,
            tenant_id=env["ARM_TENANT_ID"],
            client_id=env["ARM_CLIENT_ID"],
            client_secret=env["ARM_CLIENT_SECRET"],
        )
    section = _databricks_profile(profile)
    if section.get("token"):
        return static(section["token"])
    if section.get("client_id") and section.get("client_secret"):
        return _databricks_oauth(
            host, profile, section["client_id"], section["client_secret"], transport
        )
    if (
        section.get("azure_tenant_id")
        and section.get("azure_client_id")
        and section.get("azure_client_secret")
    ):
        return azure_token(
            scope=AZURE_DATABRICKS_SCOPE,
            tenant_id=section["azure_tenant_id"],
            client_id=section["azure_client_id"],
            client_secret=section["azure_client_secret"],
            transport=transport,
        )
    if profile is not None or env.get("DATABRICKS_CONFIG_PROFILE"):
        raise CredentialError(
            f"the Databricks profile {profile or env['DATABRICKS_CONFIG_PROFILE']!r} holds no token or client"
        )
    if env.get("DATABRICKS_RUNTIME_VERSION"):
        # The run's token can change while it runs: read it again each minute.
        return Cached(lambda: (_runtime_context("apiToken"), time.time() + 60), margin=0)
    serving = _serving_token_file()
    if serving is not None:
        return Cached(lambda: (_read_serving_token(serving), time.time() + 60), margin=0)
    raise CredentialError(
        "no Databricks credentials: pass token=, set DATABRICKS_TOKEN, set "
        "DATABRICKS_CLIENT_ID and DATABRICKS_CLIENT_SECRET, write ~/.databrickscfg, "
        "or run on Databricks"
    )


def _databricks_oauth(
    host: str | None, profile: str | None, client_id: str, secret: str, transport: Any
) -> Cached[str]:
    """OAuth machine-to-machine: the client-credentials grant at the workspace."""
    import base64

    basic = base64.b64encode(f"{client_id}:{secret}".encode()).decode()

    async def fetch() -> tuple[str, float]:
        url = f"{databricks_host(host, profile=profile)}/oidc/v1/token"
        data = await _call(
            "POST",
            url,
            headers={"authorization": f"Basic {basic}"},
            data={"grant_type": "client_credentials", "scope": "all-apis"},
            transport=transport,
        )
        return _bearer(data)

    return Cached(fetch)


def _databricks_profile(name: str | None) -> dict[str, str]:
    """The profile's keys in `~/.databrickscfg`; `DEFAULT` unless named."""
    import configparser

    path = os.environ.get("DATABRICKS_CONFIG_FILE") or os.path.join(
        os.path.expanduser("~"), ".databrickscfg"
    )
    section = name or os.environ.get("DATABRICKS_CONFIG_PROFILE") or "DEFAULT"
    parser = configparser.RawConfigParser(default_section="\0")  # DEFAULT is a plain profile here
    try:
        parser.read(path, encoding="utf-8")
    except configparser.Error:
        return {}
    return dict(parser.items(section)) if parser.has_section(section) else {}


def _runtime_context(field: str) -> str:
    """A field of the notebook or job's context, from the Databricks runtime."""
    try:
        from dbruntime.databricks_repl_context import (  # type: ignore[import-not-found]
            get_context,
        )
    except ImportError as exc:
        raise CredentialError(
            "DATABRICKS_RUNTIME_VERSION is set but the Databricks runtime context is not "
            "there: set DATABRICKS_HOST and DATABRICKS_TOKEN (or a client id and secret)"
        ) from exc
    value = getattr(get_context(), field, None)
    if not value:
        raise CredentialError(f"the Databricks runtime context has no {field}")
    return str(value)


def _runtime_host() -> str | None:
    if not os.environ.get("DATABRICKS_RUNTIME_VERSION"):
        return None
    try:
        return _runtime_context("workspaceUrl")
    except CredentialError:
        return None


def _serving_token_file() -> str | None:
    folder = os.environ.get("SERVING_CREDENTIALS_DIR") or "/var/credentials-secret"
    path = os.path.join(folder, SERVING_TOKEN_FILE)
    return path if os.path.isfile(path) else None


def _read_serving_token(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        data: Any = json_loads(f.read())
    try:
        return str(data["OAUTH_TOKEN"][0]["oauthTokenValue"])
    except (KeyError, IndexError, TypeError) as exc:
        raise CredentialError(f"{path} holds no OAUTH_TOKEN") from exc


# -- Google -------------------------------------------------------------------------


def google_token(
    credentials: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    *,
    scopes: Sequence[str] = (CLOUD_PLATFORM,),
    transport: Any = None,
) -> Cached[str]:
    """A Google OAuth access token, kept and refreshed.

    `credentials` is a key file's path or its parsed JSON. Without it,
    Application Default Credentials, in Google's order: the file in
    `GOOGLE_APPLICATION_CREDENTIALS`, then the file `gcloud auth
    application-default login` writes, then the metadata server of the
    Google Cloud machine. File types: `service_account` (an RS256-signed JWT
    for `token_uri`) and `authorized_user` (its refresh token). Other types
    raise `CredentialError`.
    """

    async def fetch() -> tuple[str, float]:
        info = _google_info(credentials)
        if info is None:
            return await _google_metadata(scopes, transport)
        kind = info.get("type")
        if kind == "service_account":
            uri = info.get("token_uri") or GOOGLE_TOKEN_URI
            form = {
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": google_jwt(info, scopes, uri),
            }
        elif kind == "authorized_user":
            uri = info.get("token_uri") or GOOGLE_TOKEN_URI
            form = {
                "grant_type": "refresh_token",
                "client_id": info.get("client_id") or "",
                "client_secret": info.get("client_secret") or "",
                "refresh_token": info.get("refresh_token") or "",
            }
        else:
            raise CredentialError(
                f"Google credentials of type {kind!r} are not supported: use a service "
                "account key, `gcloud auth application-default login`, or pass token="
            )
        return _bearer(await _call("POST", uri, data=form, transport=transport))

    return Cached(fetch)


def _google_info(credentials: Any) -> dict[str, Any] | None:
    """The parsed credentials file, or None for the metadata server."""
    if isinstance(credentials, Mapping):
        return dict(credentials)
    path = credentials or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if not path:
        if os.environ.get("CLOUDSDK_CONFIG"):
            folder = os.environ["CLOUDSDK_CONFIG"]
        elif os.name == "nt" and os.environ.get("APPDATA"):
            folder = os.path.join(os.environ["APPDATA"], "gcloud")
        else:
            folder = os.path.join(os.path.expanduser("~"), ".config", "gcloud")
        well_known = os.path.join(folder, "application_default_credentials.json")
        if not os.path.exists(well_known):
            return None
        path = well_known
    with open(path, "rb") as f:
        info: Any = json_loads(f.read())
    return info


async def _google_metadata(scopes: Sequence[str], transport: Any) -> tuple[str, float]:
    host = os.environ.get("GCE_METADATA_HOST") or "metadata.google.internal"
    query = urlencode({"scopes": ",".join(scopes)})
    url = f"http://{host}/computeMetadata/v1/instance/service-accounts/default/token?{query}"
    headers = {"metadata-flavor": "Google"}
    data = await _call("GET", url, headers=headers, transport=transport, timeout=3.0, probe=True)
    if data is None:
        raise CredentialError(
            "no Google credentials: set GOOGLE_APPLICATION_CREDENTIALS, run "
            "`gcloud auth application-default login`, pass token=, or run on Google Cloud"
        )
    return _bearer(data)


def google_jwt(info: Mapping[str, Any], scopes: Sequence[str], audience: str) -> str:
    """The signed JWT a service account trades for an access token (RS256, one hour)."""
    import base64

    def b64(raw: bytes) -> bytes:
        return base64.urlsafe_b64encode(raw).rstrip(b"=")

    now = int(time.time())
    header: dict[str, Any] = {"alg": "RS256", "typ": "JWT"}
    if info.get("private_key_id"):
        header["kid"] = info["private_key_id"]
    claims = {
        "iss": info["client_email"],
        "scope": " ".join(scopes),
        "aud": audience,
        "iat": now,
        "exp": now + 3600,
    }
    signing_input = b64(json_dumps(header).encode()) + b"." + b64(json_dumps(claims).encode())
    return (signing_input + b"." + b64(rs256(signing_input, info["private_key"]))).decode()


# -- RS256 in pure Python ---------------------------------------------------------------

# DER of the DigestInfo prefix for SHA-256 (RFC 8017, section 9.2, note 1).
_SHA256_INFO = bytes.fromhex("3031300d060960864801650304020105000420")
_RSA_OID = bytes.fromhex("2a864886f70d010101")  # 1.2.840.113549.1.1.1, rsaEncryption


def rs256(message: bytes, private_key_pem: str) -> bytes:
    """RSASSA-PKCS1-v1_5 with SHA-256 over `message` (RFC 8017, 8.2.1).

    `private_key_pem` is an unencrypted PKCS#8 (`BEGIN PRIVATE KEY`) or
    PKCS#1 (`BEGIN RSA PRIVATE KEY`) RSA key. The signature is the CRT form
    of `pow(m, d, n)`.
    """
    n, p, q, dp, dq, qinv = _rsa_key(private_key_pem)
    k = (n.bit_length() + 7) // 8
    t = _SHA256_INFO + hashlib.sha256(message).digest()
    if k < len(t) + 11:
        raise ValueError("the RSA key is too short for a SHA-256 signature")
    m = int.from_bytes(b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t, "big")
    s1, s2 = pow(m, dp, p), pow(m, dq, q)
    s = s2 + ((qinv * (s1 - s2)) % p) * q
    return s.to_bytes(k, "big")


def _rsa_key(pem: str) -> tuple[int, int, int, int, int, int]:
    """`(n, p, q, dp, dq, qinv)` from a PEM RSA private key."""
    import base64

    lines = pem.strip().splitlines()
    head = lines[0] if lines else ""
    if "ENCRYPTED" in head:
        raise ValueError("the private key is encrypted: decrypt it first")
    body = base64.b64decode("".join(line for line in lines if not line.startswith("-----")))
    if "RSA PRIVATE KEY" not in head:  # PKCS#8: version, algorithm, the PKCS#1 key
        items = _children(_der(body, 0)[1])
        if len(items) < 3 or items[1][0] != 0x30 or items[2][0] != 0x04:
            raise ValueError("not a PKCS#8 private key")
        if _children(items[1][1])[0][1] != _RSA_OID:
            raise ValueError("not an RSA private key")
        body = items[2][1]
    fields = [int.from_bytes(value, "big") for tag, value in _children(_der(body, 0)[1])]
    if len(fields) < 9:
        raise ValueError("not a PKCS#1 RSA private key")
    _, n, _, _, p, q, dp, dq, qinv = fields[:9]
    return n, p, q, dp, dq, qinv


def _der(data: bytes, pos: int) -> tuple[int, bytes, int]:
    """One DER value at `pos`: `(tag, value bytes, position after it)`."""
    if pos + 2 > len(data):
        raise ValueError("truncated DER")
    tag, length = data[pos], data[pos + 1]
    pos += 2
    if length & 0x80:
        count = length & 0x7F
        length = int.from_bytes(data[pos : pos + count], "big")
        pos += count
    end = pos + length
    if end > len(data):
        raise ValueError("truncated DER")
    return tag, data[pos:end], end


def _children(data: bytes) -> list[tuple[int, bytes]]:
    """The values inside a constructed DER value (a SEQUENCE's body)."""
    out: list[tuple[int, bytes]] = []
    pos = 0
    while pos < len(data):
        tag, value, pos = _der(data, pos)
        out.append((tag, value))
    return out


# -- AWS ------------------------------------------------------------------------------


class AWSCredentials:
    """An AWS access key, its secret, and a session token for temporary credentials."""

    __slots__ = ("access_key", "secret_key", "session_token")

    def __init__(self, access_key: str, secret_key: str, session_token: str | None = None) -> None:
        self.access_key = access_key
        self.secret_key = secret_key
        self.session_token = session_token

    def __repr__(self) -> str:
        return f"AWSCredentials({self.access_key!r}, secret=..., session_token={'...' if self.session_token else None})"


def aws_credentials(profile: str | None = None, *, transport: Any = None) -> Cached[AWSCredentials]:
    """AWS credentials, found as the AWS SDKs find them, kept and refreshed.

    In order: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
    `AWS_SESSION_TOKEN` (unless `profile` is given); the profile
    (`profile`, `AWS_PROFILE`, or `default`) in `~/.aws/credentials` and
    `~/.aws/config`; the ECS/EKS container endpoint
    (`AWS_CONTAINER_CREDENTIALS_RELATIVE_URI` or `_FULL_URI`); the EC2
    metadata service (IMDSv2). SSO, `role_arn` and web-identity profiles are
    not read: export their keys (`aws configure export-credentials`).
    """

    async def fetch() -> tuple[AWSCredentials, float | None]:
        env = os.environ
        if profile is None and env.get("AWS_ACCESS_KEY_ID") and env.get("AWS_SECRET_ACCESS_KEY"):
            creds = AWSCredentials(
                env["AWS_ACCESS_KEY_ID"],
                env["AWS_SECRET_ACCESS_KEY"],
                env.get("AWS_SESSION_TOKEN") or None,
            )
            return creds, None
        name = profile or env.get("AWS_PROFILE") or "default"
        section = _aws_profile(name)
        if section.get("aws_access_key_id") and section.get("aws_secret_access_key"):
            creds = AWSCredentials(
                section["aws_access_key_id"],
                section["aws_secret_access_key"],
                section.get("aws_session_token") or None,
            )
            return creds, None
        if profile is not None or env.get("AWS_PROFILE"):
            raise CredentialError(f"the AWS profile {name!r} holds no access key")
        found = await _aws_container(transport) or await _aws_imds(transport)
        if found is None:
            raise CredentialError(
                "no AWS credentials: pass api_key= or credentials=, set AWS_ACCESS_KEY_ID "
                "and AWS_SECRET_ACCESS_KEY, write ~/.aws/credentials, or run on AWS"
            )
        return found

    return Cached(fetch)


def aws_region(profile: str | None = None) -> str | None:
    """The AWS region: `AWS_REGION`, `AWS_DEFAULT_REGION`, then the profile's
    `region` in `~/.aws/config`; `None` when none says."""
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if region:
        return region
    return _aws_profile(profile or os.environ.get("AWS_PROFILE") or "default").get("region")


def _aws_profile(name: str) -> dict[str, str]:
    """The profile's keys from the shared credentials file, over the config file's."""
    import configparser

    home = os.path.expanduser("~")
    config_file = os.environ.get("AWS_CONFIG_FILE") or os.path.join(home, ".aws", "config")
    creds_file = os.environ.get("AWS_SHARED_CREDENTIALS_FILE") or os.path.join(
        home, ".aws", "credentials"
    )
    out: dict[str, str] = {}
    for path, section in (
        (config_file, name if name == "default" else f"profile {name}"),
        (creds_file, name),
    ):
        parser = configparser.RawConfigParser()
        try:
            parser.read(path, encoding="utf-8")
        except configparser.Error:
            continue
        if parser.has_section(section):
            out.update(parser.items(section))
    return out


def _aws_json(data: Any) -> tuple[AWSCredentials, float | None] | None:
    """Credentials from the container or EC2 answer (`AccessKeyId`, ..., `Expiration`)."""
    if not isinstance(data, dict) or not data.get("AccessKeyId"):
        return None
    expires = None
    if data.get("Expiration"):
        from datetime import datetime

        expires = datetime.fromisoformat(str(data["Expiration"]).replace("Z", "+00:00")).timestamp()
    return AWSCredentials(
        data["AccessKeyId"], data["SecretAccessKey"], data.get("Token") or None
    ), expires


async def _aws_container(transport: Any) -> tuple[AWSCredentials, float | None] | None:
    env = os.environ
    if env.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"):
        url = "http://169.254.170.2" + env["AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"]
    elif env.get("AWS_CONTAINER_CREDENTIALS_FULL_URI"):
        url = env["AWS_CONTAINER_CREDENTIALS_FULL_URI"]
    else:
        return None
    headers: dict[str, str] = {}
    secret = env.get("AWS_CONTAINER_AUTHORIZATION_TOKEN")
    if env.get("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"):
        with open(env["AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"]) as f:
            secret = f.read().strip()
    if secret:
        headers["authorization"] = secret
    return _aws_json(await _call("GET", url, headers=headers, transport=transport, timeout=5.0))


async def _aws_imds(transport: Any) -> tuple[AWSCredentials, float | None] | None:
    if os.environ.get("AWS_EC2_METADATA_DISABLED", "").lower() == "true":
        return None
    base = "http://169.254.169.254/latest"
    ttl = {"x-aws-ec2-metadata-token-ttl-seconds": "21600"}
    session = await _call(
        "PUT", f"{base}/api/token", headers=ttl, transport=transport, timeout=2.0, probe=True
    )
    if not isinstance(session, str):
        return None
    headers = {"x-aws-ec2-metadata-token": session}
    where = f"{base}/meta-data/iam/security-credentials/"
    role = await _call("GET", where, headers=headers, transport=transport, timeout=2.0, probe=True)
    if not isinstance(role, str) or not role.strip():
        return None
    data = await _call(
        "GET",
        where + role.strip().splitlines()[0],
        headers=headers,
        transport=transport,
        timeout=2.0,
    )
    return _aws_json(data)


def sigv4_authorization(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes,
    credentials: AWSCredentials,
    region: str,
    service: str,
) -> str:
    """The `authorization` value of AWS Signature Version 4 for a request.

    Every header in `headers` is signed; it must hold `host` and
    `x-amz-date` (`YYYYMMDDTHHMMSSZ`), and `x-amz-security-token` for
    temporary credentials. The path is encoded once more, as every service
    but S3 expects.
    """
    signed = {k.lower(): " ".join(v.split()) for k, v in headers.items()}
    names = sorted(signed)
    parts = urlsplit(url)
    pairs = []
    for item in parts.query.split("&") if parts.query else ():
        key, _, value = item.partition("=")
        pairs.append((quote(unquote(key), safe="-_.~"), quote(unquote(value), safe="-_.~")))
    canonical = "\n".join(
        [
            method.upper(),
            quote(parts.path or "/", safe="/~"),
            "&".join(f"{k}={v}" for k, v in sorted(pairs)),
            "".join(f"{name}:{signed[name]}\n" for name in names),
            ";".join(names),
            hashlib.sha256(body).hexdigest(),
        ]
    )
    stamp = signed["x-amz-date"]
    scope = f"{stamp[:8]}/{region}/{service}/aws4_request"
    to_sign = (
        f"AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}"
    )
    key = ("AWS4" + credentials.secret_key).encode()
    for part in (stamp[:8], region, service, "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return (
        f"AWS4-HMAC-SHA256 Credential={credentials.access_key}/{scope}, "
        f"SignedHeaders={';'.join(names)}, Signature={signature}"
    )


def aws_sigv4(
    region: str,
    service: str = "bedrock",
    credentials: AWSCredentials | Callable[[], Any] | None = None,
    *,
    profile: str | None = None,
    transport: Any = None,
) -> Callable[[Any], Any]:
    """Stario client middleware that signs each request with AWS SigV4.

    Put it in `attempt_middleware`, so each retry is signed with a fresh
    `x-amz-date`. It signs `host`, `x-amz-date` and, with temporary
    credentials, `x-amz-security-token`, over the final body bytes.
    `credentials` is an `AWSCredentials`, a function (sync or async) that
    returns one, or `None` for `aws_credentials(profile)`.
    """
    if credentials is None:
        credentials = aws_credentials(profile, transport=transport)

    def wrap(send: Any) -> Any:
        async def signed(request: Any) -> Any:
            if request.left_origin:
                return await send(request)
            creds = credentials if isinstance(credentials, AWSCredentials) else credentials()  # type: ignore[operator]
            if inspect.isawaitable(creds):
                creds = await creds
            body = request.content
            if body is None:
                body = b""
            elif not isinstance(body, bytes):
                raise AIWireError(
                    "SigV4 signs the body's bytes: a streamed request body cannot be signed"
                )
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            parts = urlsplit(request.url)
            host = parts.netloc.lower()
            if (parts.scheme, parts.port) in (("https", 443), ("http", 80)):
                host = host.rsplit(":", 1)[0]
            headers = {"host": request.headers.get("host") or host, "x-amz-date": stamp}
            request.headers.set("x-amz-date", stamp)
            if creds.session_token:
                headers["x-amz-security-token"] = creds.session_token
                request.headers.set("x-amz-security-token", creds.session_token)
            else:
                request.headers.remove("x-amz-security-token")
            auth = sigv4_authorization(
                request.method, request.url, headers, body, creds, region, service
            )
            request.headers.set("authorization", auth)
            return await send(request)

        return signed

    return wrap
