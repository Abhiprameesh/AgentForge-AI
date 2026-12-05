"""Network boundary used by live zero-cost benchmark runs."""
from contextlib import contextmanager
from urllib.parse import urlparse


def assert_local_url(url: str) -> None:
    host = (urlparse(str(url)).hostname or "").lower().strip("[]")
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError(f"Offline benchmark blocked outbound network request to {host or 'unknown host'}")


@contextmanager
def local_network_only():
    """Reject HTTP client requests to non-loopback hosts while permitting local Ollama."""
    import requests
    import urllib.request
    import socket
    try:
        import httpx
    except ImportError:
        httpx = None
    originals = [(requests.sessions.Session, "request", requests.sessions.Session.request)]
    if httpx is not None:
        originals.extend([
            (httpx.Client, "request", httpx.Client.request),
            (httpx.AsyncClient, "request", httpx.AsyncClient.request),
        ])
    original_urlopen = urllib.request.urlopen
    original_create_connection = socket.create_connection
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_getaddrinfo = socket.getaddrinfo
    try:
        for owner, name, original in originals:
            def guarded(self, *args, __original=original, __name=name, __owner=owner, **kwargs):
                url = args[1] if len(args) > 1 else kwargs.get("url")
                parsed_host = (urlparse(str(url)).hostname or "").lower()
                # Starlette's TestClient uses an in-process ASGI transport with
                # the synthetic testserver host; permit only that non-socket path.
                transport = getattr(self, "_transport", None)
                if (
                    __owner.__module__.startswith("httpx")
                    and parsed_host == "testserver"
                    and type(transport).__module__ == "starlette.testclient"
                ):
                    return __original(self, *args, **kwargs)
                assert_local_url(str(url))
                return __original(self, *args, **kwargs) if __name != "urlopen" else __original(*args, **kwargs)
            setattr(owner, name, guarded)
        def guarded_urlopen(url, *args, **kwargs):
            assert_local_url(str(url))
            return original_urlopen(url, *args, **kwargs)
        urllib.request.urlopen = guarded_urlopen
        def guarded_create_connection(address, *args, **kwargs):
            assert_local_url(f"http://{address[0]}")
            return original_create_connection(address, *args, **kwargs)
        def guarded_connect(sock, address):
            host = address[0] if isinstance(address, tuple) else address
            assert_local_url(f"http://{host}")
            return original_connect(sock, address)
        def guarded_connect_ex(sock, address):
            host = address[0] if isinstance(address, tuple) else address
            assert_local_url(f"http://{host}")
            return original_connect_ex(sock, address)
        def guarded_getaddrinfo(host, *args, **kwargs):
            if host is not None:
                assert_local_url(f"http://{host}")
            return original_getaddrinfo(host, *args, **kwargs)
        socket.create_connection = guarded_create_connection
        socket.socket.connect = guarded_connect
        socket.socket.connect_ex = guarded_connect_ex
        socket.getaddrinfo = guarded_getaddrinfo
        yield
    finally:
        for owner, name, original in originals:
            setattr(owner, name, original)
        urllib.request.urlopen = original_urlopen
        socket.create_connection = original_create_connection
        socket.socket.connect = original_connect
        socket.socket.connect_ex = original_connect_ex
        socket.getaddrinfo = original_getaddrinfo
