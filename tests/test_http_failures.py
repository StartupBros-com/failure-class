from email.message import Message
from http import HTTPStatus
from urllib.error import HTTPError, URLError

import pytest

from failure_class import FailureClass, classify_failure


@pytest.mark.parametrize("code", [408, 429, 504])
def test_timeout_status_outranks_auth_text(code: int) -> None:
    assert classify_failure(status_code=code, message="unauthorized") == FailureClass.TIMEOUT_SLA


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (TimeoutError("unauthorized"), FailureClass.TIMEOUT_SLA),
        (ConnectionError("unauthorized"), FailureClass.CONNECTION),
        (ConnectionError("timed out"), FailureClass.CONNECTION),
        (URLError(TimeoutError()), FailureClass.TIMEOUT_SLA),
        (URLError("timed out"), FailureClass.TIMEOUT_SLA),
        (URLError(ConnectionRefusedError("timed out")), FailureClass.CONNECTION),
    ],
)
def test_transport_type_outranks_text(exc: Exception, expected: FailureClass) -> None:
    assert classify_failure(exc) == expected


def test_provider_limit_does_not_imply_harness_abort() -> None:
    with HTTPError("https://example.invalid/", 503, "Provider queue limit exceeded", Message(), None) as exc:
        assert classify_failure(exc) == FailureClass.RUNTIME_PROVIDER_WEDGED
        assert classify_failure(exc, message="harness cancelled") == FailureClass.HARNESS_ABORT


@pytest.mark.parametrize(
    ("code", "detail", "expected"),
    [
        (503, "Provider queue limit exceeded", FailureClass.RUNTIME_PROVIDER_WEDGED),
        (503, "upstream connect error", FailureClass.RUNTIME_PROVIDER_WEDGED),
        (503, "Backend connection refused", FailureClass.RUNTIME_PROVIDER_WEDGED),
        (503, "Provider cancelled request", FailureClass.RUNTIME_PROVIDER_WEDGED),
        (503, "upstream request cancelled", FailureClass.RUNTIME_PROVIDER_WEDGED),
        (413, "prompt too long", FailureClass.CONTEXT_OR_MODEL_FIT),
    ],
)
def test_provider_detail_is_consistent_across_representations(
    code: int, detail: str, expected: FailureClass
) -> None:
    assert classify_failure(status_code=code, message=detail) == expected
    with HTTPError("https://example.invalid/", code, detail, Message(), None) as exc:
        assert classify_failure(exc) == expected
        assert classify_failure(exc, message=detail) == expected


def test_gateway_reason_is_distinct_from_client_transport_evidence() -> None:
    detail = "client DNS name resolution failed (upstream status cached)"
    assert classify_failure(status_code=503, message=detail) == FailureClass.CONNECTION
    with HTTPError("https://example.invalid/", 502, "Connection refused", Message(), None) as exc:
        assert classify_failure(exc) == FailureClass.RUNTIME_PROVIDER_WEDGED
        assert classify_failure(exc, message="Connection refused") == FailureClass.RUNTIME_PROVIDER_WEDGED
        assert classify_failure(exc, message=detail) == FailureClass.CONNECTION
        assert classify_failure(exc, message="harness cancelled") == FailureClass.HARNESS_ABORT


def test_generic_server_error_keeps_specific_diagnosis() -> None:
    with HTTPError("https://example.invalid/", 503, "Unavailable", Message(), None) as exc:
        assert classify_failure(exc, message="prompt too long") == FailureClass.CONTEXT_OR_MODEL_FIT


@pytest.mark.parametrize("code", [500, 501, 502, 503, 505])
def test_server_response_is_not_a_connection_failure(code: int) -> None:
    with HTTPError("https://example.invalid/", code, HTTPStatus(code).phrase, Message(), None) as exc:
        expected = FailureClass.RUNTIME_PROVIDER_WEDGED
        assert classify_failure(status_code=code) == expected
        assert classify_failure(exc) == expected
        assert classify_failure(exc, status_code=code) == expected
