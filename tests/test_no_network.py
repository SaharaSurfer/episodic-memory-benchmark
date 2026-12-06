import socket

import pytest
from pytest_socket import SocketBlockedError


def test_a_test_cannot_create_an_internet_socket() -> None:
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
