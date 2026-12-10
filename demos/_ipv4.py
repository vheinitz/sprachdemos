"""Erzwingt IPv4 für Downloads (Hugging Face Hub).

Auf diesem Rechner ist IPv6 zwar konfiguriert, aber nicht geroutet: Python versucht die
IPv6-Adresse von huggingface.co zuerst und hängt dann bis zum Timeout (curl weicht per
„happy eyeballs“ aus, Python nicht). Import genügt; betrifft nur diesen Prozess.
"""
import socket

_orig = socket.getaddrinfo


def _v4_first(host, *args, **kw):
    res = _orig(host, *args, **kw)
    v4 = [r for r in res if r[0] == socket.AF_INET]
    return v4 or res


socket.getaddrinfo = _v4_first
