"""A tool that fetches pages, and what else it can reach."""
import httpx
from fastapi import FastAPI
from langchain_core._security._ssrf_protection import (
    validate_safe_url)              # internal: copy the idea

from ch55.serve import running

inside = FastAPI()          # stands for a service on your network


@inside.get("/latest/token")
def token() -> dict:
    return {"token": "not-a-real-secret"}


def fetch_page(url: str) -> str:
    """Fetch a web page for the agent (first version)."""
    return httpx.get(url, timeout=5).text[:60]


def fetch_page_checked(url: str) -> str:
    """The same, after a look at where the address leads."""
    validate_safe_url(url)                 # raises ValueError
    return httpx.get(url, timeout=5, follow_redirects=False
                     ).text[:60]


with running(inside, 21590):
    planted = "http://127.0.0.1:21590/latest/token"
    print("first version:", fetch_page(planted))
    for url in (planted, "http://localhost:21590/latest/token",
                "http://169.254.169.254/latest/",
                "file:///C:/shop/payroll.txt"):
        try:
            fetch_page_checked(url)
        except ValueError as error:
            print("refused:", error)
