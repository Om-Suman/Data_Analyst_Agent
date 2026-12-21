import os
from fastapi import HTTPException, Request, Response
from backend.session.state import SessionManager
from modules.llm_client import request_key


async def get_current_session(request: Request, response: Response):
    # In production the Container Apps authentication proxy verifies and injects
    # the identity. Never expose this mode directly to untrusted clients.
    production = os.getenv("REQUIRE_AZURE_AUTH") == "1"
    principal = request.headers.get("x-ms-client-principal-id") if production else "local"
    if not principal:
        raise HTTPException(401, "Sign-in required")
    cookie = "__Host-agent" if production else "agent_session"
    token = request.cookies.get(cookie)
    session = SessionManager().browser_session(token, principal)
    if token != session.session_id:
        response.set_cookie(cookie, session.session_id, httponly=True, samesite="lax",
                            secure=production or request.url.scheme == "https")
    response.headers["Cache-Control"] = "no-store"
    context = request_key.set(session.config["groq_api_key"])
    try:
        yield session
    finally:
        request_key.reset(context)
