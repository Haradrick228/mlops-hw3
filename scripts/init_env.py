"""Create .env with random opaque test tokens for the four fixture identities (only if .env is missing).
The tokens are stand credentials for fictional users, never real secrets; .env is git-ignored."""

import secrets
import sys
from pathlib import Path

USERS = ("alice", "anton", "olga", "boris")

env = Path(__file__).resolve().parents[1] / ".env"
if env.exists():
    print(".env exists, kept")
    sys.exit(0)
tokens = ",".join(f"{u}:tok-{u}-{secrets.token_hex(12)}" for u in USERS)
env.write_text(f"NIMBUS_TOKENS={tokens}\nAPP_CONFIG=baseline\n", encoding="utf-8", newline="\n")
print(".env created with fresh test tokens")
