"""Set APP_CONFIG in .env (the running app picks it up on `docker compose up -d app`)."""

import re
import sys
from pathlib import Path

name = sys.argv[1]
root = Path(__file__).resolve().parents[1]
if not (root / "configs" / f"{name}.yaml").is_file():
    sys.exit(f"unknown config {name}")
env = root / ".env"
text = env.read_text(encoding="utf-8") if env.exists() else ""
text = re.sub(r"^APP_CONFIG=.*$", f"APP_CONFIG={name}", text, flags=re.M) if "APP_CONFIG=" in text \
    else text + f"APP_CONFIG={name}\n"
env.write_text(text, encoding="utf-8", newline="\n")
print(f"APP_CONFIG={name}")
