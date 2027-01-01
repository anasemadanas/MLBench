"""Local, interactive administrator initialization. Never accepts a password argument."""
import getpass
import sys

import auth_store


def main():
    if not sys.stdin.isatty():
        raise SystemExit("Run this command in a local interactive terminal.")
    auth_store.initialize()
    if any(row["role"] == "admin" and row["active"] for row in auth_store.list_users()):
        raise SystemExit("An active administrator already exists. Use the admin interface for account management.")
    username = input("Administrator username: ").strip()
    password = getpass.getpass("Password (at least 12 characters): ")
    if password != getpass.getpass("Confirm password: "):
        raise SystemExit("Passwords do not match.")
    auth_store.create(username, password, admin=True)
    print("Administrator account created.")


if __name__ == "__main__":
    main()
