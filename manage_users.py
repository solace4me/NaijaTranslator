r"""Admin script for user accounts (there is no registration page).

    python manage_users.py add <username>       # prompts for a password
    python manage_users.py passwd <username>    # change a password
    python manage_users.py delete <username>
    python manage_users.py list
"""
import argparse
import getpass
import sqlite3
import sys

from pipeline import db


def ask_password():
    pw = getpass.getpass("Password: ")
    if len(pw) < 8:
        sys.exit("Password must be at least 8 characters.")
    if pw != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    return pw


def main():
    parser = argparse.ArgumentParser(description="Manage NaijaTranslator users")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("add", "passwd", "delete"):
        sub.add_parser(name).add_argument("username")
    sub.add_parser("list")
    args = parser.parse_args()

    db.init_db()
    if args.cmd == "add":
        try:
            db.add_user(args.username, ask_password())
        except sqlite3.IntegrityError:
            sys.exit(f"User '{args.username}' already exists.")
        print(f"Added user '{args.username}'.")
    elif args.cmd == "passwd":
        ok = db.set_password(args.username, ask_password())
        print("Password updated." if ok else f"No user '{args.username}'.")
    elif args.cmd == "delete":
        ok = db.delete_user(args.username)
        print("Deleted." if ok else f"No user '{args.username}'.")
    elif args.cmd == "list":
        for u in db.list_users():
            print(f"{u['username']:20} created {u['created_at']}")


if __name__ == "__main__":
    main()
