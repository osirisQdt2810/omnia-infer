"""``omnia-infer token``: issue, list, revoke or adopt access tokens."""

from __future__ import annotations

import argparse
import sys

from omnia_infer.cli.commands.command import Command
from omnia_infer.cli.config_source import ConfigSource
from omnia_infer.cli.failure import Failure
from omnia_infer.config import PathsConfig, resolve_home

#: The shortest token ``token adopt`` takes: a client generates it, and a short one is guessable.
MIN_ADOPTED_TOKEN = 24


class TokenCommand(Command):
    """The token store of one home, one action at a time."""

    name = "token"
    help = "issue, list, revoke or adopt access tokens"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("action", choices=("issue", "list", "revoke", "adopt"))
        parser.add_argument("name", nargs="?")
        parser.add_argument("-c", "--config")
        parser.add_argument("--stdin", action="store_true",
                            help="adopt: read the token from stdin (the only way it is taken)")
        parser.add_argument("--admin", action="store_true",
                            help="issue/adopt: the token may also change the server (PUT /setup)")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.server.access import LegacyKey, TokenStore

        # Tokens depend only on where state/ is, which every shipped config leaves at its
        # default: a config is needed only by a deployment that moved it.
        home = resolve_home(args.home)
        given = args.config or ConfigSource.from_environment()
        paths = ConfigSource(home).load(given).paths if given else PathsConfig.under(home)
        store = TokenStore(paths.tokens_file)
        if args.action == "list":
            return self._list(store)
        if not args.name:
            return Failure.usage(f"token {args.action}: a name is required").report()
        if args.action == "adopt":
            return self._adopt(store, args)
        if args.action == "revoke":
            revoked = store.revoke(args.name)
            # The gateway adopts the old key file at every start: leave it and a restart
            # un-revokes.
            retired = (args.name == LegacyKey.TOKEN_NAME
                       and LegacyKey(paths.legacy_key_file).retire())
            if revoked or retired:
                print(f"revoked {args.name!r} — effective on the next request")
                return 0
            return Failure(f"no token called {args.name!r}", code="token").report()
        token = store.issue(args.name, admin=args.admin)
        print(token)
        scope = "an admin token: it may also change the server's models and mode" if args.admin \
            else "it may use the server, not change it (--admin for that)"
        print(f"\nIssued for {args.name!r}, {scope}. Shown this once only — paste it into the "
              "client as the endpoint's API key.", file=sys.stderr)
        return 0

    @staticmethod
    def _list(store) -> int:
        rows = store.names()
        for row in rows:
            scopes = ", ".join(row["scopes"]) or "use only"
            print(f"{row['name']:24} issued {row['created']}  [{scopes}]")
        if not rows:
            print("(no tokens)")
        return 0

    @staticmethod
    def _adopt(store, args: argparse.Namespace) -> int:
        """Store the hash of a token a client generated, read from stdin and never printed: a
        token on the command line is in every process listing, and in a log it is in every
        backup."""
        if not args.stdin:
            return Failure.usage("token adopt: the token is read from stdin only: pass "
                                 "--stdin").report()
        token = sys.stdin.read().strip()
        if len(token) < MIN_ADOPTED_TOKEN or any(c.isspace() for c in token):
            return Failure(f"token adopt: stdin must hold one token of at least "
                           f"{MIN_ADOPTED_TOKEN} characters, with no spaces",
                           code="token").report()
        try:
            # Safe to run twice; the same token under the same name gains --admin's scope.
            store.adopt(args.name, token, admin=args.admin)
        except ValueError as exc:
            return Failure(f"token adopt: {exc}", code="token").report()
        return 0
