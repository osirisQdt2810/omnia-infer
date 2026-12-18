"""``omnia-infer token``: issue, list, rotate, revoke, adopt or set access tokens; with
``--node``, the tokens other machines' agents join with (``state/node_tokens.json``, a store of
their own: a node's token is its node's name, and opens nothing else). ``--scope`` narrows (or
widens) what a token may do, ``--tenant`` puts it in a tenant's group (``[tenants]``)."""

from __future__ import annotations

import argparse
import sys

from omnia_infer.core.home import resolve_home
from omnia_infer.server.bootstrap.commands.subcommand import Command, Failure

#: The shortest token ``token adopt`` takes: a client generates it, and a short one is guessable.
MIN_ADOPTED_TOKEN = 24


class TokenCommand(Command):
    """The token store of one home, one action at a time."""

    name = "token"
    help = "issue, list, rotate, revoke, adopt or set access tokens (--node: nodes' tokens)"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("action",
                            choices=("issue", "list", "rotate", "revoke", "adopt", "set"))
        parser.add_argument("name", nargs="?")
        parser.add_argument("--node", action="store_true",
                            help="a token another machine's agent joins with, named after "
                                 "its node ([nodes] in config.toml)")
        parser.add_argument("--grace-minutes", type=float, default=10.0,
                            help="rotate: how long the old token keeps working (default 10)")
        parser.add_argument("--stdin", action="store_true",
                            help="adopt: read the token from stdin (the only way it is taken)")
        parser.add_argument("--admin", action="store_true",
                            help="issue/adopt: the token may also change the server "
                                 "(download, prepare and remove models)")
        parser.add_argument("--scope", action="append", metavar="P",
                            help="issue/adopt/set: a scope the token has (use, admin, or one "
                                 "permission: infer.text, infer.audio, infer.image, "
                                 "infer.embeddings, models.read, models.operate, "
                                 "models.manage, cluster.admin); repeat for more. set: the "
                                 "token's scopes become exactly these")
        parser.add_argument("--tenant", metavar="T",
                            help="issue/adopt/set: the tenant the token belongs to (default: "
                                 "its own name); set --tenant \"\" puts it back")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import HomeLayout
        from omnia_infer.server.services.tenancy.tokens import TokenStore

        # The ONE place tokens.json lives: HomeLayout, the same `serve` reads (a
        # token issued here under a hand config's own [paths] override used to go somewhere
        # `serve` never looked).
        home = HomeLayout(resolve_home(args.home))
        store = TokenStore(home.node_tokens_file if args.node else home.tokens_file)
        if args.node and args.admin:
            return Failure.usage("token --node: a node's token takes no --admin").report()
        if args.node and (args.scope or args.tenant is not None):
            return Failure.usage("token --node: a node's token takes no --scope or "
                                 "--tenant").report()
        if args.node and args.action == "set":
            return Failure.usage("token set: a node's token has nothing to set").report()
        if args.action == "list":
            return self._list(store)
        if not args.name:
            return Failure.usage(f"token {args.action}: a name is required").report()
        if args.action == "rotate":
            return self._rotate(store, args)
        if args.action == "adopt":
            return self._adopt(store, args)
        if args.action == "set":
            return self._set(store, args)
        if args.action == "revoke":
            if store.revoke(args.name):
                print(f"revoked {args.name!r} — effective on the next request")
                return 0
            return Failure(f"no token called {args.name!r}", code="token").report()
        token = store.issue(args.name, admin=args.admin, scopes=args.scope or (),
                            tenant=args.tenant or "")
        print(token)
        if args.node:
            print(f"\nIssued for node {args.name!r}. Shown this once only — give it to that "
                  "node's agent (OMNIA_INFER_AGENT_SECRET, or --token-file).", file=sys.stderr)
            return 0
        scope = "an admin token: it may also change the server's models and mode" if args.admin \
            else "it may use the server, not change it (--admin for that)"
        print(f"\nIssued for {args.name!r}, {scope}. Shown this once only — paste it into the "
              "client as the endpoint's API key.", file=sys.stderr)
        return 0

    @staticmethod
    def _rotate(store, args: argparse.Namespace) -> int:
        """A new token for ``args.name``; the old one works for ``--grace-minutes`` more."""
        if args.grace_minutes < 0:
            return Failure.usage("token rotate: --grace-minutes cannot be negative").report()
        try:
            token = store.rotate(args.name, grace_seconds=args.grace_minutes * 60)
        except ValueError as exc:
            return Failure(f"token rotate: {exc}", code="token").report()
        print(token)
        print(f"\nRotated {args.name!r}: the old token works for {args.grace_minutes:g} more "
              "minute(s). Shown this once only.", file=sys.stderr)
        return 0

    @staticmethod
    def _set(store, args: argparse.Namespace) -> int:
        """Change a token's scopes and/or tenant; the token itself is unchanged."""
        if args.scope is None and args.tenant is None:
            return Failure.usage("token set: name --scope and/or --tenant").report()
        try:
            store.set(args.name, scopes=args.scope, tenant=args.tenant)
        except ValueError as exc:
            return Failure(f"token set: {exc}", code="token").report()
        print(f"set {args.name!r} — effective on the next request")
        return 0

    @staticmethod
    def _list(store) -> int:
        rows = store.names()
        for row in rows:
            scopes = ", ".join(row["scopes"]) or "use only"
            tenant = f"  tenant {row['tenant']}" if row.get("tenant") else ""
            print(f"{row['name']:24} issued {row['created']}  [{scopes}]{tenant}")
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
            store.adopt(args.name, token, admin=args.admin, scopes=args.scope or (),
                        tenant=args.tenant or "")
        except ValueError as exc:
            return Failure(f"token adopt: {exc}", code="token").report()
        return 0
