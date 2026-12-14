# Sharing one server fairly

When several people or programs use one server, one busy client can fill every free place and
make the others wait or be turned away. Tenancy stops that: each client gets its fair turn, and
you can give each one limits (so many requests or tokens a minute or a day, so many at once) and
a list of the models it may use.

Nothing changes until you turn it on: a server without it answers exactly as before.

## Turn it on

Add an empty `[tenants]` table to the server's `config.toml` (in its home folder) and restart
the server:

```toml
[tenants]
```

That alone gives every client a fair turn and per-client counts in `/metrics`, with no limits.

## Who is a tenant

A tenant is whoever a token belongs to. By default every token is its own tenant, named after
the token. To share one tenant's turn and limits between several tokens (a family's devices,
one team's programs), give them the same tenant:

| To | Run |
|---|---|
| Issue a token in a tenant | `.venv/bin/omnia-infer token issue <name> --tenant <tenant>` |
| Move a token to a tenant | `.venv/bin/omnia-infer token set <name> --tenant <tenant>` |
| Make it its own tenant again | `.venv/bin/omnia-infer token set <name> --tenant ""` |
| See each token's tenant | `.venv/bin/omnia-infer token list` |

A token moved to another tenant counts there from its next request, with no restart. A tenant's
name is 1 to 64 letters, digits, dots, dashes or underscores.

## Weights and priorities

`[tenants]` holds what every tenant gets unless it has a table of its own; a tenant's own table
changes only the keys it names:

```toml
[tenants]
weight = 1

[tenants."family"]
weight = 3

[tenants."night-batch"]
priority = "low"
```

- **weight**: a tenant's share of a busy model's waiting places and turns, against the others.
  `family` above gets three turns for every one of a tenant of weight 1. From above 0 to 1000.
- **priority**: `high`, `normal` (the default) or `low`. A model serves a `low` tenant only
  when no `normal` or `high` request waits, and a `high` one before both. A `low` tenant can wait
  as long as higher ones keep the model busy: give `high` tenants limits.

When a model's waiting places are all taken, a newcomer of a higher priority, or one with less
than its fair share of the places, takes the place of the youngest waiting request of the tenant
most over its share. That request is answered `429` with the code `queue_full`, the reason
`fair_share` and a `Retry-After` of 5 seconds.

## Limits

| Key | Limits |
|---|---|
| `requests_per_minute` | requests a minute |
| `tokens_per_minute` | tokens (prompt and answer together) a minute |
| `tokens_per_day` | tokens a day, the day starting at 00:00 UTC |
| `concurrent` | requests being answered at once |
| `models` | the models it may use, as a list of model ids; `*` matches anything (`["qwen*"]`) |

A limit of 0, or one not written, means no limit. A minute's limit may be used all at once,
then comes back gradually over the minute.

What a client sees: over a limit, `429` with the code `rate_limited`, the `limit` it reached, and
a `Retry-After` header saying how many seconds to wait (until 00:00 UTC for a daily limit). A
model outside its list is `403 forbidden`. A client should wait as long as `Retry-After` says
before it tries again.

Tokens are counted once an answer is over, from what the model reports. A request is let in
while its tenant has at least one token left, so a tenant can go a little over its token limit
with the requests it already has running; it then waits until its allowance comes back. A model
that does not report what it used is counted from the size of the request and the answer, and
these counts are marked `estimated`. Speech and image requests count as requests only.

## Narrowing what a token may do

A token issued plainly may use every model and warm or stop them; `--admin` may also download
and remove models and see the server's other machines and tenants. To give a token less, name
exactly what it may do with `--scope` (repeat it for more):

| Scope | Allows |
|---|---|
| `infer.text` | chat and completions |
| `infer.embeddings` | embeddings |
| `infer.audio` | speech to text and text to speech |
| `infer.image` | images |
| `models.read` | listing models and the server's status, and `/metrics` |
| `models.operate` | warming and stopping models, changing idle and queue settings |
| `models.manage` | downloading, preparing and removing models |
| `cluster.admin` | the server's machines, routes and tenants |

For example, a speech-only device: `.venv/bin/omnia-infer token issue speaker --scope
infer.audio --scope models.read`. To change an existing token's scopes:
`.venv/bin/omnia-infer token set <name> --scope infer.text`. A token used without the scope a
request needs is answered `403`, naming the scope it lacks.

A token with `models.manage` (or `--admin`) used in Omnia's endpoint card can also prepare this
server's processor or GPU environment from the card, not only download models: Omnia asks you to
confirm first, naming the server and the size of the download. Give it only to people you trust
with the server's disk and network.

## Checking usage

With an admin token, `GET /admin/tenants` lists every tenant, and `GET /admin/tenants/<tenant>`
shows one: its terms, its tokens, what it has left right now, and what it used each day (requests,
tokens and refusals) for the last 31 days:

```
curl -H "Authorization: Bearer <admin token>" http://home-server:8721/admin/tenants/family
```

The same admin token can change a tenant's own table without a restart, with `PUT` and a JSON
object of the keys above (`{"weight": 2, "concurrent": 4}`), or drop it with `DELETE`. The
daily usage is kept in `state/usage.json` in the home folder, and survives a restart.

In `/metrics`, `omnia_infer_tenant_requests_total`, `omnia_infer_tenant_tokens_total` and the
others count each tenant's requests, tokens and waits ([watching and measuring
it](monitoring.md)).

## Watch out

- **A turn starts when a running answer ends.** A fair turn never stops an answer already being
  written: when every place on the model is busy, even a client ahead in line waits for one to
  finish, so with long answers its first words can still take as long as one answer.
- **Saturation set to `enforce`.** A `[routing]` `saturation = "enforce"` turns requests away
  when every copy of a model is busy, whatever their tenant; the server warns about it at start.
  Keep `shadow` (the default) so fair turns decide.
- **Tenant names show in `/metrics`.** Any token that may read `/metrics` sees the tenants'
  names, and a token's own name is its tenant's unless you give it one. Use neutral names, or
  leave `models.read` out of the scopes of tokens that should not see them.
- **`PUT` rewrites the tables.** Changing a tenant through `/admin/tenants` rewrites every
  `[tenants]` table in `config.toml`; comments inside them are lost (other sections are kept).
- **Edits by hand need a restart.** A change you make to `[tenants]` in `config.toml` yourself
  is read when the server starts; turning tenancy on or off also needs a restart.
- **A wrong table stops the server.** An unknown key, a weight of 0, a negative limit or an
  unknown priority is reported at start, and the server does not start until it is fixed.
- **Gateway workers share the limits.** With several gateway workers (Python or the native ones,
  `[gateway] worker = "go"`), each tenant's fair turn and limits hold across all of them, exactly
  as in one process: the main process keeps one count for every worker.
