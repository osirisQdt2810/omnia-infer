# Upgrading

How to move omnia-infer to a newer version, from a desktop to a cluster of machines, without
losing anyone's requests where that is possible.

**What may change.** omnia-infer follows version numbers of the form `major.minor.patch`. From
1.0, a newer **patch** or **minor** version never removes or changes what you rely on: the
addresses and answers Omnia and your programs use, the tokens, the settings in `config.toml`, the
command line and the metrics' names. A minor version may add things. Only a new **major**
version (2.0) may remove something, and anything it will remove is announced, under
"Deprecated" in the CHANGELOG, at least one minor version before.

Read the new version's CHANGELOG section before you upgrade a server: it says what it adds,
fixes and measures.

## A desktop that Omnia runs

Nothing to do: Omnia installs the version it was built for, and upgrades it when Omnia itself is
updated. Your models and settings stay.

## One server

1. Get the new version in the server's folder (`git pull`, or the release you install from), then
   run `scripts/server/install.sh` again: it updates the server's own packages.
2. Restart the service: `systemctl --user restart omnia-infer`.

Requests that are being answered when it stops finish first (the server stops taking new ones,
answers what it holds, then stops its models), within the unit's `TimeoutStopSec` (60 seconds in
the shipped `deploy/systemd/omnia-infer.service`, whose `KillMode=mixed` asks only the server to
stop; a unit of your own with `KillMode=control-group` stops the models at once instead). Requests sent during the restart fail to connect:
Omnia shows the server as unreachable for those seconds and works again once it is back. Your
models stay installed; each loads again when a request first asks for it.

## A server with gateway workers

The same steps. To change only the gateway workers (for example after changing a setting they
read), without restarting the server, ask it to replace them one at a time with an admin token:

```
curl -X POST -H "Authorization: Bearer <admin token>" http://127.0.0.1:8721/admin/gateway/recycle
```

It answers `202` at once and replaces one worker after another; each new worker starts taking
connections before the one it replaces stops, so no request fails. `409` means a replacement is
already running (or the server is stopping): wait a minute and ask again. On Windows the workers
are replaced all at once instead, on a newly opened port: requests being answered finish, but
connections waiting at that moment are reset and new ones wait a second or two.

**With the native worker** (`[gateway] worker = "go"`): each release has its own worker, so the
first start after an upgrade downloads the new release kit (about 8 MB) and takes the worker from
it before the workers start; until it has it (a machine with no internet and no
`OMNIA_INFER_ARTIFACTS_DIR` folder holding the new kit), the server runs the Python workers and
says why at start. To go back to the Python workers, remove the `worker` line and restart.

## A gateway and other GPU machines

Every machine must run the same **minor** version as the gateway (`1.0.x` with `1.0.x`); the
patch number may differ for a while. So:

- **To a new patch version** (`1.0.1` to `1.0.2`): upgrade one machine at a time, while the rest
  keep serving.
  1. Upgrade the other machines first, one at a time: get the new version there, then restart
     that machine's agent service. Stopping the agent makes it drain: the gateway sends nothing
     new to it, starts its models on another machine with a free GPU, waits until its
     requests are answered, and only then does the agent stop. Then it starts again on the new
     version and joins.
  2. Wait until `GET /admin/nodes` shows that machine `live` again before you go to the next.
  3. Upgrade the gateway last, as [one server](#one-server).
- **To a new minor version** (`1.0.x` to `1.1.0`): plan a short window. Stop the agents on the
  other machines, upgrade and restart the gateway, then upgrade and start each machine's agent.
  The engines and models on them stay installed: there is nothing to prepare again.
  A machine of another minor version is refused when it joins (its agent's output says `403`
  and names both versions).

**How long a machine may drain.** Its agent waits at most 2 minutes for its requests by default;
then it stops what is left. Change it on that machine's agent command line:
`--drain-seconds 300` (5 minutes), or `--drain-seconds 0` to stop at once. Stopping it a second
time (for example `systemctl --user stop` again, or Ctrl-C twice) stops it at once.

**Watch out:**

- **Draining needs room elsewhere.** A model that runs only on the machine being drained, with no
  free GPU on another machine that holds it, has nowhere to go: its requests wait for it to start
  again (up to `[queue] load_wait_seconds`, then `503`). Give the model a second copy on another
  machine first (`[replicas."<model>"] max = 2`, and its weights there), or upgrade that machine
  when its model is idle.
- **A machine that cannot reach the gateway** while it drains stops at once: nothing would move
  its models anyway.
- **Keep your service manager's stop timeout above the drain.** systemd waits 90 seconds by
  default before it kills a service; with the default 2-minute drain, set `TimeoutStopSec=150` in
  the agent's unit (or lower `--drain-seconds`).

## When it looks wrong

- **A machine never joins after its upgrade.** Its agent's output says `403` and both versions:
  it runs another minor version than the gateway. Upgrade the gateway (or that machine) to match.
- **`/admin/nodes` shows `"draining": true` for a machine you did not stop.** Its agent was told
  to stop (by its service manager, or someone on that machine). It stops once its requests are
  answered; start the service again to bring it back.
- **Requests answered `503` during an upgrade.** A model had no other machine to run on while
  its machine drained (above).
