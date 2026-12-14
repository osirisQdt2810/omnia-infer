# Using it from other computers

omnia-infer only listens on the machine it runs on. To use it from Omnia on another computer,
publish it over HTTPS with a tunnel service. This guide uses ngrok, whose free plan includes one
fixed address. The tunnel is opened from your server outward, so nothing on the server has to
accept connections from the internet.

## Publish it with ngrok

1. Sign up at [ngrok.com](https://ngrok.com). From its dashboard, copy your authtoken and your
   free static domain, which is listed under Domains and looks like `<name>.ngrok-free.dev`.
2. Download ngrok for Linux and put the program in this folder as `bin/ngrok`. Then register your
   authtoken: `bin/ngrok config add-authtoken <your-authtoken>`
3. `cp deploy/ngrok.env.example deploy/ngrok.env`, and write your domain in it.
4. Start it with the machine, like the server itself
   ([NVIDIA guide](nvidia.md#run)): `ln -s "$PWD/deploy/systemd/omnia-infer-ngrok.service" ~/.config/systemd/user/`,
   then `systemctl --user daemon-reload` and `systemctl --user enable --now omnia-infer-ngrok`.

Omnia's Base URL is then `https://<your-domain>/v1`. To check the tunnel, open
`https://<your-domain>/health`: it answers, with no token, with `"status": "ok"` and the
omnia-infer version.

Always publish on your fixed domain, as the service does. Without one, ngrok makes up an address,
and that address can contain your server's IP.

To run models on another GPU machine of yours rather than reach this one from elsewhere, see
[A second GPU machine](managed-server.md#a-second-gpu-machine).

## Who can use it

Every request needs a token. Give each person or device a token of its own, so that you can cut
one off without affecting the others:

| To | Run |
|---|---|
| Issue a token (it is shown once) | `.venv/bin/omnia-infer token issue <name>` |
| Issue one that may also download and remove models | `.venv/bin/omnia-infer token issue <name> --admin` |
| Issue one that may do only some things (chat only, say) | `.venv/bin/omnia-infer token issue <name> --scope infer.text` |
| Issue one that shares a tenant's turn and limits | `.venv/bin/omnia-infer token issue <name> --tenant <tenant>` |
| See who has one | `.venv/bin/omnia-infer token list` |
| Cut one off | `.venv/bin/omnia-infer token revoke <name>` |

To give each client a fair turn, limits and a list of models: [sharing one server
fairly](sharing.md).

`python -m scripts.server.generate_auth_token` does the same, as `<name>`, `--list` and `--revoke <name>`.

A revoked token stops working on its next request, with no restart. After ten wrong tokens within
ten minutes, the address that sent them is locked out for fifteen minutes.

An admin token can make the server download and remove models. Keep it to a private path, an SSH tunnel or a private network such as Tailscale
([a server you set up from Omnia](managed-server.md#reach-it-privately)), rather than a public
tunnel; ordinary tokens are fine on either.
