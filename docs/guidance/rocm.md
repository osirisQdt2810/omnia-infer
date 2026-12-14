# Linux with an AMD GPU (preview)

omnia-infer finds AMD GPUs through ROCm. This path has not been tried on AMD hardware yet, so
expect to adjust versions.

**You need:** Linux with ROCm installed (`rocm-smi` works in a terminal), an AMD GPU with enough
memory for your model, and Python 3.10 or newer.

## Set up

1. Install: `scripts/server/install.sh`
2. Create the server's home in this folder: `.venv/bin/omnia-infer init`
3. Check that it sees your GPUs: `.venv/bin/omnia-infer devices --probe rocm`
4. See which models it can run on them: `.venv/bin/omnia-infer models list`. A model whose
   `gpu` mode is `available` is prepared and downloaded as on NVIDIA
   ([set up](nvidia.md#set-up), steps 4 and 5). `.venv/bin/omnia-infer engines` says why an engine
   cannot run a mode here.
5. Create a token: `.venv/bin/omnia-infer token issue <name>`

A model with no ROCm build can still run from a hand-written list, with its engine installed
into `.venv` following AMD's instructions for your ROCm version; see
[change or add models](models.md#a-model-of-your-own).

## Run and use it

Run it as on NVIDIA, with `scripts/server/run.sh`, then [connect Omnia](nvidia.md#use-it-in-omnia) the
same way. As on NVIDIA, a GPU another user computes on is never used
([other settings](models.md#other-settings)): `rocm-smi --showpids` names the programs on each
GPU.
