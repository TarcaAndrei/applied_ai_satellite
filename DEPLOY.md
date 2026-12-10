# Deploy: labelling app and classifier app

Two web apps, both run on the lab server in tmux and are opened from your PC:

| App | What it is | Port | tmux session | Log |
|---|---|---|---|---|
| Labelling app | `scripts/label_app.py` (FastAPI): hand-label patches of a zone, starting from a model's predictions | 8765 | `label_app` | `runs/label_app.log` |
| Classifier app | `ui/app.py` (Gradio): classify a Sentinel-2 image with DINOv2 / ResNet-18 / XGBoost (82 or 20 features) | 7860 | `gradio` | `~/gradio.log` |

All commands run on the server from `applied_ai_satellite/`, with the venv's Python (`~/venv/bin/python`;
change the path if your venv is somewhere else). Both apps listen only on `127.0.0.1`: reach them through
an SSH port forward, never by opening them to `0.0.0.0` on the shared server.

## Setup (once)

```bash
cd applied_ai_satellite
~/venv/bin/pip install -r requirements.txt
```

- Labelling app: needs `dataset/<zone>/images/*.png` and the model predictions `dataset/<zone>/<run>/<date>_pred.csv`
  (from `scripts.predict_zone`). The default zone is `cluj_images`.
- Classifier app: needs the weights in `weights/` (gitignored, copy them in by hand), see [ui/README.md](ui/README.md#weights-weights-gitignored-copy-them-in-by-hand).
  Only models whose file is there appear in the app.

## Start

```bash
cd applied_ai_satellite

# labelling app -> http://127.0.0.1:8765
tmux new -d -s label_app "cd $PWD && OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 ~/venv/bin/python -m scripts.label_app --port 8765 2>&1 | tee runs/label_app.log"

# classifier app -> http://127.0.0.1:7860
tmux new -d -s gradio "cd $PWD && OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 ~/venv/bin/python -m ui.app --host 127.0.0.1 2>&1 | tee ~/gradio.log"
```

Check that they are up (the Gradio app takes ~10-20 s to load):

```bash
tmux ls
tail runs/label_app.log      # [label_app] open http://localhost:8765 (...)
tail ~/gradio.log            # Running on local URL: http://127.0.0.1:7860
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8765   # 200
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:7860   # 200
```

## Restart (after a code change, or new weights)

Neither app reloads code by itself: kill the session and run its start command again.

```bash
tmux kill-session -t label_app   # then the label_app start command above
tmux kill-session -t gradio      # then the gradio start command above
```

Restarting the labelling app loses nothing: each label is written to `dataset/<zone>/ground_truth/` as
soon as it is set. People labelling at that moment just reload the page.

## Stop

```bash
tmux kill-session -t label_app
tmux kill-session -t gradio
```

## Open it from your PC

**VS Code Remote-SSH:** VS Code forwards the ports by itself (or Ports tab -> Forward a Port -> `8765` / `7860`).
Open http://localhost:8765 and http://localhost:7860 in your own browser.

**Plain SSH:**

```bash
ssh -N -L 8765:localhost:8765 -L 7860:localhost:7860 <user>@<lab-server>
```

## Public link (for people without server access)

The server's firewall blocks public tunnels, so the tunnel runs on your PC, on top of the forward above
(details and troubleshooting in [ui/README.md](ui/README.md#public-link-from-the-lab-server-via-your-pc)):

```powershell
# PC, once: winget install Cloudflare.cloudflared
cloudflared tunnel --url http://localhost:7860   # classifier app
cloudflared tunnel --url http://localhost:8765   # labelling app (a second window)
```

Each prints a `https://<random-words>.trycloudflare.com` link, valid while that window, the PC, the SSH
forward and the tmux session are all up; a restart of cloudflared gives a new link. Anyone with the link
can use the app (and the labelling app can change the ground truth), so share it only with the team.

## Several labellers

- One shared labelling app is enough: each person opens a different date; a date someone holds is
  read-only for others (claims lapse after 2 min without the page, 10 min without activity).
- Or each person runs their own on another port (`--port 8766`, session name `label_app_<name>`); they
  all write to the same `ground_truth/` files.
- Progress so far: `~/venv/bin/python -m scripts.label_app --summary`.
