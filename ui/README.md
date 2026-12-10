# Land-cover classifier UI (Gradio)

Classifies a Sentinel-2 image into the 10 EuroSAT classes, one 64 x 64 px (640 m) patch at a time,
with the preprocessing of `scripts.predict_zone`.

```bash
pip install -r requirements.txt
python -m ui.app            # from the repo root -> http://localhost:7860
python -m ui.app --share    # also a temporary public gradio.live link (does NOT work on the lab server, see below)
```

## Public link from the lab server (via your PC)

The lab server's firewall blocks the outbound ports that public tunnels need (`--share` uses port 7000,
cloudflared uses 7844, ngrok failed too), so the tunnel runs on your PC and relays to the server:

```
visitor -> trycloudflare.com -> cloudflared on PC -> localhost:7860 on PC -> SSH forward -> Gradio on server
```

1. **Server: start the app in tmux** (from `applied_ai_satellite/`):
   ```bash
   tmux new -d -s gradio "cd $PWD && OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 ~/venv/bin/python -m ui.app --host 127.0.0.1 2>&1 | tee ~/gradio.log"
   tail ~/gradio.log    # wait for "Running on local URL: http://127.0.0.1:7860"
   ```
2. **PC: forward port 7860** — VS Code Remote-SSH, Ports tab, Forward a Port, `7860` (or
   `ssh -N -L 7860:localhost:7860 <user>@<lab-server>`). Check that `http://localhost:7860` opens the app.
3. **PC: install cloudflared once** (Windows: `winget install Cloudflare.cloudflared`, then open a new terminal).
4. **PC: start the tunnel:**
   ```powershell
   cloudflared tunnel --url http://localhost:7860
   ```
   It prints `https://<random-words>.trycloudflare.com`: that is the public link. Wait for
   `Registered tunnel connection` in the output; the link can take a minute to respond.

The link works only while the cloudflared window is open, the PC is awake, the SSH forward is up and the
`gradio` tmux session is running. Restarting cloudflared gives a new URL. Stop everything with Ctrl+C in
the cloudflared window and `tmux kill-session -t gradio` on the server.

Troubleshooting: Cloudflare error 1033 means cloudflared is not connected (check its output). A Cloudflare
502/"unable to reach origin" page means the tunnel is fine but `localhost:7860` on the PC is not answering:
check the SSH forward and `tmux ls` / `~/gradio.log` on the server.

Anyone with the link can use the app (and the shared server), so only share it with the people who need it.

## Weights (`weights/`, gitignored: copy them in by hand)

| Model | File pattern | Extra |
|---|---|---|
| DINOv2-S + linear head (RGB) | `weights/*.joblib` | the DINOv2 backbone is downloaded by `torch.hub` on first use (~85 MB) |
| ResNet-18 (12 bands) | `weights/*.pt` | needs `eurosat_ms_band_stats_seed42.json` (EuroSAT train mean/std) in `weights/` or `splits/` |
| XGBoost (82 spectral features) | `weights/*xgb*.json` | trained with `--features all` |
| XGBoost (20 spectral-index features) | `weights/*xgb*.json` | trained with `--features index` (NDVI, NDWI, MNDWI, NDBI, NDRE x mean/std/p10/p90) |

Both XGBoost files can sit in `weights/` together: each is matched to its option by the number of features it expects.

Only the models whose file is present appear in the app.

## Input

- Upload a 12-band L2A GeoTIFF made by `scripts.snapshot` (or a 13-band EuroSAT MS patch), or
- pick one already in `dataset/<zone>/images/`, e.g.
  `python -m scripts.snapshot --lat 46.77 --lon 23.59 --km 4 --years 2025 --name my_zone`.

Click a patch on the map to see its top-5 class probabilities. The per-patch CSV has the same
columns as `scripts.predict_zone`.
