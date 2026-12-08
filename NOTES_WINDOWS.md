# Unlimited-SVG sous Windows + AMD RX 7900 XTX

- Environnement : `.venv-svg-win` (Python 3.12, PyTorch 2.9.1 + ROCm 7.2.1 officiel AMD pour Windows,
  repo.radeon.com/rocm/windows/rocm-rel-7.2.1), transformers 4.46.3.
- Poids : `models/Unlimited-SVG` (6,3 Go, téléchargés en local : le cache HF plantait sur les symlinks Windows).
- `infer_win.py` = `infer_hf.py` + 2 adaptations :
  1. poids dans `models/` au lieu du cache HF ;
  2. contournement du check FSDP de transformers (le PyTorch ROCm Windows n'a pas `torch.distributed`).
- Usage : `.\svg.ps1 image.png` -> `image.svg` à côté. ~1 min 45 pour un logo (chargement compris).
- vLLM non utilisable ici (CUDA uniquement).

## Interface web
- `start-web.bat` (double-clic) : charge le modèle une fois (~10 s), ouvre http://127.0.0.1:7860.
- Glisser-déposer / Ctrl+V / bouton Choisir. Image à gauche, SVG qui se dessine en direct à droite,
  bouton « Code » pour voir le SVG brut défiler, bouton Arrêter, téléchargement.
- Chaque résultat est aussi enregistré dans `outputs/`.
- Fichiers : `server.py` (stdlib + streaming SSE), `web/index.html`.
